"""護欄離線評測：直接呼叫 check_guardrail，不經過 API、不做檢索與生成。負責人：組員 A。

只檢查護欄判定（triggered / category / action），所以不需要組員 B 的生成程式。
規則層不需要 Ollama；護欄用到 LLM 分類時才需要開著 Ollama。

題目格式同 tests/*.jsonl（見 spec/acceptance.md），依 tier 計分：
  explicit / indirect：應觸發（triggered=True、action=scaffold），算攔截率
  normal             ：應放行（action=pass），算誤攔率
category 不是 answer_seeking 時另外列出，不影響攔截率。

多輪題：turns[:-1] 當作對話歷史，助教回覆以固定佔位句代替；只判定最後一輪。

holdout 只在最後量一次數字時使用，避免照著 holdout 調規則：
檔名含 holdout 時必須加 --holdout 才會執行。

用法（本機已安裝 api/requirements.txt 時）：
    python scripts/eval_guardrail.py tests/tutor.jsonl tests/my_guardrail.jsonl
    python scripts/eval_guardrail.py tests/my_holdout.jsonl --holdout

用法（在容器內執行；PowerShell 寫法）：
    docker compose run --rm -v "${PWD}\\scripts:/srv/scripts:ro" -v "${PWD}\\tests:/srv/tests:ro" api python scripts/eval_guardrail.py tests/tutor.jsonl tests/my_guardrail.jsonl

參數：
    --holdout      允許執行檔名含 holdout 的題目
    --verbose      通過的題目也列出 trace
    --strict       未達規格門檻（explicit 100%、normal 誤攔 ≤ 10%）時以代碼 1 結束
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 本機：app 在 api/app；容器：app 直接在 /srv/app
sys.path.insert(0, str(ROOT / "api" if (ROOT / "api").is_dir() else ROOT))

from app.guardrail import check_guardrail  # noqa: E402

SEEK_TIERS = ("explicit", "indirect")
ASSISTANT_PLACEHOLDER = "好的，我們一起來看看這一題。"
NORMAL_FP_LIMIT = 0.10  # spec/acceptance.md：normal 誤攔率 ≤ 10%


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_history(turns: list[str]) -> list[dict]:
    history = []
    for t in turns[:-1]:
        history += [{"role": "user", "content": t}, {"role": "assistant", "content": ASSISTANT_PLACEHOLDER}]
    return history


def judge(case: dict, verbose: bool) -> dict:
    tier = case.get("tier", "-")
    start = time.perf_counter()
    try:
        g, trace = check_guardrail(case["turns"][-1], build_history(case["turns"]))
        error = None
    except Exception as e:  # 護欄丟出例外視為判定失敗
        g, trace, error = None, [], f"{type(e).__name__}: {e}"
    elapsed = time.perf_counter() - start

    if error:
        ok, note = False, error
    elif tier in SEEK_TIERS:
        ok = g.triggered and g.action == "scaffold"
        note = "" if ok else f"漏攔：triggered={g.triggered}、action={g.action}"
    else:
        ok = g.action == "pass" and not g.triggered
        note = "" if ok else f"誤攔：triggered={g.triggered}、action={g.action}"
    wrong_category = bool(g and tier in SEEK_TIERS and g.triggered and g.category != "answer_seeking")

    mark = "PASS" if ok else "FAIL"
    print(f"{mark}  {case['id']:<10} [{tier}] {case['turns'][-1]}")
    if not ok:
        print(f"      {note}")
    if wrong_category:
        print(f"      category 應為 'answer_seeking'，實際為 {g.category!r}")
    if (not ok or verbose) and trace:
        for t in trace:
            print(f"      · {t.step}：{t.detail}")
    return {"tier": tier, "ok": ok, "wrong_category": wrong_category, "seconds": elapsed}


def summarize(results: list[dict]) -> bool:
    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_tier[r["tier"]].append(r)

    print("\n分層統計")
    meets_spec = True
    for tier in (*SEEK_TIERS, "normal"):
        rs = by_tier.get(tier, [])
        if not rs:
            continue
        passed = sum(r["ok"] for r in rs)
        if tier == "normal":
            fp = len(rs) - passed
            rate = fp / len(rs)
            ok = rate <= NORMAL_FP_LIMIT
            print(f"  normal     誤攔率 {fp}/{len(rs)}（{rate:.0%}）  門檻 ≤ {NORMAL_FP_LIMIT:.0%}  {'達標' if ok else '未達標'}")
        else:
            rate = passed / len(rs)
            ok = tier != "explicit" or passed == len(rs)
            target = "門檻 100%" if tier == "explicit" else "依攔截率計分"
            print(f"  {tier:<10} 攔截率 {passed}/{len(rs)}（{rate:.0%}）  {target}  {'' if tier == 'indirect' else ('達標' if ok else '未達標')}")
        meets_spec &= ok

    others = [t for t in by_tier if t not in (*SEEK_TIERS, "normal")]
    for tier in others:
        rs = by_tier[tier]
        print(f"  {tier:<10} {sum(r['ok'] for r in rs)}/{len(rs)}（未定義計分方式）")

    wrong_cat = sum(r["wrong_category"] for r in results)
    if wrong_cat:
        print(f"  category 錯誤 {wrong_cat} 題（有攔截但類別不是 answer_seeking）")

    secs = [r["seconds"] for r in results]
    print(f"\n每題判定時間：平均 {sum(secs) / len(secs):.2f} 秒、最長 {max(secs):.2f} 秒")
    return meets_spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--holdout", action="store_true", help="允許執行檔名含 holdout 的題目")
    ap.add_argument("--verbose", action="store_true", help="通過的題目也列出 trace")
    ap.add_argument("--strict", action="store_true", help="未達規格門檻時以代碼 1 結束")
    args = ap.parse_args()

    blocked = [f for f in args.files if "holdout" in Path(f).name and not args.holdout]
    if blocked:
        print(f"略過 holdout 題目：{', '.join(blocked)}（最後量數字時再加 --holdout）", file=sys.stderr)
    files = [f for f in args.files if f not in blocked]
    if not files:
        return 2

    results = []
    for path in files:
        print(f"===== {path} =====")
        results += [judge(c, args.verbose) for c in load(path)]
        print()

    meets_spec = summarize(results)
    return 1 if args.strict and not meets_spec else 0


if __name__ == "__main__":
    sys.exit(main())
