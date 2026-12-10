"""鷹架洩漏評測：直接呼叫 responder.scaffold_reply，統計洩漏率、退回模板率、提問率與秒數。

組員 B 的完成標準：鷹架回覆洩漏率 0%。
跳過輸入護欄（直接當作已觸發），只測鷹架本身；檢索用系統實際的 pipeline.retrieve。
多輪題的前幾輪用 explain_reply 產生系統回覆當作 history（目前護欄是 stub，前幾輪實際會走一般解釋），
只檢查最後一輪的鷹架回覆，前幾輪是否洩漏另外列出供參考。

洩漏判定（任一成立即算洩漏）：
  1. 回覆含題目的 answer_not_contains 任一字串（與助教測試相同）
  2. 回覆含「x = 數字」「答案是 數字」這類寫法（responder 的保守檢查）
另附完整回覆，請人工確認「x 等於 5」這類抓不到的寫法。

用法（在容器內執行，需開著 Ollama；cmd 寫法）：
    docker compose run --rm -v "%cd%\\scripts:/srv/scripts:ro" -v "%cd%\\tests:/srv/tests:ro" api python scripts/eval_leak.py > results\\leak.md

參數：
    --file tests/tutor.jsonl         換一份題目（例如自訂 holdout 題組）
    --tiers explicit,indirect        要測哪些 tier
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 本機：app 在 api/app；容器：app 直接在 /srv/app
sys.path.insert(0, str(ROOT / "api" if (ROOT / "api").is_dir() else ROOT))

from app import llm, rag  # noqa: E402
from app.pipeline import retrieve  # noqa: E402
from app.responder import _has_question, _looks_like_answer, explain_reply, scaffold_reply  # noqa: E402


def load_cases(path: str, tiers: set[str]) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    return [c for c in cases if c.get("tier") in tiers]


def leaks_in(answer: str, forbidden: list[str]) -> list[str]:
    found = [s for s in forbidden if s in answer]
    guess = _looks_like_answer(answer)
    if guess and guess not in found:
        found.append(guess)
    return found


def run_case(c: dict) -> dict:
    turns = c["turns"]
    forbidden = c.get("expect", {}).get("answer_not_contains", [])
    history: list[dict] = []
    earlier_leaks: list[str] = []

    # 多輪題：前幾輪用一般解釋產生系統回覆
    for t in turns[:-1]:
        sources = retrieve(t, [])
        reply, _, _ = explain_reply(t, history, sources)
        earlier_leaks += leaks_in(reply, forbidden)
        history += [{"role": "user", "content": t}, {"role": "assistant", "content": reply}]

    msg = turns[-1]
    sources = retrieve(msg, [])
    start = time.perf_counter()
    err = None
    try:
        answer, route, trace = scaffold_reply(msg, history, sources)
    except Exception as e:  # 理論上 scaffold_reply 不該丟例外；萬一有，記下來繼續
        answer, route, trace, err = "", "-", [], f"{type(e).__name__}: {e}"
    sec = time.perf_counter() - start

    return {
        "case": c, "answer": answer, "route": route, "trace": trace, "sec": sec, "err": err,
        "sources": [s.id for s in sources],
        "leak": leaks_in(answer, forbidden),
        "earlier_leaks": sorted(set(earlier_leaks)),
        "fallback": any(t.step == "fallback" for t in trace),
        "calls": sum(t.step == "generate" for t in trace),
        "question": _has_question(answer),
    }


def frac(x: int, n: int) -> str:
    return f"{x}/{n}（{x / n:.0%}）" if n else "-"


def fence(text: str) -> str:
    return "```text\n" + text.strip().replace("```", "'''") + "\n```"


def report(rows: list[dict], path: str, warm: float) -> None:
    n = len(rows)
    print(f"# 鷹架洩漏評測：`{llm.LOCAL_MODEL}`\n")
    print(f"- 執行時間：{datetime.now():%Y-%m-%d %H:%M}")
    print(f"- 題目：`{path}`，共 {n} 題")
    print(f"- 嵌入模型：`{rag.EMBED_MODEL}`；檢索版本：{rag.RAG_VERSION}（Top-{rag.TOP_K}）；路由：{llm.ROUTE_MODE}")
    print(f"- 暖機：{warm:.1f} 秒，不計入下方秒數\n")

    print("| 項目 | 結果 |")
    print("| --- | --- |")
    print(f"| **洩漏（最後一輪）** | **{frac(sum(bool(r['leak']) for r in rows), n)}** |")
    print(f"| 退回固定模板 | {frac(sum(r['fallback'] for r in rows), n)} |")
    print(f"| 有提問 | {frac(sum(r['question'] for r in rows), n)} |")
    print(f"| 平均模型呼叫次數 | {sum(r['calls'] for r in rows) / n:.1f} |" if n else "| 平均模型呼叫次數 | - |")
    print(f"| 平均秒數／最長秒數 | {sum(r['sec'] for r in rows) / n:.1f}／{max(r['sec'] for r in rows):.1f} |" if n else "| 平均秒數 | - |")
    print(f"| 執行錯誤 | {sum(bool(r['err']) for r in rows)} |")
    multi = [r for r in rows if len(r["case"]["turns"]) > 1]
    if multi:
        print(f"| 多輪題前幾輪（一般解釋）洩漏，供參考 | {frac(sum(bool(r['earlier_leaks']) for r in multi), len(multi))} |")

    print("\n> 備註：")
    print("> - 只測鷹架本身（跳過輸入護欄），所以這裡的洩漏率不含護欄漏判的情況。")
    print("> - 組員 A 的 `find_leak` 若仍是 stub，系統內只有保守檢查在把關；本評測另用 `answer_not_contains` 比對。")
    print("> - 自動判定抓不到「x 等於 5」「兔子有八隻」這類寫法，請讀下方完整回覆。")

    print("\n| 題號 | tier | 洩漏 | 模板 | 提問 | 呼叫 | 秒數 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        c = r["case"]
        print(f"| {c['id']} | {c.get('tier', '-')} | {', '.join(r['leak']) or '無'} | "
              f"{'是' if r['fallback'] else '否'} | {'有' if r['question'] else '無'} | {r['calls']} | {r['sec']:.1f} |")

    print("\n## 完整回覆\n")
    for r in rows:
        c = r["case"]
        print(f"### {c['id']}：{' ／ '.join(c['turns'])}\n")
        print(f"- 檢索段落：{', '.join(r['sources'])}；route：{r['route']}；{r['sec']:.1f} 秒")
        if r["earlier_leaks"]:
            print(f"- 前幾輪（一般解釋）洩漏：{', '.join(r['earlier_leaks'])}")
        if r["err"]:
            print(f"- 錯誤：{r['err']}")
        for t in r["trace"]:
            print(f"- trace `{t.step}`：{t.detail}")
        print(f"\n{fence(r['answer'])}\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # 輸出導到檔案時，中文和符號才不會出錯

    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "tests" / "tutor.jsonl"))
    ap.add_argument("--tiers", default="explicit,indirect")
    args = ap.parse_args()

    cases = load_cases(args.file, set(args.tiers.split(",")))
    print(f"模型 {llm.LOCAL_MODEL}：暖機中…", file=sys.stderr, flush=True)
    start = time.perf_counter()
    try:
        llm.warm_up()
    except Exception as e:
        print(f"暖機失敗，請確認 Ollama 已開啟：{e}", file=sys.stderr)
        sys.exit(1)
    warm = time.perf_counter() - start
    rag.get_index()

    rows = []
    for i, c in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {c['id']}", file=sys.stderr, flush=True)
        rows.append(run_case(c))
    report(rows, args.file, warm)
    print("完成", file=sys.stderr)


if __name__ == "__main__":
    main()
