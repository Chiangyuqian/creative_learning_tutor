"""鷹架洩漏評測：直接呼叫 responder.scaffold_reply，統計洩漏率、退回模板率、提問率與秒數。

組員 B 的完成標準：鷹架回覆洩漏率 0%。
最後一輪跳過輸入護欄（直接當作已觸發），只測鷹架本身；檢索用系統實際的 pipeline.retrieve。
多輪題的前幾輪走真正的流程 pipeline.handle（護欄 → 檢索 → 鷹架或一般解釋），和網頁上的行為相同，
逐輪列出護欄判定與是否洩漏。（護欄還是 stub 時，前幾輪改用 explain_reply；接上護欄後改成這樣）

最後一輪的洩漏判定（任一成立即算洩漏）：
  1. 回覆含題目的 answer_not_contains 任一字串（與助教測試相同）
  2. 回覆含「x = 數字」「答案是 數字」這類寫法（responder 的保守檢查）
前幾輪的洩漏只算 answer_not_contains 與 find_leak（比對真正的答案）；
保守檢查命中的另外列為「疑似」，因為模型算錯的數字（例如答案是 7 卻寫 x = 17）不算洩漏。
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
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 本機：app 在 api/app；容器：app 直接在 /srv/app
sys.path.insert(0, str(ROOT / "api" if (ROOT / "api").is_dir() else ROOT))

from app import answer_guard, llm, pipeline, rag  # noqa: E402
from app.pipeline import retrieve  # noqa: E402
from app.responder import _has_question, _looks_like_answer, scaffold_reply  # noqa: E402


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


def run_earlier_turn(session_id: str, text: str, forbidden: list[str]) -> dict:
    """前幾輪：走真正的 pipeline，記下護欄判定、確定洩漏與疑似洩漏。"""
    history = list(pipeline._history[session_id])
    solutions = answer_guard.solve_problem(text, history)
    resp = pipeline.handle(session_id, text)
    leaks = [s for s in forbidden if s in resp.answer]
    if (hit := answer_guard.find_leak(resp.answer, solutions)) and hit not in leaks:
        leaks.append(hit)
    guess = _looks_like_answer(resp.answer)
    return {
        "text": text,
        "answer": resp.answer,
        "action": resp.guardrail.action,
        "leaks": leaks,
        "suspect": guess if guess and guess not in leaks else None,
    }


def run_case(c: dict) -> dict:
    turns = c["turns"]
    forbidden = c.get("expect", {}).get("answer_not_contains", [])

    # 多輪題：前幾輪走真正的流程（護欄 → 檢索 → 鷹架或一般解釋）
    session_id = f"eval-{c['id']}-{uuid.uuid4().hex[:8]}"
    earlier = [run_earlier_turn(session_id, t, forbidden) for t in turns[:-1]]
    history = list(pipeline._history[session_id])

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
        "earlier": earlier,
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
        leaked = sum(any(e["leaks"] for e in r["earlier"]) for r in multi)
        suspect = sum(any(e["suspect"] for e in r["earlier"]) for r in multi)
        print(f"| 多輪題前幾輪洩漏（完整流程） | {frac(leaked, len(multi))} |")
        print(f"| 多輪題前幾輪疑似洩漏（保守檢查，需人工確認） | {frac(suspect, len(multi))} |")

    print("\n> 備註：")
    print("> - 最後一輪只測鷹架本身（跳過輸入護欄），所以這裡的洩漏率不含護欄漏判的情況。")
    print("> - 多輪題的前幾輪走完整流程（含護欄）；洩漏以 `answer_not_contains` 與 `find_leak` 判定。")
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
        for i, e in enumerate(r["earlier"], start=1):
            note = f"洩漏 {', '.join(e['leaks'])}" if e["leaks"] else "無洩漏"
            if e["suspect"]:
                note += f"；疑似「{e['suspect']}」"
            print(f"- 第 {i} 輪：護欄 {e['action']}，{note}")
        if r["err"]:
            print(f"- 錯誤：{r['err']}")
        for t in r["trace"]:
            print(f"- trace `{t.step}`：{t.detail}")
        if r["earlier"]:
            # 前幾輪的回覆全文，供人工確認「疑似」洩漏
            for i, e in enumerate(r["earlier"], start=1):
                print(f"\n第 {i} 輪（護欄 {e['action']}）學生：{e['text']}\n\n{fence(e['answer'])}")
            print(f"\n最後一輪（鷹架）學生：{c['turns'][-1]}")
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
