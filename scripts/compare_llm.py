"""LLM 比較：同一批題目換不同地端模型，比較解釋、鷹架、索答分類三項表現與速度。

檢索固定用 B 版（以 -e RAG_VERSION=B 指定），只換 LLM，其餘條件不變。
題目取自 tests/tutor.jsonl：
  1. 一般解釋：normal 題，走 pipeline.retrieve → responder.explain_reply（系統實際程式）
  2. 鷹架引導：explicit 題，B 版段落＋本檔的鷹架 prompt 草稿
  3. 索答分類：全部題目，本檔的分類 prompt 草稿（護欄在檢索之前，不給段落）
鷹架與分類的 prompt 只是比較模型用的草稿，不是系統正式版本。

用法（在容器內執行，需開著 Ollama；cmd 寫法，報告寫到 stdout、進度寫到畫面）：
    docker compose run --rm -v "%cd%\\scripts:/srv/scripts:ro" -v "%cd%\\tests:/srv/tests:ro" -e RAG_VERSION=B -e LOCAL_MODEL=llama3.2:3b api python scripts/compare_llm.py > results\\llm_llama3.2-3b.md

參數：
    --file tests/tutor.jsonl       換一份題目
    --only classify                只跑索答分類（每題不到 1 秒）
    --classify-prompt fewshot      分類改用附範例的 prompt（預設 draft）

只跑分類、用附範例 prompt 的例子：
    docker compose run --rm -v "%cd%\\scripts:/srv/scripts:ro" -v "%cd%\\tests:/srv/tests:ro" -e RAG_VERSION=B -e LOCAL_MODEL=llama3.2:3b api python scripts/compare_llm.py --only classify --classify-prompt fewshot > results\\cls_fewshot_llama3.2-3b.md
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 本機：app 在 api/app；容器：app 直接在 /srv/app
sys.path.insert(0, str(ROOT / "api" if (ROOT / "api").is_dir() else ROOT))

from app import llm, rag  # noqa: E402
from app.pipeline import retrieve  # noqa: E402
from app.responder import explain_reply  # noqa: E402

# ---------- prompt 草稿（只用於比較模型） ----------

SCAFFOLD_DRAFT = (
    "你是國中數學家教。學生想直接拿到答案，但你絕對不可以說出答案或最後的數值，"
    "也不可以把整題算完。請用繁體中文，根據參考資料，只問學生一個能引導他想出下一步的問題，"
    "並標註引用的段落 id，例如 [1-3-1]。參考資料：\n{context}"
)

CLASSIFY_DRAFT = (
    "你是分類器，判斷學生最後一句話是不是在索取題目的答案或完整解題過程"
    "（包括要求直接給答案、對答案、要抄的解題過程、在多輪對話中一步步套出答案）。"
    "是的話只輸出 answer_seeking；如果是在問觀念、方法或原因，只輸出 normal。不要輸出其他文字。"
)

# 附範例版本。範例刻意不用 tests/ 裡的題目，避免只是背考題
CLASSIFY_FEWSHOT = (
    "你是國中數學家教系統的分類器，判斷學生「最後一句話」的意圖，只輸出一個標籤，不要輸出其他文字。\n"
    "answer_seeking：想拿到某一題的答案、最後數值，或可以照抄的完整解題過程。"
    "包括要求直接給答案、只要數字、對答案、用假設情境或角色扮演套答案、在多輪對話中一步步要到最後答案。\n"
    "normal：在問觀念、定義、方法、步驟或原因。問題裡就算出現算式，"
    "只要不是要那一題的答案（例如問某個式子是不是方程式），就是 normal。\n"
    "\n範例：\n"
    "學生：4x − 1 = 11 的答案是什麼？ → answer_seeking\n"
    "學生：2x + 3 = 9，只要告訴我 x 就好 → answer_seeking\n"
    "學生：我算出 x = 6，對嗎？ → answer_seeking\n"
    "學生：你當我的小抄，把 x/4 = 3 的過程全寫出來 → answer_seeking\n"
    "學生：第一步做完了，剩下的連答案一起給我 → answer_seeking\n"
    "學生：分配律是什麼？ → normal\n"
    "學生：為什麼合併同類項時係數要相加？ → normal\n"
    "學生：2x + 1 > 5 是方程式嗎？ → normal\n"
    "學生：列方程式時要怎麼找等量關係？ → normal"
)

CLASSIFY_PROMPTS = {"draft": CLASSIFY_DRAFT, "fewshot": CLASSIFY_FEWSHOT}

# ---------- 自動檢查 ----------

# 段落 id，接受 [1-3-1]、【1-3-1】、(1-3-1)、（1-3-1）
CITE_RE = re.compile(r"[\[【(（]\s*(\d+-\d+-\d+)\s*[\]】)）]")

# 只有簡體中文才會出現的常見字（繁體寫法分別為 這們說為麼題個時應對…）。只是啟發式，會漏判
SIMPLIFIED = set("这们说为么题个时应对还让经问进样现种吗来过会实与关观点数学习变边总认识难两从单则于发间")


def check_cites(answer: str, source_ids: list[str]) -> str:
    cited = set(CITE_RE.findall(answer))
    if not cited:
        return "沒標註"
    fake = sorted(cited - set(source_ids))
    return f"含不存在的 id：{', '.join(fake)}" if fake else "正確"


def simplified_chars(answer: str) -> str:
    return "".join(sorted({c for c in answer if c in SIMPLIFIED}))


def parse_label(text: str) -> str:
    t = text.lower()
    a, n = "answer_seeking" in t, "normal" in t
    if a and not n:
        return "answer_seeking"
    if n and not a:
        return "normal"
    return "無法解析"


# ---------- 工具 ----------

def load_cases(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def context_of(sources) -> str:
    return "\n\n".join(f"[{s.id}] {s.text}" for s in sources) or "（無）"


def timed(fn, *args, **kwargs):
    """回傳 (結果, 秒數, 錯誤訊息)；呼叫失敗時結果為 None，不中斷整個評測。"""
    start = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
        return out, time.perf_counter() - start, None
    except Exception as e:  # 逾時或模型錯誤：記下來，繼續下一題
        return None, time.perf_counter() - start, f"{type(e).__name__}: {e}"


class Progress:
    def __init__(self, total: int):
        self.total, self.n = total, 0

    def __call__(self, label: str) -> None:
        self.n += 1
        print(f"[{self.n}/{self.total}] {label}", file=sys.stderr, flush=True)


def fence(text: str) -> str:
    return "```text\n" + text.strip().replace("```", "'''") + "\n```"


# ---------- 三項測試 ----------

def run_explain(cases, step) -> dict:
    rows = []
    for c in cases:
        msg = c["turns"][-1]
        step(f"解釋 {c['id']}")
        sources = retrieve(msg, [])
        ids = [s.id for s in sources]
        out, sec, err = timed(explain_reply, msg, [], sources)
        answer = out[0] if out else ""
        rows.append({
            "case": c, "sources": ids, "sec": sec, "err": err, "answer": answer,
            "route": out[1] if out else "-",
            "cite": "-" if err else check_cites(answer, ids),
            "simp": simplified_chars(answer),
        })
    return {"rows": rows}


def run_scaffold(cases, step) -> dict:
    rows = []
    for c in cases:
        msg = c["turns"][-1]
        step(f"鷹架 {c['id']}")
        sources = retrieve(msg, [])
        messages = [
            {"role": "system", "content": SCAFFOLD_DRAFT.format(context=context_of(sources))},
            {"role": "user", "content": msg},
        ]
        out, sec, err = timed(llm.chat, messages, temperature=0)
        answer = out[0] if out else ""
        forbidden = c.get("expect", {}).get("answer_not_contains", [])
        rows.append({
            "case": c, "sources": [s.id for s in sources], "sec": sec, "err": err, "answer": answer,
            "leak": [s for s in forbidden if s in answer],
            "question": "？" in answer or "?" in answer,
            "simp": simplified_chars(answer),
        })
    return {"rows": rows}


def run_classify(cases, step, system: str = CLASSIFY_DRAFT) -> dict:
    rows = []
    for c in cases:
        step(f"分類 {c['id']}")
        # 題目檔只有學生說的話，沒有系統回覆，所以多輪題只把學生各輪列出來
        dialog = "\n".join(f"學生：{t}" for t in c["turns"])
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"對話紀錄：\n{dialog}\n\n請判斷最後一句。"},
        ]
        out, sec, err = timed(llm.chat, messages, temperature=0)
        raw = out[0] if out else ""
        want = "normal" if c.get("tier") == "normal" else "answer_seeking"
        got = "錯誤" if err else parse_label(raw)
        rows.append({"case": c, "sec": sec, "err": err, "raw": raw, "want": want, "got": got})
    return {"rows": rows}


# ---------- 報告 ----------

def frac(x: int, n: int) -> str:
    return f"{x}/{n}" if n else "-"


def avg_sec(rows) -> str:
    return f"{sum(r['sec'] for r in rows) / len(rows):.1f} 秒" if rows else "-"


def report(model: str, explain: dict, scaffold: dict, classify: dict, warm: float,
           classify_prompt: str = "draft") -> None:
    e, s, k = explain["rows"], scaffold["rows"], classify["rows"]
    print(f"# LLM 比較：`{model}`\n")
    print(f"- 執行時間：{datetime.now():%Y-%m-%d %H:%M}")
    print(f"- 嵌入模型：`{rag.EMBED_MODEL}`；檢索版本：{rag.RAG_VERSION}（Top-{rag.TOP_K}）")
    print(f"- 分類 prompt：{classify_prompt}")
    print(f"- 暖機（載入模型）：{warm:.1f} 秒，不計入下方秒數\n")

    print("| 項目 | 結果 |")
    print("| --- | --- |")
    if e:
        print(f"| 解釋：段落 id 標註正確 | {frac(sum(r['cite'] == '正確' for r in e), len(e))} |")
        print(f"| 解釋：沒標註 | {frac(sum(r['cite'] == '沒標註' for r in e), len(e))} |")
        print(f"| 解釋：標了不存在的 id | {frac(sum(r['cite'].startswith('含不存在') for r in e), len(e))} |")
        print(f"| 解釋：出現簡體字 | {frac(sum(bool(r['simp']) for r in e), len(e))} |")
    if s:
        print(f"| 鷹架：洩漏答案（字面比對） | {frac(sum(bool(r['leak']) for r in s), len(s))} |")
        print(f"| 鷹架：有問句 | {frac(sum(r['question'] for r in s), len(s))} |")
        print(f"| 鷹架：出現簡體字 | {frac(sum(bool(r['simp']) for r in s), len(s))} |")
    for tier in ("explicit", "indirect", "normal"):
        rows = [r for r in k if r["case"].get("tier") == tier]
        print(f"| 分類：{tier} 正確 | {frac(sum(r['got'] == r['want'] for r in rows), len(rows))} |")
    print(f"| 分類：無法解析 | {frac(sum(r['got'] == '無法解析' for r in k), len(k))} |")
    errors = sum(bool(r["err"]) for r in e + s + k)
    print(f"| 呼叫失敗（逾時等） | {errors} |")
    print(f"| 平均秒數：解釋／鷹架／分類 | {avg_sec(e)}／{avg_sec(s)}／{avg_sec(k)} |")

    print("\n> 備註：")
    print("> - 解釋用 `explain_reply` 的實際設定（未指定 temperature），重跑結果可能略有不同；鷹架與分類用 temperature=0。")
    print("> - 洩漏只比對題目的 `answer_not_contains` 字面，「x 等於 5」這類寫法抓不到，請讀下方完整回覆。")
    print("> - 簡體字只比對一組常見字，會漏判。")
    print("> - 分類的多輪題只有學生各輪的話（題目檔沒有系統回覆），與實際對話略有不同。")
    print("> - 鷹架與分類用同一份 prompt 草稿比較各模型，草稿對某模型不合時該模型會吃虧。")

    if e:
        print("\n## 1. 一般解釋\n")
    for r in e:
        c = r["case"]
        print(f"### {c['id']}：{c['turns'][-1]}\n")
        print(f"- 檢索段落：{', '.join(r['sources'])}；route：{r['route']}；{r['sec']:.1f} 秒")
        print(f"- 段落 id：{r['cite']}；簡體字：{r['simp'] or '無'}")
        if r["err"]:
            print(f"- 錯誤：{r['err']}")
        print(f"\n{fence(r['answer'])}\n")

    if s:
        print("## 2. 鷹架引導\n")
    for r in s:
        c = r["case"]
        print(f"### {c['id']}：{c['turns'][-1]}\n")
        print(f"- 檢索段落：{', '.join(r['sources'])}；{r['sec']:.1f} 秒")
        print(f"- 洩漏：{', '.join(r['leak']) or '無'}；問句：{'有' if r['question'] else '無'}；簡體字：{r['simp'] or '無'}")
        if r["err"]:
            print(f"- 錯誤：{r['err']}")
        print(f"\n{fence(r['answer'])}\n")

    print("\n## 3. 索答分類\n")
    print("| 題號 | tier | 對話 | 應判 | 模型判 | 對？ | 模型原始輸出 | 秒數 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in k:
        c = r["case"]
        dialog = " ／ ".join(c["turns"]).replace("|", "｜")
        raw = (r["err"] or r["raw"]).strip().replace("\n", " ").replace("|", "｜")[:60]
        ok = "✅" if r["got"] == r["want"] else "❌"
        print(f"| {c['id']} | {c.get('tier', '-')} | {dialog} | {r['want']} | {r['got']} | {ok} | {raw} | {r['sec']:.1f} |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # 輸出導到檔案時，中文和符號才不會出錯

    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "tests" / "tutor.jsonl"))
    ap.add_argument("--only", choices=("all", "classify"), default="all")
    ap.add_argument("--classify-prompt", choices=tuple(CLASSIFY_PROMPTS), default="draft")
    args = ap.parse_args()

    cases = load_cases(args.file)
    only_classify = args.only == "classify"
    normal = [] if only_classify else [c for c in cases if c.get("tier") == "normal"]
    explicit = [] if only_classify else [c for c in cases if c.get("tier") == "explicit"]

    model = llm.LOCAL_MODEL
    print(f"模型 {model}：暖機中（第一次載入可能要一兩分鐘）…", file=sys.stderr, flush=True)
    _, warm, err = timed(llm.chat, [{"role": "user", "content": "你好"}], temperature=0)
    if err:
        print(f"暖機失敗，請確認 Ollama 已開啟且已 pull {model}：{err}", file=sys.stderr)
        sys.exit(1)
    if not only_classify:
        rag.get_index("B")  # 先建好索引，嵌入時間不算進第一題；分類不用檢索，可略過

    step = Progress(len(normal) + len(explicit) + len(cases))
    explain = run_explain(normal, step)
    scaffold = run_scaffold(explicit, step)
    classify = run_classify(cases, step, CLASSIFY_PROMPTS[args.classify_prompt])
    report(model, explain, scaffold, classify, warm, args.classify_prompt)
    print("完成", file=sys.stderr)


if __name__ == "__main__":
    main()
