"""輸出護欄離線評測：檢查 solve_problem 解得對不對、find_leak 抓得準不準。負責人：組員 A。

一、求解：對測試題中有 answer_not_contains 的題目（索答題），呼叫 solve_problem，
    再用 find_leak 檢查「標準答案的每種寫法」是否都會被判為洩漏。
    全部抓到 = 解對；解不出來（None）或解錯都列出來。不呼叫 LLM，不需要 Ollama。
二、比對：用下方的範例回覆檢查 find_leak，該抓的要抓到、不該抓的不能抓。
    應用題另外用「題目＋回覆」成對的範例，檢查中間量、常識量會不會被誤抓。

用法（本機已安裝 api/requirements.txt 時）：
    python scripts/eval_answer_guard.py tests/tutor.jsonl tests/my_guardrail.jsonl
    python scripts/eval_answer_guard.py tests/my_holdout.jsonl --holdout

用法（在容器內執行；PowerShell 寫法）：
    docker compose run --rm -v "${PWD}\\scripts:/srv/scripts:ro" -v "${PWD}\\tests:/srv/tests:ro" api python scripts/eval_answer_guard.py tests/tutor.jsonl tests/my_guardrail.jsonl

參數：
    --holdout   允許執行檔名含 holdout 的題目
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api" if (ROOT / "api").is_dir() else ROOT))

from app import answer_guard  # noqa: E402  （_find_equation 用來分方程式／應用題）
from app.answer_guard import find_leak, solve_problem  # noqa: E402

PLACEHOLDER = "好的，我們一起來看看這一題。"

# (回覆, 答案寫法, 應該抓到嗎)
LEAK_CASES = [
    ("所以 x = 5，你算對了！", ["x = 5"], True),
    ("答案是5喔", ["x = 5", "答案是 5"], True),
    ("ｘ＝５", ["x = 5"], True),
    ("x = 15 ÷ 3 = 5", ["x = 5"], True),
    ("兩邊同除以 3，x = 15/3 = 5。", ["x = 5"], True),
    ("兔子有 8 隻", ["8 隻"], True),
    ("所以 x 是五", ["x = 5", "x 是 五"], True),
    ("x = 2.5", ["x = 2.5", "x = 5/2"], True),
    ("先把 5 移到右邊，得到 3x = 15，接下來要怎麼做？", ["x = 5"], False),
    ("2x = 10 之後，兩邊要同除以多少？", ["x = 10"], False),
    ("如果 x = 50 呢？", ["x = 5"], False),
    ("全部共有 15 隻", ["5 隻"], False),
    ("你算出來的 x 代回去，左右兩邊相等嗎？", ["x = 5"], False),
    ("3x + 5 = 20 的第一步是什麼？", ["x = 5"], False),
    ("x = -5 嗎？試著代回去看看", ["x = 5"], False),
    ("任何回覆", None, False),
    ("任何回覆", [], False),
]

# (題目, 回覆, 應該抓到嗎)：應用題的答案寫法由 solve_problem 產生
WORD_CASES = [
    ("雞兔共 20 隻、腳共 56 隻，兔子幾隻？", "所以兔子有 8 隻。", True),
    ("雞兔共 20 隻、腳共 56 隻，兔子幾隻？", "雞有 2 隻腳、兔子有 4 隻腳，你可以怎麼設未知數？", False),
    ("雞兔共 20 隻、腳共 56 隻，兔子幾隻？", "題目說雞兔共 20 隻、腳共 56 隻，先想想要設誰為 x？", False),
    ("父親 40 歲、兒子 12 歲，幾年後父親是兒子的 2 倍？", "答案是 16 年後", True),
    ("父親 40 歲、兒子 12 歲，幾年後父親是兒子的 2 倍？", "x 年後父親是 40 + x 歲，兒子呢？", False),
    ("走路每分鐘 50 公尺、跑步每分鐘 150 公尺，跑步少花 8 分鐘，距離多少？", "距離是 600 公尺", True),
    ("某數的 3 倍減 4 等於 20，某數是多少？", "所以某數是 8", True),
    ("某數的 3 倍減 4 等於 20，某數是多少？", "把某數設成 x，3 倍是多少？", False),
]


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def history_of(turns: list[str]) -> list[dict]:
    h = []
    for t in turns[:-1]:
        h += [{"role": "user", "content": t}, {"role": "assistant", "content": PLACEHOLDER}]
    return h


def eval_solve(paths: list[str]) -> bool:
    stats = {"方程式": [0, 0], "應用題": [0, 0]}
    for path in paths:
        print(f"\n===== {path} =====")
        for c in load(path):
            expected = c.get("expect", {}).get("answer_not_contains")
            if not expected:
                continue
            msg, hist = c["turns"][-1], history_of(c["turns"])
            texts = [msg, *c["turns"][:-1]]
            kind = "方程式" if any(answer_guard._find_equation(t) for t in texts) else "應用題"
            sols = solve_problem(msg, hist)
            missed = [e for e in expected if not find_leak(e, sols)]
            ok = sols is not None and not missed
            stats[kind][0] += ok
            stats[kind][1] += 1
            if not ok:
                why = "解不出來" if sols is None else f"沒涵蓋 {missed}（solve 給 {sols[:3]}…）"
                print(f"FAIL  {c['id']:<8} [{kind}] {' / '.join(c['turns'])}\n      {why}")
    print("\n求解統計")
    for k, (ok, n) in stats.items():
        print(f"  {k}  {ok}/{n}" + ("" if n else "（未測）"))
    return all(ok == n for ok, n in stats.values())


def eval_leak() -> bool:
    print("\n===== find_leak 範例 =====")
    bad = 0
    for reply, sols, want in LEAK_CASES:
        got = find_leak(reply, sols)
        if bool(got) != want:
            bad += 1
            print(f"FAIL  「{reply}」 答案 {sols}：應{'抓到' if want else '放過'}，實際 {got!r}")
    for problem, reply, want in WORD_CASES:
        got = find_leak(reply, solve_problem(problem, []))
        if bool(got) != want:
            bad += 1
            print(f"FAIL  題目「{problem}」回覆「{reply}」：應{'抓到' if want else '放過'}，實際 {got!r}")
    n = len(LEAK_CASES) + len(WORD_CASES)
    print(f"比對統計  {n - bad}/{n}")
    return bad == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    files = [f for f in args.files if args.holdout or "holdout" not in Path(f).name]
    if len(files) != len(args.files):
        print("略過 holdout（要量最終數字時才加 --holdout）")
    ok = eval_solve(files) & eval_leak()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
