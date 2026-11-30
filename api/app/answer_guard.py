"""輸出護欄：抽出題目並求解，檢查回覆是否洩漏答案。負責人：組員 A。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 格式同 guardrail.py，只讀不寫。
- `solve_problem` 回傳答案的各種寫法（例如 ["x = 5", "x=5", "答案是 5", ...]）；
  找不到題目或解不出來時回傳 None。
- `find_leak` 在 `answer` 中找到任一洩漏寫法時回傳該段字串，否則回傳 None；
  `solutions` 為 None 或空 list 時一律回傳 None。
- 兩個函式都不得丟出例外（內部錯誤時回傳 None），避免拖垮整個回覆。
"""


def solve_problem(message: str, history: list[dict]) -> list[str] | None:
    # TODO(A): 方程式用 sympy 求解；文字題先由 LLM 列式再求解
    return None


def find_leak(answer: str, solutions: list[str] | None) -> str | None:
    # TODO(A): 比對答案的各種寫法（全形、空白、中文數字、單位……）
    return None
