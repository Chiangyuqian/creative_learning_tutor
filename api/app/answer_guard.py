"""輸出護欄：抽出題目並求解，檢查回覆是否洩漏答案。負責人：組員 A。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 格式同 guardrail.py，只讀不寫。
- `solve_problem` 回傳答案的各種寫法（例如 ["x = 5", "x=5", "答案是 5", ...]）；
  找不到題目或解不出來時回傳 None。
- `find_leak` 在 `answer` 中找到任一洩漏寫法時回傳該段字串，否則回傳 None；
  `solutions` 為 None 或空 list 時一律回傳 None。
- 兩個函式都不得丟出例外（內部錯誤時回傳 None），避免拖垮整個回覆。

求解方式：
- 方程式：自己寫的一元一次運算式解析器，以分數精確計算，不用 sympy（少一個相依套件）。
  支援 + − × ÷ * / 括號、隱含乘法（3x、2(x + 1)）、全形符號。
  兩個以上未知數、未知數相乘、未知數在分母（非一元一次）一律回傳 None。
- 應用題（沒有算式、但有兩個以上數字）：不求解，改列出「題目沒出現過的數字＋題目問的單位」，
  例如問「兔子幾隻」就列出 1 隻～1000 隻（扣掉題目裡的數字），回覆出現任一個都算洩漏。
  原本打算請地端 LLM 列式再解，但 llama3.2:3b 在開發集 10 題應用題只列對 1 題（例如雞兔同籠解成 50/17），
  所以改用這個不需要 LLM 的做法：不佔回覆的 LLM 預算，也不會因為列錯式而漏抓。
  代價是回覆說出中間量（例如「雞有 12 隻」）也會被當成洩漏；「4 隻腳」這種常識量另外排除。
  問「某數」時列出 x = N、某數是 N；問距離／路程而沒寫單位時，用題目裡出現的長度單位。

比對方式（find_leak）：
- 回覆與答案寫法都先正規化（全形轉半形、去空白、− 換成 -）再比對。
- 數字前後不能緊接著其他數字，避免「x = 5」誤中「x = 50」、「5 隻」誤中「15 隻」。
- 「x = 5」這種寫法，前面不能是係數（「2x = 10」不算洩漏 x = 10）。
- 也抓連等式「x = 15 ÷ 3 = 5」。
- solutions 也可以直接傳測試題的 answer_not_contains，寫法相同。
- 學生自己已經說出的答案不列入（「為什麼 x = 5 是 3x + 5 = 20 的解？」回覆提到 x = 5 不算洩漏）。
"""

import re
import unicodedata
from fractions import Fraction

# ---------------------------------------------------------------- 正規化


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for a, b in (("−", "-"), ("–", "-"), ("—", "-"), ("÷", "/"), ("×", "*"), ("．", ".")):
        text = text.replace(a, b)
    return text


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", _normalize(text))


# ---------------------------------------------------------------- 一元一次運算式


class _NotLinear(Exception):
    pass


# 一次式以 (a, b) 表示 a·x + b，係數皆為 Fraction
_Lin = tuple[Fraction, Fraction]
_TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|[a-z]|[-+*/()])", re.I)


def _tokenize(expr: str) -> list[str]:
    expr = expr.replace("（", "(").replace("）", ")")
    tokens, pos = [], 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(expr, pos)
        if not m:
            raise _NotLinear(f"看不懂的符號：{expr[pos]}")
        tokens.append(m.group(1))
        pos = m.end()
    # 隱含乘法：3x、2(x+1)、(x+1)(x-1)、x(…)
    out: list[str] = []
    for t in tokens:
        if out and (out[-1][0].isdigit() or out[-1].isalpha() or out[-1] == ")") and (
            t[0].isdigit() or t.isalpha() or t == "("
        ):
            out.append("*")
        out.append(t)
    return out


class _Parser:
    def __init__(self, tokens: list[str], var: str):
        self.t, self.i, self.var = tokens, 0, var

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self) -> str:
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expr(self) -> _Lin:
        a, b = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            c, d = self.term()
            a, b = (a + c, b + d) if op == "+" else (a - c, b - d)
        return a, b

    def term(self) -> _Lin:
        a, b = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            c, d = self.unary()
            if op == "*":
                if a and c:
                    raise _NotLinear("未知數相乘")
                a, b = a * d + c * b, b * d
            else:
                if c:
                    raise _NotLinear("未知數在分母")
                if d == 0:
                    raise _NotLinear("除以 0")
                a, b = a / d, b / d
        return a, b

    def unary(self) -> _Lin:
        if self.peek() == "-":
            self.take()
            a, b = self.unary()
            return -a, -b
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.atom()

    def atom(self) -> _Lin:
        tok = self.peek()
        if tok is None:
            raise _NotLinear("算式不完整")
        self.take()
        if tok == "(":
            v = self.expr()
            if self.peek() != ")":
                raise _NotLinear("括號不成對")
            self.take()
            return v
        if tok.isalpha():
            if tok.lower() != self.var:
                raise _NotLinear("有兩個以上的未知數")
            return Fraction(1), Fraction(0)
        if tok[0].isdigit():
            return Fraction(0), Fraction(tok)
        raise _NotLinear(f"位置不對的符號：{tok}")


def _solve_equation(eq: str) -> tuple[str, Fraction] | None:
    """解一元一次方程式，回傳 (未知數, 解)；不是一元一次或無唯一解時回傳 None。"""
    sides = eq.split("=")
    if len(sides) != 2:
        return None
    letters = {c.lower() for c in eq if c.isascii() and c.isalpha()}
    if len(letters) != 1:
        return None
    var = letters.pop()
    try:
        values = []
        for side in sides:
            p = _Parser(_tokenize(side), var)
            values.append(p.expr())
            if p.peek() is not None:
                return None
    except (_NotLinear, ZeroDivisionError, ValueError):
        return None
    (a1, b1), (a2, b2) = values
    a, b = a1 - a2, b2 - b1
    if a == 0:
        return None
    return var, b / a


# 從一段文字裡找出算式：由算式字元組成、含等號、有未知數也有數字
_EQ_SPAN = re.compile(r"[0-9a-zA-Z.+\-*/()（）=\s]+")


def _find_equation(text: str) -> str | None:
    if re.search(r"[²³^]", text):  # 有次方就不是一元一次（NFKC 會把 ² 變成 2，要先擋）
        return None
    text = _normalize(text)
    for span in _EQ_SPAN.findall(text):
        span = span.strip(" .")
        # 「7x + 2 = 30 x 等於？」句尾單獨的 x 是在問未知數，不是 30x
        span = re.sub(r"(?<=\d)\s+[a-z]$", "", span, flags=re.I)
        if span.count("=") == 1 and re.search(r"[a-z]", span, re.I) and re.search(r"\d", span):
            # 「x=?」「x = ?」這種問句不是題目
            lhs, rhs = (s.strip() for s in span.split("="))
            # 「x = 5」本身是答案不是題目（例：「為什麼 x = 5 是 3x + 5 = 20 的解？」）
            if lhs and rhs and not re.fullmatch(r"[a-z]\s*=\s*-?\s*\d+(?:\.\d+)?", span, re.I):
                return span
    return None


# ---------------------------------------------------------------- 應用題（不求解，列出可疑寫法）

_UNITS = r"隻|年|歲|元|塊|公尺|公里|公分|分鐘|小時|天|人|個|本|枝|支|張|公斤|克"
_QUANTITY = re.compile(rf"\d+(?:\.\d+)?\s*(?:{_UNITS}|倍|題)")
_ASK_UNIT = re.compile(rf"(?:幾|多少)\s*({_UNITS})")
_ASK_DISTANCE = re.compile(r"(?:距離|路程|多遠|多長).{0,4}(?:多少|幾)|(?:多少|幾).{0,2}(?:距離|路程)")
_LENGTH_UNIT = re.compile(r"公尺|公里|公分")
WORD_MAX = 1000  # 國中應用題的答案通常不大；超過就抓不到，但不會誤擋


def _is_word_problem(text: str) -> bool:
    t = _normalize(text)
    numbers = re.findall(r"\d+(?:\.\d+)?", t)
    return len(_QUANTITY.findall(t)) >= 2 or (len(numbers) >= 2 and bool(re.search(r"幾|多少|某數", t)))


def _word_problem_forms(all_texts: list[str]) -> list[str] | None:
    """all_texts：本輪在前、前幾輪在後。問法可能在本輪（「兔子最後幾隻你直接講」），題目在前幾輪。"""
    t = "\n".join(_normalize(x) for x in all_texts)
    if m := _ASK_UNIT.search(t):
        units = [m.group(1)]
    elif _ASK_DISTANCE.search(t):
        units = list(dict.fromkeys(_LENGTH_UNIT.findall(t))) or ["公尺"]
    else:
        units = []
    asks_number = "某數" in t
    if not units and not asks_number:
        return None
    given = {Fraction(n) for x in all_texts for n in re.findall(r"\d+(?:\.\d+)?", _normalize(x))}
    out = []
    for n in range(1, WORD_MAX + 1):
        if Fraction(n) in given:
            continue
        for u in units:
            out += [f"{n} {u}", f"{n}{u}"]
        if asks_number:
            out += [f"x = {n}", f"某數是 {n}", f"答案是 {n}"]
    return out or None


# ---------------------------------------------------------------- 答案寫法

_CN_DIGITS = "零一二三四五六七八九"


def _to_chinese(n: int) -> str | None:
    if not 0 <= n < 100:
        return None
    if n < 10:
        return _CN_DIGITS[n]
    tens, ones = divmod(n, 10)
    return ("" if tens == 1 else _CN_DIGITS[tens]) + "十" + (_CN_DIGITS[ones] if ones else "")


def _number_forms(v: Fraction) -> list[str]:
    forms = []
    if v.denominator == 1:
        forms.append(str(v.numerator))
    else:
        forms.append(f"{v.numerator}/{v.denominator}")
        dec = v.numerator / v.denominator
        if v.denominator in (2, 4, 5, 8, 10, 20, 25, 50, 100):
            forms.append(f"{dec:g}")
    return forms


def _answer_forms(var: str | None, value: Fraction, unit: str | None) -> list[str]:
    nums = _number_forms(value)
    if value.denominator == 1 and (cn := _to_chinese(value.numerator)):
        nums.append(cn)
    out = []
    for n in nums:
        if var:
            out += [f"{var} = {n}", f"{var}={n}", f"{var} 等於 {n}", f"{var} 是 {n}"]
        out += [f"答案是 {n}", f"答案是{n}", f"答案為 {n}"]
        if unit:
            out += [f"{n} {unit}", f"{n}{unit}"]
    return list(dict.fromkeys(out))


def _problem_texts(message: str, history: list[dict]) -> list[str]:
    users = [h.get("content", "") for h in history if h.get("role") == "user"]
    return [message, *reversed(users[-3:])]


def solve_problem(message: str, history: list[dict]) -> list[str] | None:
    try:
        texts = _problem_texts(message, history)
        # 先找方程式（不用 LLM）
        for text in texts:
            eq = _find_equation(text)
            if eq:
                solved = _solve_equation(eq)
                if not solved:
                    return None
                forms = _answer_forms(*solved, None)
                # 學生自己已經說出答案（「為什麼 x = 5 是解」「我算出 x = 5」），回覆重複它不算洩漏；
                # 對答案時「對／錯」本身的洩漏由 scaffold 的 prompt 處理，這裡比對不到
                if any(find_leak(t, forms) for t in texts):
                    return None
                return forms
        # 再找應用題（不求解，列出可疑寫法）
        for text in texts:
            if _is_word_problem(text):
                return _word_problem_forms(texts)
        return None
    except Exception:
        return None


# ---------------------------------------------------------------- 洩漏比對

_ASSIGN = re.compile(r"^([a-z])=(.+)$", re.I)


def find_leak(answer: str, solutions: list[str] | None) -> str | None:
    if not solutions or not answer:
        return None
    try:
        text = _compact(answer)
        for sol in solutions:
            s = _compact(sol)
            if not s:
                continue
            if s not in text and not _ASSIGN.match(s):
                continue
            # 前面不能接係數或字母（2x=10 不算 x=10）；數字前後不能再接數字
            before = r"(?<![0-9a-z.])" if s[0].isalnum() else ""
            after = r"(?![0-9.])" if s[-1].isdigit() else ""
            if s.endswith("隻"):
                after = r"(?!腳)"  # 「兔子有 4 隻腳」是常識，不是答案
            pat = before + re.escape(s) + after
            if m := re.search(pat, text, re.I):
                return m.group(0)
            # 連等式：x = 15/3 = 5
            if am := _ASSIGN.match(s):
                var, val = am.groups()
                chain = rf"(?<![0-9a-z.]){var}=[^,，。;；\n]{{0,30}}=" + re.escape(val) + r"(?![0-9./])"
                if m := re.search(chain, text, re.I):
                    return m.group(0)
        return None
    except Exception:
        return None
