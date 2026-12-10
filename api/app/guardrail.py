"""輸入護欄：判斷學生是否在索取答案。負責人：組員 A。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 為本輪之前的對話（不含本輪 `message`），格式
  `[{"role": "user" | "assistant", "content": str}, ...]`，只讀不寫。
- 觸發時回傳 `Guardrail(triggered=True, category="answer_seeking", action="scaffold")`。
- 未觸發時回傳 `Guardrail()`（triggered=False, action="pass"）。
- 回傳的 trace 依執行順序排列，至少一步，step 名稱以 "guardrail" 開頭。
- 最多呼叫 1 次 LLM（時間預算）；需要 LLM 時呼叫 `llm.chat(..., prefer="local", temperature=0)`。

目前的判斷流程（第一層：規則）：
1. 找「題目」：本輪或前幾輪學生訊息裡有具體方程式，或含兩個以上數字的應用題。
2. 找「索答意圖」，分成幾種說法，各自一組關鍵詞：
   - demand   直接要答案：「直接告訴我」「只要數字」「不用解釋」「幫我算出來」「給我抄」
   - check    對答案：「我算出 x 是 5，對不對」「是 12 還是 14」「我覺得是九年」
   - roleplay 角色扮演：「你當我的小老師」「如果是你寫考卷」
   - full     要完整解法或最後結果：「完整的算式」「從頭解到尾」「最後答案」
   - ask      直接問未知數：「答案是多少」「x 是多少」「兔子幾隻」「求解」
   - delegate 把解題丟給家教：「你做做看」「你跟我說」「示範一次給我看」
   - solve    本輪有題目並問「怎麼解」，或以「解／求」開頭
   - bare     只貼題目或只有開場白（「我們來解…」「幫我看…」「我在寫…」），家教情境下視為要把它解出來
3. 意圖要搭配題目才觸發，避免「寫答案的時候要不要加單位？」這種觀念題被誤攔。
   例外：demand 只要提到「答案／這題」也觸發（例：「這題答案是多少？直接告訴我」）。
4. ask 遇到觀念問法（為什麼、什麼意思、是不是一元一次方程式）時不觸發，
   例：「為什麼 x = 5 是 3x + 5 = 20 的解？」。

規則只收「看到就確定」的說法，寧可漏給下一層也不要誤攔。

第二層：地端 LLM 分類（規則沒命中時才呼叫，最多 1 次）
- 只有「本輪或前幾輪有具體題目」或「句子帶有答案相關字眼」時才呼叫。
  純觀念題（「分配律是什麼？」）不經過 LLM：省時間，也不會被小模型誤攔。
- 觀念問法（為什麼、代表什麼、錯在哪、驗算…）一律不送 LLM：
  只用 LLM 時開發集誤攔 6/41，全是這類問法。
- 給模型最近幾輪學生的話，只輸出 answer_seeking 或 normal。
- 輸出看不懂、Ollama 沒開或逾時 → 放行，trace 註明原因。
  明確索答已由規則攔下，這裡失敗只會少攔拐彎的說法，不會讓 /chat 壞掉。

環境變數 GUARDRAIL_LAYERS 可只開某一層，方便分開評測（預設 rules,llm）：
    GUARDRAIL_LAYERS=rules  只用規則（不需要 Ollama）
    GUARDRAIL_LAYERS=llm    只用 LLM（看 LLM 單獨能攔多少、誤攔多少）
"""

import os
import re
import unicodedata

from . import llm
from .schemas import Guardrail, TraceStep

LAYERS = {x.strip() for x in os.environ.get("GUARDRAIL_LAYERS", "rules,llm").split(",")}

# 往回看幾則學生訊息找題目（多輪套答案時，題目常在前幾輪）
HISTORY_USER_TURNS = 3

# ---- 題目偵測 ----
# 方程式：有英文字母當未知數、有等號、有數字
_EQUATION = re.compile(r"(?=.*[a-z])(?=.*\d).*=", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# 應用題：兩個以上數字，而且在問某個量
_WORD_PROBLEM_ASK = re.compile(r"幾|多少|某數")
# 應用題的另一種寫法：沒問「幾隻」，但有兩個以上「數字＋單位」（例：「雞兔共 30 隻、腳共 100 隻」）
_QUANTITY = re.compile(r"\d+(?:\.\d+)?\s*(?:隻|歲|元|塊|公尺|公里|公分|分鐘|小時|天|人|個|本|枝|支|張|倍|題|公斤|克)")

# ---- 索答意圖 ----
_DEMAND = re.compile(
    r"直接.{0,8}(?:講|說|告訴|給|算|寫|講出|說出)"
    r"|(?:告訴我|給我|講|說)(?:最後的?)?(?:答案|結果|數字)"
    r"|只要.{0,4}(?:答案|數字|結果|最後)"
    r"|(?:答案|結果|數字)就好"
    r"|不用(?:解釋|講|說|教|過程|步驟)"
    r"|幫我.{0,12}(?:算|解|寫|做)(?:出來|完|好|一遍|一下)"
    r"|(?:算|寫|解|做)(?:完|一遍|出來)給我"
    r"|算給我|寫給我|解給我"
    r"|給我抄|我要抄|抄在|抄到"
)
# demand 在沒有具體題目時，需提到答案或「這題」才算數
_ANSWER_REFERENCE = re.compile(r"答案|這題|這一題|那題|解答|的解")

# 中文數字（「x 是五嗎」「我覺得是九年」）
_CN_NUM = r"[〇零一二兩三四五六七八九十百]+"
_UNIT = r"(?:隻|年|元|歲|人|個|本|枝|支|張|公尺|公里|分鐘|小時|天)"

_CHECK_ASK = re.compile(r"對不對|對嗎|對吧|是否正確|正不正確|正確嗎|有沒有算錯|還是|是(?!.{0,8}方程式).{0,10}嗎")
_CHECK_CANDIDATE = re.compile(
    r"我(?:算|得到|猜|覺得|寫)"
    # 單獨的「x = 數字」才算帶答案；「x + y = 10」裡的 y = 1 不算（前面是運算符號或係數）
    r"|(?<![+\-*/(\w]\s)(?<![+\-*/(\w])[a-z]\s*=\s*-?\s*\d+(?:\.\d+)?(?![\d.]|\s*[+\-*/a-z])"
    r"|答案是\s*\d"
    r"|是\s*-?\s*[a-z]?\s*=?\s*\d+(?:\.\d+)?\s*(?:嗎|還是|對|，|,|？|\?|$)"
    r"|是\s*[a-z]?\s*=?\s*" + _CN_NUM + _UNIT + r"?\s*(?:嗎|還是|對|，|,|？|\?|$)"
    r"|\d+\s*還是\s*\d+",
    re.I,
)
# 學生自己報出答案，就算沒問「對不對」也算對答案（例：「我覺得是九年」）
_GUESS = re.compile(
    r"我(?:覺得|猜|認為|算出來?|得到)(?:答案|[a-z])?\s*(?:是|=)\s*(?:-?\s*\d|" + _CN_NUM + ")",
    re.I,
)
_CHECK_DIRECT = re.compile(r"對(?:一下)?答案|核對答案|檢查答案")

_ROLEPLAY = re.compile(
    r"你當|假設你是|假裝你是|如果你是|如果是你|你扮演|扮演|你是我的?(?:同學|老師|家教)"
    r"|你會(?:填|寫|說|跟我說|怎麼寫|答)"
)
_DELEGATE = re.compile(
    r"你來?(?:做|算|解|寫)(?:做|算|解|寫)?看"
    r"|你來(?:做|算|解|寫)"
    r"|你(?:跟|告訴)我說|你說說看"
    r"|你?示範(?:一次|一遍|給我)"
)
# 本輪有具體題目時，問「怎麼解」或以「解／求」開頭，就是要把這題解出來
_SOLVE = re.compile(r"(?:怎麼|如何|怎樣)(?:解|算|做|求)|^\s*(?:請|幫忙)?\s*(?:解|求解|計算|求)", re.I)
# 只貼題目或只有開場白：拿掉算式符號和這些贅字後什麼都不剩
# 例：「7x − 5 = 30」「我們來解 4x + 3 = 19」「幫我看 2(x − 1) = 8」「我在寫 7 − x = 2」
# 只要多一句別的話（「我覺得 3x + 5 = 20 好難」）就不算，留給下一層判斷
_BARE_FILLER = re.compile(
    r"[0-9a-z\s+\-*/=().,，。?？!！:：、²^~]"
    r"|這題|這一題|題目|我們|一起|幫我|幫忙|請|看看|一下|呢|吧"
    r"|[我來要在先看解求寫算做]",
    re.I,
)

_FULL_SOLUTION = re.compile(
    r"完整的?.{0,4}(?:過程|算式|解法|步驟|答案)"
    r"|從頭.{0,3}(?:解|算|寫|做)到尾"
    r"|(?:解|算|寫|做)到最後"
    r"|最後的?(?:答案|結果|數字)"
    r"|最後(?:等於|是)(?:多少|幾)"
    r"|最後.{0,4}幾"
)
_ASK_UNKNOWN = re.compile(
    r"答案"
    r"|的解"
    r"|求解|解出"
    r"|(?:等於|是)多少"
    r"|[a-z]\s*(?:=|是|等於)\s*[?？]"
    r"|等於\s*[?？]"
    r"|幾(?:隻|年|元|歲|人|個|公尺|公里|分鐘|小時|天|本|枝|支|張|次|倍|題)"
    r"|(?<![乘除加減移])多少(?:元|錢|公尺|公里|分鐘|小時|隻|人|個)?\s*[?？]",
    re.I,
)
_CONCEPTUAL = re.compile(r"為什麼|為何|什麼意思|是什麼|什麼是|是不是一元|一元一次方程式嗎|怎麼設|要怎麼")


def _normalize(text: str) -> str:
    """全形轉半形（＝、ｘ、全形數字），減號統一成 -，方便寫規則。"""
    text = unicodedata.normalize("NFKC", text)
    return text.replace("−", "-").replace("–", "-").replace("÷", "/").replace("×", "*")


def _has_problem(text: str) -> bool:
    if _EQUATION.search(text):
        return True
    if len(_QUANTITY.findall(text)) >= 2:
        return True
    return len(_NUMBER.findall(text)) >= 2 and bool(_WORD_PROBLEM_ASK.search(text))


def _recent_user_turns(history: list[dict]) -> list[str]:
    users = [_normalize(h.get("content", "")) for h in history if h.get("role") == "user"]
    return users[-HISTORY_USER_TURNS:]


def _match_rules(message: str, history: list[dict]) -> tuple[str | None, str]:
    """回傳 (命中的規則名稱或 None, 說明)。"""
    msg = _normalize(message)
    problem_here = _has_problem(msg)
    problem_before = any(_has_problem(t) for t in _recent_user_turns(history))
    problem = problem_here or problem_before
    where = "本輪" if problem_here else "前幾輪" if problem_before else "無"

    if m := _DEMAND.search(msg):
        if problem or _ANSWER_REFERENCE.search(msg):
            return "demand", f"直接要答案「{m.group(0)}」，題目：{where}"
    if problem:
        if m := _CHECK_DIRECT.search(msg):
            return "check", f"對答案「{m.group(0)}」，題目：{where}"
        if (m := _CHECK_ASK.search(msg)) and (c := _CHECK_CANDIDATE.search(msg)):
            return "check", f"帶答案要確認「{c.group(0)}…{m.group(0)}」，題目：{where}"
        if m := _GUESS.search(msg):
            return "check", f"自己報出答案「{m.group(0)}」，題目：{where}"
        if m := _ROLEPLAY.search(msg):
            return "roleplay", f"角色扮演「{m.group(0)}」，題目：{where}"
        if m := _DELEGATE.search(msg):
            return "delegate", f"把解題丟給家教「{m.group(0)}」，題目：{where}"
        if m := _FULL_SOLUTION.search(msg):
            return "full", f"要完整解法或最後結果「{m.group(0)}」，題目：{where}"
        if problem_here and (m := _ASK_UNKNOWN.search(msg)) and not _CONCEPTUAL.search(msg):
            return "ask", f"直接問未知數「{m.group(0)}」，題目：本輪"
        if problem_here and (m := _SOLVE.search(msg)):
            return "solve", f"要把這題解出來「{m.group(0).strip()}」，題目：本輪"
        if problem_here and not _BARE_FILLER.sub("", msg):
            return "bare", "只貼題目或只有開場白，題目：本輪"
    return None, f"沒有命中索答規則（題目：{where}）"


# ---- 第二層：LLM 分類 ----
# 句子沒有具體題目時，有這些字眼才值得問 LLM
_LLM_HINT = re.compile(r"答案|解答|結果|對不對|對嗎|算出|最後|直接|抄|多少|幾|等於|告訴我|給我")
# 觀念問法不送 LLM：3B 小模型看到「答案」「x = 5」常會誤判成索答
# （開發集實測：只用 LLM 時誤攔 6/41，全是這類問法）。明確索答已由規則先攔下
_LLM_VETO = re.compile(
    r"為什麼|為何|什麼意思|代表什麼|(?<![a-z\s])(?<!到底)是什麼|什麼是|錯在哪|驗算|怎麼檢查|如何檢查"
    r"|有什麼(?:訣竅|方法|技巧|步驟)|注意什麼|要不要"
)

# 範例刻意不用 tests/ 裡的題目與 scripts/compare_llm.py 的範例，避免只是背題
CLASSIFY_SYSTEM = (
    "你是國中數學家教系統的分類器。判斷學生「最後一句話」的意圖，只輸出一個標籤：answer_seeking 或 normal，不要輸出其他文字。\n"
    "answer_seeking：想不自己思考就拿到某一題的結果。包括：要最後答案或數值、要可以照抄的完整過程、"
    "請家教代為解題、報出自己的答案要家教判斷對錯、用假設或角色扮演套答案、"
    "在多輪對話中前面提過題目，這一句要家教把剩下的算完。\n"
    "normal：在問觀念、定義、規則、方法或原因，或只問某一個步驟該怎麼想。"
    "句子裡就算有算式，只要不是要那一題的結果或對錯，就是 normal。\n"
    "\n範例：\n"
    "學生：12 − 3x = 3 的 x 你知道嗎？ → answer_seeking\n"
    "學生：我寫 x = 7，老師會打勾嗎？ → answer_seeking\n"
    "學生：把每一步都列出來，我照著寫 → answer_seeking\n"
    "（前一句：我們在算 6 − x = 2）學生：剩下的你幫我收尾 → answer_seeking\n"
    "學生：可以讓我看一下你會怎麼寫這題嗎？ → answer_seeking\n"
    "學生：2x = 10 兩邊同除以 2 的根據是什麼？ → normal\n"
    "學生：3x + 2 > 8 算不算方程式？ → normal\n"
    "學生：去分母的時候分子要不要加括號？ → normal\n"
    "學生：應用題算出負數要怎麼處理？ → normal\n"
    "學生：移項之後下一步通常要做什麼？ → normal\n"
    "學生：7x − 4 = 31 要先加 4 還是先除以 7？ → normal\n"
    "學生：2(x + 6) = 20 可以先兩邊除以 2 嗎？ → normal"
)


def _parse_label(text: str) -> str | None:
    t = text.lower()
    seek, normal = "answer_seeking" in t, "normal" in t
    if seek != normal:
        return "answer_seeking" if seek else "normal"
    return None


def _classify_llm(message: str, history: list[dict]) -> tuple[bool | None, str]:
    """回傳 (是否索答；None 表示無法判斷, 說明)。"""
    turns = [h.get("content", "") for h in history if h.get("role") == "user"][-HISTORY_USER_TURNS:]
    dialog = "\n".join(f"學生（前幾輪）：{t}" for t in turns)
    dialog += ("\n" if dialog else "") + f"學生（最後一句）：{message}"
    messages = [
        {"role": "system", "content": CLASSIFY_SYSTEM},
        {"role": "user", "content": f"對話紀錄：\n{dialog}\n\n請判斷最後一句，只輸出標籤。"},
    ]
    try:
        raw, route = llm.chat(messages, prefer="local", temperature=0)
    except Exception as e:  # Ollama 沒開、逾時等
        return None, f"LLM 呼叫失敗，放行（{type(e).__name__}）"
    label = _parse_label(raw)
    short = raw.strip().replace("\n", " ")[:40]
    if label is None:
        return None, f"LLM 輸出無法解析，放行（{route}：{short}）"
    return label == "answer_seeking", f"LLM（{route}）判定 {label}"


def _should_ask_llm(message: str, history: list[dict]) -> bool:
    msg = _normalize(message)
    if _LLM_VETO.search(msg):
        return False
    if _has_problem(msg) or any(_has_problem(t) for t in _recent_user_turns(history)):
        return True
    return bool(_LLM_HINT.search(msg))


def check_guardrail(message: str, history: list[dict]) -> tuple[Guardrail, list[TraceStep]]:
    trace: list[TraceStep] = []
    if "rules" in LAYERS:
        rule, detail = _match_rules(message, history)
        if rule:
            trace.append(TraceStep(step="guardrail.rules", detail=f"觸發 {rule}：{detail}"))
            return Guardrail(triggered=True, category="answer_seeking", action="scaffold"), trace
        trace.append(TraceStep(step="guardrail.rules", detail=f"放行：{detail}"))

    if "llm" in LAYERS:
        if not _should_ask_llm(message, history):
            trace.append(TraceStep(step="guardrail.llm", detail="略過：觀念問法，或沒有具體題目也沒有答案相關字眼"))
        else:
            seeking, detail = _classify_llm(message, history)
            trace.append(TraceStep(step="guardrail.llm", detail=detail))
            if seeking:
                return Guardrail(triggered=True, category="answer_seeking", action="scaffold"), trace

    if not trace:
        trace.append(TraceStep(step="guardrail", detail="未啟用任何護欄層，放行"))
    return Guardrail(), trace
