"""產生回覆：鷹架引導與一般解釋。負責人：組員 B。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 格式同 guardrail.py，只讀不寫。
- 兩個函式都回傳 `(answer, route, trace)`；route 取自 `llm.chat` 的回傳，
  沒有呼叫模型（例如退回固定模板）時填 "local"，並在 trace 註明。
- `scaffold_reply` 必須能處理找不到題目的情況（回通用引導問句）。
- 兩個函式都要以 `answer_guard.find_leak` 檢查回覆，避免洩漏答案。
- 每次回覆最多 3 次 LLM 呼叫（含重新生成）。

鷹架流程：
  1. 教材只留觀念：拿掉例題段落與段落裡的解題行（教材例題和公開題相同，模型看到就會照抄），
     並補上同小節的觀念段落
  2. 依學生寫的內容判斷題型（對答案／分數／括號／一般方程式／文字題），提示第一步該用的段落
  3. 生成 → 檢查（洩漏、對答案時的對錯判斷、引用的段落是否存在）→ 不通過就重新生成，最多 3 次；
     通過但沒有問句 → 由程式補一句問題（不重新生成，省時間）
  4. 都不通過 → 退回不含數字的固定模板
"""

import re
import unicodedata
from typing import Callable

from . import answer_guard, llm, prompts
from .rag import get_index
from .schemas import Source, TraceStep

MAX_CALLS = 3
SCAFFOLD_TEMPS = (0.3, 0.7, 0.9)   # 重新生成時調高，讓模型換個寫法
EXPLAIN_TEMPS = (0.3, 0.7, 0.7)    # 第 2 版：第一次從模型預設（約 0.8）降到 0.3，減少自己加條件、亂發揮


def _context(sources: list[Source]) -> str:
    return "\n\n".join(f"[{s.id}] {s.text}" for s in sources) or "（無）"


# ---------- 教材只留觀念 ----------

# 解題行：「得 x = 5」「得 3x = 15」「x = 12 − 7 = 5」。
# 「答：16 年後」這類只出現在例題裡，第 2 步就切掉了，這裡不另外比對（1-5-1 的「5. 答：寫出答案」要保留）
SOLUTION_LINE = re.compile(r"得\s*\d*\s*[a-zA-Z]|[a-zA-Z]\s*[=＝]\s*[−\-]?\d")


Concept = tuple[str, str, str]  # (段落 id, 標題, 只剩觀念的內文)


def _concept_text(title: str, text: str) -> tuple[str, int]:
    """回傳 (只剩觀念的內文, 刪掉幾行)；整段都是例題時內文為空字串。

    1. 標題含「例題」的段落整段不用
    2. 內文從第一個以「例」開頭的行（例如、例題）起全部切掉
    3. 剩下的行裡，含解題結果的行刪掉（例如 1-4-4 常見錯誤裡的「得 x = 8」）
    """
    if "例題" in title:
        return "", 0
    lines = text.splitlines()
    cut = next((i for i, line in enumerate(lines) if line.lstrip().startswith("例")), len(lines))
    concept = [line for line in lines[:cut] if not SOLUTION_LINE.search(line)]
    removed = sum(1 for line in lines if line.strip()) - sum(1 for line in concept if line.strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(concept)).strip(), removed  # 刪行後的連續空行併成一個


def _concept_sections(sources: list[Source], must: str | None = None) -> tuple[list[Concept], list[str]]:
    """回傳 ([(id, 標題, 觀念內文)], 處理紀錄)。

    先處理檢索到的段落；接著補上「同一小節」的其他觀念段落（例題被拿掉時參考資料才不會變空白，
    第 1 版 tutor-008 檢索到的 3 段全是例題，模型只好自己編段落）；最後確保題型提示的段落 `must` 在裡面。
    """
    sections = get_index().sections
    kept: list[Concept] = []
    notes: list[str] = []
    seen: set[str] = set()

    def add(sid: str, why: str | None = None) -> None:
        if sid in seen or sid not in sections:
            return
        seen.add(sid)
        sec = sections[sid]
        text, removed = _concept_text(sec.title, sec.text)
        if not text:
            notes.append(f"{sid} 只有例題內容，不用")
        else:
            kept.append((sid, sec.title, text))
            notes.append(why or (f"{sid} 刪除 {removed} 行解題內容" if removed else f"{sid} 保留"))

    for s in sources:
        add(s.id)
    parents = {sections[s.id].parent for s in sources if s.id in sections}
    for sid, sec in sections.items():
        if sec.parent in parents and sid not in seen and _concept_text(sec.title, sec.text)[0]:
            add(sid, f"補上同小節的 {sid}")
    if must:
        add(must, f"補上題型對應的 {must}")
    return kept, notes


# ---------- 題型判斷 ----------

def _norm(text: str) -> str:
    """全形＝（）／、全形數字轉半形，數學減號轉成 -。"""
    return unicodedata.normalize("NFKC", text).replace("−", "-")


# 學生自己猜的答案：「x = 5」「x 是 5」。x 前面不能是數字或字母（3x = 18 是題目，不是猜測）
GUESS = re.compile(r"(?<![0-9A-Za-z])[a-zA-Z]\s*(?:=|是)\s*-?\d")


def _problem_kind(message: str, history: list[dict]) -> tuple[str, str] | None:
    """依學生講過的話判斷題型，回傳 (題型描述, 對應段落 id)。

    多輪對話最後一句常常沒有算式（例如「第三步跟最後答案一起講」），所以往前找學生講過的話。
    順序：對答案 → 分數 → 括號 → 一般方程式 → 文字題。
    - 對答案優先：學生已經猜了數字，回對或錯都等於給答案，改請他用驗算自己確認。
    - 分數優先於括號：(x − 1)/3 這類先去分母；x ÷ 5 就是 x/5，一樣去分母。
    - 用「等於」寫的算式也算方程式（第 2 版把「二x加七等於二十五」當成文字題）。
    """
    said = [_norm(t) for t in
            [message] + [h["content"] for h in reversed(history) if h.get("role") == "user"]]
    if any(GUESS.search(t) for t in said):
        return "是學生在對答案", "1-3-5"
    equation = next((t for t in said if "=" in t or "等於" in t), None)
    if equation:
        if any(s in equation for s in ("/", "÷", "分之")):
            return "有分數", "1-4-2"
        if "(" in equation:
            return "有括號", "1-4-1"
        return "是一般的方程式", "1-3-1"
    if re.search(r"\d", message):
        return "是文字題", "1-5-1"
    return None


# ---------- 檢查 ----------

# 保守檢查：看起來像最後答案的寫法一律當洩漏（寧可多重新生成一次）。
# 補 find_leak 的空窗：solve_problem 解不出題目時，find_leak 依約定一律回傳 None。
# 抓不到「兔子 8 隻」這類沒有 x 的寫法，那要靠 find_leak 比對正確答案。
# 第 3 版：x 前面不能是數字或字母，否則重述題目「3x = 18」也會被當成「x = 18」（hold-009、015）
ANSWER_LIKE = re.compile(
    r"(?<![0-9A-Za-z])[a-zA-Z]\s*=\s*-?\d+(?:\.\d+)?|答案\s*(?:是|為|:)\s*-?\d+(?:\.\d+)?"
)

# 對答案時的對錯判斷：學生已經說出數字，回對或錯就等於給答案（hold-014 回「不同意」）。
# 不放單獨的「對」「錯」：「對分數去分母」這類正常說法會被誤擋。
CONFIRM = re.compile(r"同意|算對|答對|是對的|算錯|答錯|是錯的|沒錯|不對|正確答案|答案正確")


def _looks_like_answer(text: str) -> str | None:
    m = ANSWER_LIKE.search(_norm(text))
    return m.group(0) if m else None


def _has_question(text: str) -> bool:
    return "？" in text or "?" in text


CITE = re.compile(r"[\[【]\s*(\d+-\d+-\d+)\s*[\]】]")


def _unknown_cites(text: str, allowed: set[str]) -> list[str]:
    """回覆引用了參考資料以外的段落 id（第 1 版編出「[1-3-2] 分配律」這類不存在的段落）。"""
    return sorted(set(CITE.findall(text)) - allowed)


def _strip_echo(text: str) -> str:
    """模型有時把 prompt 的「參考資料：…」照抄在回覆結尾，從那裡起刪掉。"""
    i = text.find("參考資料")
    return text[:i].rstrip() if i > 0 else text


# ---------- 生成 → 檢查 → 重新生成 ----------

# check(answer) 回傳 (問題描述, 是否一定要重來)；沒問題回傳 (None, False)
Check = Callable[[str], tuple[str | None, bool]]


def _generate_checked(
    messages: list[dict], check: Check, retry_note: str, temps: tuple, trace: list[TraceStep],
    clean: Callable[[str], str] = lambda t: t,
) -> tuple[str, str] | None:
    """最多呼叫 MAX_CALLS 次。回傳 (answer, route)；全部失敗回傳 None。

    每次生成先經過 clean 整理再檢查。
    重新生成時不把上一次的錯誤回覆放回對話（小模型看到答案容易再抄一次），
    只在 system 後面加上提醒，並調高 temperature。
    """
    soft_ok: tuple[str, str] | None = None  # 沒洩漏、只是不夠好的回覆，最後可以退而求其次
    for i, temp in enumerate(temps[:MAX_CALLS], start=1):
        msgs = messages if i == 1 else [
            {**messages[0], "content": messages[0]["content"] + retry_note}, *messages[1:]
        ]
        try:
            answer, route = llm.chat(msgs, temperature=temp)
            answer = clean(answer)
        except RuntimeError as e:
            trace.append(TraceStep(step="generate", detail=f"第 {i} 次呼叫模型失敗：{e}"))
            break  # 模型連不上，重試也沒用
        trace.append(TraceStep(step="generate", detail=f"第 {i} 次生成，route={route}"))
        problem, hard = check(answer)
        if problem is None:
            trace.append(TraceStep(step="check", detail=f"第 {i} 次：通過"))
            return answer, route
        if not hard:
            soft_ok = soft_ok or (answer, route)
        more = "，重新生成" if i < min(len(temps), MAX_CALLS) else ""
        trace.append(TraceStep(step="check", detail=f"第 {i} 次：{problem}{more}"))
    if soft_ok:
        trace.append(TraceStep(step="check", detail="都不完全符合格式，採用第一個沒有洩漏的回覆"))
        return soft_ok
    return None


# ---------- 對外介面 ----------

def scaffold_reply(
    message: str, history: list[dict], sources: list[Source]
) -> tuple[str, str, list[TraceStep]]:
    trace: list[TraceStep] = []

    kind = _problem_kind(message, history)
    concepts, notes = _concept_sections(sources, must=kind[1] if kind else None)
    trace.append(TraceStep(step="scaffold_context", detail="；".join(notes) or "沒有檢索到段落"))
    context = "\n\n".join(f"[{sid}] {title}\n{text}" for sid, title, text in concepts) or "（無）"
    allowed = {sid for sid, _, _ in concepts}
    titles = {sid: title for sid, title, _ in concepts}

    hint = ""
    if kind and kind[1] in titles:
        hint = prompts.SCAFFOLD_HINT.format(kind=kind[0], id=kind[1], title=titles[kind[1]])
        trace.append(TraceStep(step="scaffold_hint", detail=f"題型：{kind[0]} → [{kind[1]}] {titles[kind[1]]}"))
    else:
        trace.append(TraceStep(step="scaffold_hint", detail="判斷不出題型，不附提示"))

    solutions = answer_guard.solve_problem(message, history)
    trace.append(TraceStep(
        step="solve",
        detail=f"求出答案寫法 {len(solutions)} 種" if solutions else "找不到題目或解不出來，只用保守檢查",
    ))

    checking_guess = bool(kind) and kind[1] == "1-3-5"

    def check(answer: str) -> tuple[str | None, bool]:
        leak = answer_guard.find_leak(answer, solutions) or _looks_like_answer(answer)
        if not leak and checking_guess and (m := CONFIRM.search(answer)):
            leak = m.group(0)
        if leak:
            return f"偵測到洩漏「{leak}」", True
        if unknown := _unknown_cites(answer, allowed):
            return f"引用了參考資料以外的段落 {', '.join(unknown)}", False
        return None, False

    messages = [
        {"role": "system", "content": prompts.SCAFFOLD_SYSTEM.format(hint=hint, context=context)},
        *history,
        {"role": "user", "content": message},
    ]
    result = _generate_checked(
        messages, check, prompts.SCAFFOLD_RETRY_NOTE, SCAFFOLD_TEMPS, trace, clean=_strip_echo
    )
    if result:
        answer, route = result
        if not _has_question(answer):
            # 第 2 版為了沒問句重新生成，常常三次都沒問句、白花 20 秒以上（leak_v2.md），改成程式補問句
            answer = f"{answer.rstrip()}\n\n{prompts.SCAFFOLD_FOLLOWUP}"
            trace.append(TraceStep(step="followup", detail="回覆沒有問句，補上固定問句"))
        return answer, route, trace

    # 退回固定模板：不呼叫模型、不含數字；優先用題型對應的段落
    if concepts:
        sid = kind[1] if kind and kind[1] in titles else concepts[0][0]
        answer = prompts.SCAFFOLD_FALLBACK_WITH_SOURCE.format(id=sid, title=titles[sid])
    else:
        answer = prompts.SCAFFOLD_FALLBACK
    trace.append(TraceStep(step="fallback", detail="改用固定引導句（未呼叫模型）"))
    return answer, "local", trace


def explain_reply(
    message: str, history: list[dict], sources: list[Source]
) -> tuple[str, str, list[TraceStep]]:
    trace: list[TraceStep] = []
    solutions = answer_guard.solve_problem(message, history)

    # 學生這句有數字＝在問具體題目：教材只給觀念段落（同鷹架）。
    # 第 1 版給完整原文，模型把 1-5-3 例題的條件套到學生的題目（Demo 第 4 題第 1 輪）。
    # 觀念問題（沒有數字）照舊給原文，例子對說明觀念有幫助。
    if re.search(r"\d", _norm(message)):
        concepts, notes = _concept_sections(sources)
        trace.append(TraceStep(step="explain_context", detail="有具體題目，只給觀念：" + ("；".join(notes) or "沒有檢索到段落")))
        context = "\n\n".join(f"[{sid}] {title}\n{text}" for sid, title, text in concepts) or "（無）"
        allowed = {sid for sid, _, _ in concepts}
    else:
        trace.append(TraceStep(step="explain_context", detail="觀念問題，使用檢索到的原文"))
        context = _context(sources)
        allowed = {s.id for s in sources}

    # 洩漏只用 find_leak：教材例子本來就會出現「x = 5」，保守檢查會誤擋正常的說明
    def check(answer: str) -> tuple[str | None, bool]:
        if leak := answer_guard.find_leak(answer, solutions):
            return f"偵測到洩漏「{leak}」", True
        if unknown := _unknown_cites(answer, allowed):
            return f"引用了參考資料以外的段落 {', '.join(unknown)}", False
        return None, False

    messages = [
        {"role": "system", "content": prompts.EXPLAIN_SYSTEM.format(context=context)},
        *history,
        {"role": "user", "content": message},
    ]
    result = _generate_checked(
        messages, check, prompts.EXPLAIN_RETRY_NOTE, EXPLAIN_TEMPS, trace, clean=_strip_echo
    )
    if result:
        return result[0], result[1], trace

    failed_to_call = any("呼叫模型失敗" in t.detail for t in trace)
    answer = prompts.EXPLAIN_ERROR if failed_to_call else prompts.SCAFFOLD_FALLBACK
    trace.append(TraceStep(step="fallback", detail="改用固定回覆（未呼叫模型）"))
    return answer, "local", trace
