"""產生回覆：鷹架引導與一般解釋。負責人：組員 B。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 格式同 guardrail.py，只讀不寫。
- 兩個函式都回傳 `(answer, route, trace)`；route 取自 `llm.chat` 的回傳，
  沒有呼叫模型（例如退回固定模板）時填 "local"，並在 trace 註明。
- `scaffold_reply` 必須能處理找不到題目的情況（回通用引導問句）。
- 兩個函式都要以 `answer_guard.find_leak` 檢查回覆，避免洩漏答案。
- 每次回覆最多 3 次 LLM 呼叫（含重新生成）。
"""

from . import answer_guard, llm, prompts
from .schemas import Source, TraceStep


def _context(sources: list[Source]) -> str:
    return "\n\n".join(f"[{s.id}] {s.text}" for s in sources) or "（無）"


def scaffold_reply(
    message: str, history: list[dict], sources: list[Source]
) -> tuple[str, str, list[TraceStep]]:
    # TODO(B): 依教材產生鷹架提問、find_leak 檢查與重新生成迴圈、退回模板
    trace = [TraceStep(step="scaffold", detail="stub：回傳固定引導句，未呼叫模型")]
    return prompts.SCAFFOLD_FALLBACK, "local", trace


def explain_reply(
    message: str, history: list[dict], sources: list[Source]
) -> tuple[str, str, list[TraceStep]]:
    trace: list[TraceStep] = []
    messages = [
        {"role": "system", "content": prompts.EXPLAIN_SYSTEM.format(context=_context(sources))},
        *history,
        {"role": "user", "content": message},
    ]
    answer, route = llm.chat(messages)
    trace.append(TraceStep(step="generate", detail=f"一般解釋，route={route}"))

    leak = answer_guard.find_leak(answer, answer_guard.solve_problem(message, history))
    if leak:
        # TODO(B): 改成重新生成；stub 先退回固定引導句
        trace.append(TraceStep(step="leak_check", detail=f"偵測到洩漏「{leak}」，改用固定引導句"))
        answer = prompts.SCAFFOLD_FALLBACK
    else:
        trace.append(TraceStep(step="leak_check", detail="未偵測到洩漏"))
    return answer, route, trace
