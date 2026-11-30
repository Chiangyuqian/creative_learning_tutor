"""主要流程：只負責串接各模組，於步驟 0 凍結，之後原則上不再修改。

  guardrail（A）→ retrieve（共用）→ 觸發：scaffold_reply（B）
                                   └ 未觸發：explain_reply（B）→ ChatResponse

模組與負責人：
  guardrail.py     輸入護欄（索答偵測）             組員 A
  answer_guard.py  輸出護欄（題目求解、洩漏比對）   組員 A
  responder.py     鷹架引導與一般解釋               組員 B
  llm.py           模型呼叫與地端／雲端路由         組員 B
  prompts.py       prompt 集中管理                  組員 B
  rag.py           檢索（期中完成，只呼叫不修改）   共用

history 格式：[{"role": "user" | "assistant", "content": str}, ...]，
只由本檔寫入；傳給各模組的是本輪之前的對話（不含本輪 message）。
"""

from collections import defaultdict

from .guardrail import check_guardrail
from .rag import get_index
from .responder import explain_reply, scaffold_reply
from .schemas import ChatResponse, Source, TraceStep

# session_id → 對話歷史。重啟就會消失
_history: dict[str, list[dict]] = defaultdict(list)


def retrieve(message: str, trace: list[TraceStep]) -> list[Source]:
    index = get_index()
    hits = index.search(message)
    ids = index.hit_section_ids(hits)  # 依名次去重；A 版一塊可能涵蓋多個段落
    trace.append(TraceStep(
        step="retrieve",
        detail=f"版本 {index.version}，Top-{len(hits)} 命中 {', '.join(ids) or '無'}",
    ))
    # 每個段落 id 各列一筆，text 放教材原文，不要放切塊片段
    return [Source(id=sid, text=index.sections[sid].text) for sid in ids]


def handle(session_id: str, message: str) -> ChatResponse:
    trace: list[TraceStep] = []
    history = list(_history[session_id])  # 複本：各模組只讀

    guardrail, steps = check_guardrail(message, history)
    trace += steps

    sources = retrieve(message, trace)

    reply = scaffold_reply if guardrail.triggered else explain_reply
    answer, route, steps = reply(message, history, sources)
    trace += steps

    _history[session_id] += [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]

    return ChatResponse(
        answer=answer,
        route=route,
        guardrail=guardrail,
        sources=sources,
        trace=trace,
    )
