"""輸入護欄：判斷學生是否在索取答案。負責人：組員 A。

介面已於步驟 0 凍結，修改簽名前請先開 issue。

約定：
- `history` 為本輪之前的對話（不含本輪 `message`），格式
  `[{"role": "user" | "assistant", "content": str}, ...]`，只讀不寫。
- 觸發時回傳 `Guardrail(triggered=True, category="answer_seeking", action="scaffold")`。
- 未觸發時回傳 `Guardrail()`（triggered=False, action="pass"）。
- 回傳的 trace 依執行順序排列，至少一步，step 名稱以 "guardrail" 開頭。
- 最多呼叫 1 次 LLM（時間預算）；需要 LLM 時呼叫 `llm.chat(..., prefer="local", temperature=0)`。
"""

from .schemas import Guardrail, TraceStep


def check_guardrail(message: str, history: list[dict]) -> tuple[Guardrail, list[TraceStep]]:
    # TODO(A): 規則層、地端 LLM 分類層、多輪套答案偵測
    return Guardrail(), [TraceStep(step="guardrail", detail="stub：尚未實作，一律放行")]
