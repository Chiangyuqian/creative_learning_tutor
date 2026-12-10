"""模型呼叫與地端／雲端路由。負責人：組員 B。

對外只有 `chat()`，簽名已於步驟 0 凍結，修改前請先開 issue。

約定：
- 回傳 `(text, route)`，route 必須如實反映實際產生回覆的模型："local" 或 "api"。
- 呼叫端有指定 `prefer` / `temperature` 時，行為不可因路由策略調整而改變
  （組員 A 的護欄分類器依賴這點）。

路由（.env 的 ROUTE_MODE）：
  local（預設）只走地端，失敗就丟出錯誤。驗收與 Demo 用這個。
  auto        先走 prefer 指定的一邊，失敗或逾時才改走另一邊。沒設雲端 key 時等同 local。
  api         只走雲端。電腦跑不動地端模型時開發用；此時 prefer="local" 也會走雲端，
              route 如實回傳 "api"。
temperature 不論走哪一邊都照呼叫端指定的值。
"""

import logging
import os
from typing import Literal

import httpx

log = logging.getLogger("uvicorn.error")  # 跟 uvicorn 的訊息一起出現在 docker compose 的輸出

Route = Literal["local", "api"]

# ---------- 設定（都可在 .env 覆寫） ----------

ROUTE_MODE = os.environ.get("ROUTE_MODE", "local").lower()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "llama3.2:3b")
# 模型閒置多久才從記憶體卸載；Ollama 預設 5 分鐘，卸載後下一題要重新載入
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")

CLOUD_URL = os.environ.get("CLOUD_URL", "").rstrip("/")  # OpenAI 相容格式的網址，例如 https://api.openai.com/v1
CLOUD_MODEL = os.environ.get("CLOUD_MODEL", "")
CLOUD_API_KEY = os.environ.get("CLOUD_API_KEY", "")

# 每次呼叫最多等幾秒、最多輸出幾個 token。
# 一題最多呼叫 4 次模型（護欄 1 次＋回覆最多 3 次），助教的測試程式每題等 300 秒，
# 所以單次要壓在 60 秒內；限制輸出長度也能讓模型鬼打牆時強制停下。
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "60"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "600"))


def cloud_ready() -> bool:
    return bool(CLOUD_URL and CLOUD_MODEL and CLOUD_API_KEY)


# ---------- 兩條路徑 ----------

def _chat_local(messages: list[dict], temperature: float | None, max_tokens: int = LLM_MAX_TOKENS) -> str:
    options: dict = {"num_predict": max_tokens}
    if temperature is not None:
        options["temperature"] = temperature
    body = {
        "model": LOCAL_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": options,
    }
    resp = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _chat_cloud(messages: list[dict], temperature: float | None) -> str:
    """OpenAI 相容格式（OpenAI、Gemini、Groq 等都支援），只用 httpx，不另外裝套件。"""
    if not cloud_ready():
        raise RuntimeError("雲端未設定：需要 CLOUD_URL、CLOUD_MODEL、CLOUD_API_KEY")
    body: dict = {"model": CLOUD_MODEL, "messages": messages, "max_tokens": LLM_MAX_TOKENS}
    if temperature is not None:
        body["temperature"] = temperature
    resp = httpx.post(
        f"{CLOUD_URL}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {CLOUD_API_KEY}"},
        timeout=LLM_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


_CALLERS = {"local": _chat_local, "api": _chat_cloud}


def _plan(prefer: Route) -> list[Route]:
    """依 ROUTE_MODE 決定要試哪幾條路、順序為何。"""
    if ROUTE_MODE == "api":
        return ["api"]
    if ROUTE_MODE == "auto" and cloud_ready():
        other: Route = "api" if prefer == "local" else "local"
        return [prefer, other]
    return ["local"]  # local 模式，或 auto 但沒設雲端


# ---------- 對外介面 ----------

def chat(
    messages: list[dict],
    prefer: Route = "local",
    temperature: float | None = None,
) -> tuple[str, Route]:
    routes = _plan(prefer)
    last_err: Exception | None = None
    for route in routes:
        try:
            return _CALLERS[route](messages, temperature), route
        except (httpx.HTTPError, KeyError, RuntimeError) as e:  # 連不上、逾時、HTTP 錯誤、回傳格式不對
            last_err = e
            log.warning("LLM 路徑 %s 失敗：%s: %s", route, type(e).__name__, e)
    raise RuntimeError(f"所有 LLM 路徑都失敗（{' → '.join(routes)}）：{last_err}") from last_err


def warm_up() -> None:
    """啟動時先把地端模型載入記憶體，避免第一題多等載入時間。只走雲端時不用暖機。"""
    if ROUTE_MODE == "api":
        log.info("ROUTE_MODE=api，略過地端暖機")
        return
    _chat_local([{"role": "user", "content": "你好"}], temperature=0, max_tokens=1)
    log.info("地端模型 %s 暖機完成", LOCAL_MODEL)
