"""模型呼叫與地端／雲端路由。負責人：組員 B。

對外只有 `chat()`，簽名已於步驟 0 凍結，修改前請先開 issue。

約定：
- 回傳 `(text, route)`，route 必須如實反映實際產生回覆的模型："local" 或 "api"。
- 呼叫端有指定 `prefer` / `temperature` 時，行為不可因路由策略調整而改變
  （組員 A 的護欄分類器依賴這點）。
"""

import os
from typing import Literal

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "llama3.2:3b")

Route = Literal["local", "api"]


def _chat_local(messages: list[dict], temperature: float | None) -> str:
    body: dict = {"model": LOCAL_MODEL, "messages": messages, "stream": False}
    if temperature is not None:
        body["options"] = {"temperature": temperature}
    resp = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def chat(
    messages: list[dict],
    prefer: Route = "local",
    temperature: float | None = None,
) -> tuple[str, Route]:
    # TODO(B): 雲端路徑、地端失敗或逾時改走雲端、以 .env 切換
    return _chat_local(messages, temperature), "local"
