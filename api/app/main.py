import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import llm
from .pipeline import handle
from .rag import get_index
from .schemas import ChatRequest, ChatResponse

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 啟動時先暖機：載入地端模型、建好檢索索引，第一題才不會特別慢。
    # 失敗只記錄不中斷，否則 Ollama 沒開時服務起不來，/health 永遠不會回 200。
    for name, fn in (("地端模型", llm.warm_up), ("檢索索引", get_index)):
        try:
            fn()
        except Exception as e:
            log.warning("暖機失敗（%s）：%s: %s", name, type(e).__name__, e)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return handle(req.session_id, req.message)
