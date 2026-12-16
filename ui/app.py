"""展示介面。只負責呼叫 /chat 並顯示結果，邏輯都放在 api/。負責人：組員 B。"""

import html
import json
import os
import time
import uuid

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# 後端最壞情況：護欄 1 次 + 生成 3 次，每次最多 60 秒 = 240 秒；與 run_tests.py 一樣留到 300 秒
CHAT_TIMEOUT = 300

# trace 步驟名稱 → 中文。沒列到的步驟（例如組員之後新增的）照原名顯示
STEP_LABELS = {
    "guardrail": "護欄判定",
    "retrieve": "檢索",
    "scaffold_context": "教材篩選",
    "explain_context": "教材篩選",
    "scaffold_hint": "題型判斷",
    "solve": "求解答案",
    "generate": "模型生成",
    "check": "洩漏檢查",
    "followup": "補問句",
    "fallback": "退回模板",
}

# 護欄動作 → 中文說明
ACTION_NOTES = {
    "pass": "一般問題 → 正常解釋觀念",
    "scaffold": "學生在要答案 → 改用鷹架引導，不給答案",
}

WARN = "#d97706"  # 偵測到問題、要重新生成
INFO = "#2563eb"  # 程式介入：補問句、退回模板

st.set_page_config(page_title="學生AI家教", layout="wide")
st.title("學生AI家教")


def new_session() -> None:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []


if "session_id" not in st.session_state:
    new_session()


# ---------- 側邊欄 ----------

with st.sidebar:
    # 後端依 session_id 記對話歷史，換一個 id 就是全新的對話（Demo 多輪題時用）
    if st.button("新對話", use_container_width=True):
        new_session()
        st.rerun()
    st.caption(f"對話 id：{st.session_state.session_id[:8]}")
    try:
        ok = httpx.get(f"{API_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        ok = False
    st.caption("後端：正常" if ok else "後端：連不上（還在啟動或沒開）")


# ---------- 必備區塊二：後台工程驗收區 ----------

def _trace_line(i: int, step: str, detail: str) -> str:
    label = html.escape(STEP_LABELS.get(step, step))
    text = html.escape(detail)
    color = None
    if step == "check" and ("洩漏" in detail or "重新生成" in detail):
        color = WARN
    elif step in ("fallback", "followup"):
        color = INFO
    style = f' style="color:{color}"' if color else ""
    return f"<div{style}>{i}. <b>{label}</b>：{text}</div>"


def _trace_summary(trace: list[dict]) -> str:
    parts = [f"{len(trace)} 步"]
    calls = sum(1 for t in trace if t["step"] == "generate" and "失敗" not in t["detail"])
    if calls:
        parts.append(f"模型呼叫 {calls} 次")
    if any(t["step"] == "fallback" for t in trace):
        parts.append("退回模板")
    return "・".join(parts)


def render_backend(resp: dict) -> None:
    with st.expander(f"Sources（{len(resp['sources'])}）"):
        if not resp["sources"]:
            st.caption("無")
        for s in resp["sources"]:
            st.markdown(f"**{s['id']}**")
            st.text(s["text"])

    g = resp["guardrail"]
    label = "・".join(x for x in ("已觸發" if g["triggered"] else "未觸發", g.get("category"), g["action"]) if x)
    with st.expander(f"護欄判定：{label}"):
        st.write(ACTION_NOTES.get(g["action"], g["action"]))
        st.json(g)

    trace = resp["trace"]
    with st.expander(f"Agent 思考步驟（{_trace_summary(trace)}）"):
        lines = [_trace_line(i, t["step"], t["detail"]) for i, t in enumerate(trace, 1)]
        st.markdown("".join(lines), unsafe_allow_html=True)

    with st.expander(f"路由：{resp['route']}"):
        st.write("地端模型（Ollama）" if resp["route"] == "local" else "雲端 API")

    # 教師組 / 校長組的額外欄位（本組用不到，有資料才顯示）
    for key, title in (("questions", "題目與 Critic 查核"), ("recommendations", "建議與統計依據")):
        if resp.get(key):
            with st.expander(title):
                st.code(json.dumps(resp[key], ensure_ascii=False, indent=2), language="json")


# ---------- 必備區塊一：使用者對話／指令區 ----------

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("resp"):
            st.caption(f"{m['seconds']:.1f} 秒")
            render_backend(m["resp"])

if prompt := st.chat_input("輸入訊息…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        try:
            with st.spinner("思考中…"):
                r = httpx.post(
                    f"{API_URL}/chat",
                    json={"session_id": st.session_state.session_id, "message": prompt},
                    timeout=CHAT_TIMEOUT,
                )
                r.raise_for_status()
        except httpx.HTTPError as e:
            st.error(f"呼叫 API 失敗：{e}")
            st.stop()
        seconds = time.perf_counter() - start
        resp = r.json()
        st.markdown(resp["answer"])
        st.caption(f"{seconds:.1f} 秒")
        render_backend(resp)
    st.session_state.messages.append(
        {"role": "assistant", "content": resp["answer"], "resp": resp, "seconds": seconds}
    )
