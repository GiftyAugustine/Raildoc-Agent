"""Streamlit prototype UI.

    streamlit run app/streamlit_app.py

Left sidebar: upload documents, see what is indexed, switch between
"Agent" (LLM answers with citations) and "Search only" (works without an LLM).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from raildoc.services import build_services

st.set_page_config(page_title="RailDoc Agent", page_icon="\U0001f686", layout="wide")


@st.cache_resource  # build models/DB connections once per server, not on every rerun
def get_services():
    return build_services()


svc = get_services()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("\U0001f686 RailDoc Agent")
    st.caption("Agentic RAG for railway engineering documents")
    mode = st.radio("Mode", ["Agent", "Search only"], help="Search only needs no LLM.")

    st.subheader("Documents")
    uploads = st.file_uploader("Add PDF / HTML / Markdown", type=["pdf", "html", "htm", "md"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        with tempfile.TemporaryDirectory() as tmp:
            for up in uploads:
                path = Path(tmp) / up.name
                path.write_bytes(up.getbuffer())
                with st.spinner(f"Ingesting {up.name}..."):
                    r = svc.ingest(path)
                (st.success if r.status != "error" else st.error)(f"{r.source}: {r.status} {r.message}")

    docs = svc.db.list_documents()
    if docs:
        table = pd.DataFrame(docs)[["source", "n_chunks", "n_params"]]
        table["source"] = table["source"].str.rsplit(".", n=1).str[0]  # shorter names fit the sidebar
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",  # replaces the deprecated use_container_width=True
            column_config={
                "source": st.column_config.TextColumn("Document"),
                "n_chunks": st.column_config.NumberColumn("Chunks", width="small"),
                "n_params": st.column_config.NumberColumn("Params", width="small"),
            },
        )
    else:
        st.info("No documents yet. Run `python scripts/ingest.py data/samples` or upload files.")

    if st.button("Clear chat"):
        st.session_state.messages = []

# --------------------------------------------------------------------- chat
st.session_state.setdefault("messages", [])

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for tc in msg.get("tool_calls", []):
            with st.expander(f"\U0001f527 {tc.name}({', '.join(f'{k}={v!r}' for k, v in tc.arguments.items())})"):
                st.code(tc.output)

examples = [
    "What is the maximum cant deficiency for freight trains?",
    "Check a curve: 160 km/h, radius 1200 m, applied cant 100 mm on ballasted track.",
    "Which turnout do I need for 100 km/h on the diverging track?",
]
prompt = st.chat_input("Ask about the documents...")
if not st.session_state.messages and not prompt:
    st.markdown("**Try:**\n" + "\n".join(f"- {e}" for e in examples))

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if mode == "Search only":
            results = svc.retriever.search(prompt, k=5)
            text = "\n\n".join(f"**{r.citation()}**\n\n{r.chunk.text}" for r in results) or "No results."
            st.markdown(text)
            st.session_state.messages.append({"role": "assistant", "content": text})
        else:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            with st.spinner("Thinking..."):
                try:
                    ans = svc.agent().chat(prompt, history)
                except Exception as exc:
                    st.error(f"Agent error: {exc}. Check the LLM settings in .env (Ollama running? API key and model name correct?). "
                             "Switch to 'Search only' to test retrieval without an LLM.")
                    st.stop()
            st.markdown(ans.text)
            for tc in ans.tool_calls:
                with st.expander(f"\U0001f527 {tc.name}"):
                    st.json(tc.arguments)
                    st.code(tc.output)
            st.session_state.messages.append({"role": "assistant", "content": ans.text, "tool_calls": ans.tool_calls})
