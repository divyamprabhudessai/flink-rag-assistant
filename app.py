import os

import streamlit as st

from rag import Index, answer

st.set_page_config(page_title="Flink Docs Assistant")
st.title("Flink Docs Assistant")
st.caption("Answers from the Apache Flink 1.20 Table/SQL documentation, with sources.")


@st.cache_resource(show_spinner="Indexing the documentation (first run takes a few minutes)...")
def get_index():
    return Index()


def get_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY")


index = get_index()
question = st.text_input("Question", placeholder="How does mini-batch aggregation work?", max_chars=500)

if question:
    try:
        result = answer(index, question, get_key())
    except Exception as error:
        st.error(f"The language model call failed ({type(error).__name__}). Please try again.")
        st.stop()

    if result["answer"]:
        st.markdown(result["answer"])
    else:
        st.info("No Gemini API key is set, so only the retrieved passages are shown.")
    if result["blocked_by"]:
        st.warning(f"Guardrail: {result['blocked_by']}.")
    st.caption(f"Retrieval {result['retrieval_ms']:.0f} ms · total {result['total_ms']:.0f} ms"
               + (f" · {result['tokens']} tokens" if result["tokens"] else ""))
    for number, hit in enumerate(result["hits"], 1):
        with st.expander(f"[{number}] {hit['source']} · {hit['heading']} (similarity {hit['score']:.2f})"):
            st.text(hit["text"])
