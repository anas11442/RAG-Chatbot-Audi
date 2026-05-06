# streamlit run app.py

import streamlit as st
from rag_pipeline import build_rag, search_chunks, generate_answer

st.title("🚗 Audi Manual Chatbot")

@st.cache_resource
def load_system():
    index, chunks = build_rag("data/2024-audi-a1-owners-manual_251212_110448.pdf")
    return index, chunks

index, chunks = load_system()

query = st.text_input("اسأل عن السيارة:")

if query:
    docs = search_chunks(query, index, chunks)
    answer = generate_answer(query, docs)

    st.subheader("الإجابة")
    st.write(answer)

    st.subheader("المصادر")
    for i, d in enumerate(docs):
        st.text(f"{i+1}. {d.page_content[:300]}")