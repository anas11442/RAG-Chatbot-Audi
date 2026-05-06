import re
import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------- PDF ----------------
def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    return loader.load()

# ---------------- Clean ----------------
def clean_text(text):
    text = re.sub(r'\t+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------- Split ----------------
def split_docs(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    return splitter.split_documents(documents)

# ---------------- Embeddings ----------------
def create_embeddings(chunks, batch_size=100):
    all_embeddings = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        texts = [c.page_content for c in batch]

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )

        all_embeddings.extend([e.embedding for e in response.data])

    return np.array(all_embeddings)

# ---------------- FAISS ----------------
def build_vector_db(chunks, embeddings):
    embeddings = embeddings.astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

# ---------------- Full Pipeline ----------------
def build_rag(pdf_path):
    docs = load_pdf(pdf_path)

    for d in docs:
        d.page_content = clean_text(d.page_content)

    chunks = split_docs(docs)
    embeddings = create_embeddings(chunks)
    index = build_vector_db(chunks, embeddings)

    return index, chunks

# ---------------- Search ----------------
def search_chunks(query, index, chunks, top_k=3):
    res = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )

    q_emb = np.array([res.data[0].embedding]).astype("float32")

    _, idx = index.search(q_emb, top_k)

    return [chunks[i] for i in idx[0]]

# ---------------- Answer ----------------
def generate_answer(query, context_chunks):
    context = "\n\n".join(c.page_content for c in context_chunks)

    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer only from context."},
            {"role": "user", "content": f"Context:\n{context}\n\nQ:{query}"}
        ],
        temperature=0.2
    )

    return res.choices[0].message.content