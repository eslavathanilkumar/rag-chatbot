import streamlit as st
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load embeddings
with open("vectorstore/resume_embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = data["embeddings"]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

st.title("🤖 AI Resume Chatbot (RAG + LLM)")
st.write("Ask questions about the resume")

query = st.text_input("Enter your question:")

if query:
    # Embed query
    q_emb = model.encode([query])[0]

    # Similarity search
    scores = np.dot(embeddings, q_emb) / (
        np.linalg.norm(embeddings, axis=1) *
        np.linalg.norm(q_emb)
    )

    best_idx = np.argmax(scores)
    context = chunks[best_idx]

    prompt = f"""
You are an AI assistant. Answer using only the context below.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300
    )

    st.subheader("Answer:")
    st.write(response.choices[0].message.content)

    with st.expander("🔍 Retrieved Context"):
        st.write(context)