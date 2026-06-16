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

print("\n🔥 RAG Chatbot is Ready! Type 'exit' to stop.\n")

while True:
    question = input("Ask: ")

    if question.lower() == "exit":
        break

    # Convert question to embedding
    q_emb = model.encode([question])[0]

    # Similarity search
    scores = np.dot(embeddings, q_emb) / (
        np.linalg.norm(embeddings, axis=1) *
        np.linalg.norm(q_emb)
    )

    best_idx = np.argmax(scores)
    context = chunks[best_idx]

    # Build prompt
    prompt = f"""
You are a helpful AI assistant. Answer ONLY using the context below.

Context:
{context}

Question:
{question}
"""

    # Call Groq LLM
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=300
    )

    print("\nAnswer:\n")
    print(response.choices[0].message.content)
    print("\n" + "-"*50)