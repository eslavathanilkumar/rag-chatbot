from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import pickle

# Read PDF
pdf = PdfReader("data/Anil_Resume.pdf")

text = ""

for page in pdf.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text

# Chunk text
chunks = [text[i:i+500] for i in range(0, len(text), 500)]

print("Number of chunks:", len(chunks))

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(chunks)

# Save embeddings
with open("vectorstore/resume_embeddings.pkl", "wb") as f:
    pickle.dump(
        {
            "chunks": chunks,
            "embeddings": embeddings
        },
        f
    )

print("Embeddings saved successfully!")