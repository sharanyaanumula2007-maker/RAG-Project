import chromadb
from sentence_transformers import SentenceTransformer

# Load text
with open("extracted_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Create chunks
chunk_size = 500
overlap = 50
chunks = []

for i in range(0, len(text), chunk_size - overlap):
    chunks.append(text[i:i + chunk_size])

# Create embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)

# Open vector database
client = chromadb.PersistentClient(path="vector_db")
collection = client.get_or_create_collection("legal_documents")

# Store everything
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Stored", len(chunks), "chunks in ChromaDB!")