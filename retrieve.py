import chromadb
from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="vector_db")

# Get the existing collection
collection = client.get_collection("legal_documents")

# Ask a question
query = input("Ask a question: ")

# Convert question into an embedding
query_embedding = model.encode(query).tolist()

# Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# Display retrieved chunks
print("\nRelevant information:\n")

for i, document in enumerate(results["documents"][0]):
    print(f"--- Result {i + 1} ---")
    print(document)
    print()