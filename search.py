import chromadb

client = chromadb.PersistentClient(path="vector_db")
collection = client.get_collection("legal_documents")

question = input("Ask a question: ")

results = collection.query(
    query_texts=[question],
    n_results=3
)

for i, document in enumerate(results["documents"][0]):
    print(f"\n--- Result {i + 1} ---")
    print(document)