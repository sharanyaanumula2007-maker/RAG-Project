import chromadb

from sentence_transformers import SentenceTransformer


# Configuration
VECTOR_DB_FOLDER = "vector_db"

COLLECTION_NAME = "legal_cases_v2"

MODEL_NAME = "all-MiniLM-L6-v2"


# Load model
print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=VECTOR_DB_FOLDER
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# Retrieve unique case files
def retrieve_cases(query, top_k):

    total_chunks = collection.count()

    if total_chunks == 0:
        print("Database is empty. Run store_embeddings.py first.")
        return

    # Convert scenario into embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Start with an initial number of candidate chunks
    fetch_count = min(total_chunks, max(top_k * 5, 20))

    best_cases = {}

    while True:

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_count,
            include=["metadatas", "distances"]
        )

        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # Keep only the best matching chunk per PDF
        for metadata, distance in zip(metadatas, distances):

            pdf_path = metadata["pdf_path"]

            similarity = 1 - distance

            if (
                pdf_path not in best_cases
                or similarity > best_cases[pdf_path]["similarity"]
            ):

                best_cases[pdf_path] = {
                    "file_name": metadata["file_name"],
                    "pdf_path": pdf_path,
                    "similarity": similarity
                }

        # Stop when enough unique PDFs are found
        # or all chunks have been searched
        if len(best_cases) >= top_k or fetch_count >= total_chunks:
            break

        fetch_count = min(total_chunks, fetch_count * 2)

    # Sort case files by similarity
    ranked_cases = sorted(
        best_cases.values(),
        key=lambda x: x["similarity"],
        reverse=True
    )

    # Select requested number of case files
    ranked_cases = ranked_cases[:top_k]

    # Display results
    print("\n========== RELATED CASE FILES ==========")

    if not ranked_cases:
        print("No related case files found.")

    for i, case in enumerate(ranked_cases, start=1):

        print(f"\n{i}. Case File: {case['file_name']}")

        print(f"   PDF Path: {case['pdf_path']}")

        print(
            f"   Similarity: {case['similarity']:.4f}"
        )

    print("\n========================================")


# Main function
def main():

    print("\nLEGAL CASE RETRIEVAL SYSTEM")

    query = input(
        "\nEnter the incident scenario: "
    )

    top_k = int(
        input("\nHow many related case files do you want? ")
    )

    if top_k <= 0:
        print("Enter a positive number.")
        return

    retrieve_cases(query, top_k)


if __name__ == "__main__":
    main()