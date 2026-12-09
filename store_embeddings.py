import os
import fitz
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Configuration
DATA_FOLDER = "data"
VECTOR_DB_FOLDER = "vector_db"

COLLECTION_NAME = "legal_cases_v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

MODEL_NAME = "all-MiniLM-L6-v2"


# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


# Initialize ChromaDB
client = chromadb.PersistentClient(
    path=VECTOR_DB_FOLDER
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# Extract text from PDF
def extract_pdf_text(pdf_path):

    text = ""

    try:
        document = fitz.open(pdf_path)

        for page in document:
            text += page.get_text("text") + "\n"

        document.close()

    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

    return text


# Split text into chunks
def create_chunks(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# Process individual PDF
def process_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    text = extract_pdf_text(str(pdf_path))

    if not text.strip():
        print("No extractable text found.")
        return

    chunks = create_chunks(text)

    if not chunks:
        print("No chunks generated.")
        return

    # Store original PDF path in metadata
    absolute_path = str(pdf_path.resolve())

    # Remove previous records for this PDF
    collection.delete(
        where={"pdf_path": absolute_path}
    )

    # Generate embeddings
    embeddings = model.encode(
        chunks,
        batch_size=32,
        normalize_embeddings=True
    )

    ids = [
        f"{absolute_path}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "pdf_path": absolute_path,
            "file_name": pdf_path.name,
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]

    # Store in batches
    for start in range(0, len(chunks), 100):

        end = start + 100

        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end]
        )

    print(f"Chunks stored: {len(chunks)}")


# Main function
def main():

    data_path = Path(DATA_FOLDER)

    pdf_files = list(data_path.rglob("*.pdf"))

    print(f"\nTotal PDF files found: {len(pdf_files)}")

    if not pdf_files:
        print("No PDF files found.")
        return

    for pdf_path in pdf_files:
        process_pdf(pdf_path)

    print("\n========== INDEXING COMPLETED ==========")

    print("Total indexed chunks:", collection.count())

    print("========================================")


if __name__ == "__main__":
    main()