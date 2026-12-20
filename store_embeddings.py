import os
import fitz
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


DATA_FOLDER = "data"
VECTOR_DB_FOLDER = "vector_db"

COLLECTION_NAME = "legal_cases_v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_BATCH_SIZE = 32
INSERT_BATCH_SIZE = 100

MODEL_NAME = "all-MiniLM-L6-v2"


print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


client = chromadb.PersistentClient(
    path=VECTOR_DB_FOLDER
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def extract_pdf_text(pdf_path):

    text = ""

    try:
        with fitz.open(pdf_path) as document:

            for page in document:
                text += page.get_text("text") + "\n"

    except Exception as e:

        print(f"Error reading {pdf_path}: {e}")
        return ""

    return text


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


def is_already_indexed(pdf_path):

    absolute_path = str(pdf_path.resolve())

    result = collection.get(
        where={"pdf_path": absolute_path},
        include=["metadatas"],
        limit=1
    )

    if not result["ids"]:
        return False

    metadata = result["metadatas"][0]

    current_modified = os.path.getmtime(pdf_path)

    stored_modified = metadata.get("modified_time")

    return stored_modified is not None and abs(
        stored_modified - current_modified
    ) < 0.001


def process_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    text = extract_pdf_text(pdf_path)

    if not text.strip():
        print("No extractable text found.")
        return False

    chunks = create_chunks(text)

    if not chunks:
        print("No chunks generated.")
        return False

    absolute_path = str(pdf_path.resolve())

    modified_time = os.path.getmtime(pdf_path)

    embeddings = model.encode(
        chunks,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    ids = [
        f"{absolute_path}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "pdf_path": absolute_path,
            "file_name": pdf_path.name,
            "chunk_index": i,
            "modified_time": modified_time
        }
        for i in range(len(chunks))
    ]

    collection.delete(
        where={"pdf_path": absolute_path}
    )

    for start in range(0, len(chunks), INSERT_BATCH_SIZE):

        end = start + INSERT_BATCH_SIZE

        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end]
        )

    print(f"Chunks stored: {len(chunks)}")

    return True


def main():

    data_path = Path(DATA_FOLDER)

    pdf_files = list(data_path.rglob("*.pdf"))

    print(f"\nTotal PDF files found: {len(pdf_files)}")

    if not pdf_files:
        print("No PDF files found.")
        return

    processed = 0
    skipped = 0
    failed = 0

    current_paths = {
        str(pdf.resolve())
        for pdf in pdf_files
    }

    existing = collection.get(
        include=["metadatas"]
    )

    existing_paths = {
        metadata["pdf_path"]
        for metadata in existing["metadatas"]
    }

    deleted_paths = existing_paths - current_paths

    for path in deleted_paths:

        collection.delete(
            where={"pdf_path": path}
        )

        print(f"Removed deleted PDF: {path}")

    for index, pdf_path in enumerate(pdf_files, start=1):

        print(f"\n[{index}/{len(pdf_files)}]")

        try:

            if is_already_indexed(pdf_path):

                print(f"Skipped: {pdf_path.name}")
                skipped += 1
                continue

            if process_pdf(pdf_path):
                processed += 1

            else:
                failed += 1

        except Exception as e:

            print(f"Failed: {pdf_path.name} - {e}")
            failed += 1

    print("\n========== INDEXING REPORT ==========")

    print(f"Total PDFs found: {len(pdf_files)}")
    print(f"New/updated PDFs: {processed}")
    print(f"Skipped PDFs: {skipped}")
    print(f"Failed PDFs: {failed}")

    print(f"Total indexed chunks: {collection.count()}")

    print("\n========== INDEXING COMPLETED ==========")


if __name__ == "__main__":
    main()