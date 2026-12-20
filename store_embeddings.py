import os
import fitz
import chromadb
import time
import threading
import psutil
import uuid

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ================= CONFIGURATION =================

DATA_FOLDER = "data"
VECTOR_DB_FOLDER = "vector_db"

COLLECTION_NAME = "legal_cases_v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_BATCH_SIZE = 32
INSERT_BATCH_SIZE = 100

MODEL_NAME = "all-MiniLM-L6-v2"


# ================= PERFORMANCE MONITORING =================

process = psutil.Process(os.getpid())

peak_memory = 0
stop_monitoring = threading.Event()


def monitor_memory():

    global peak_memory

    while not stop_monitoring.wait(0.1):

        memory = process.memory_info().rss / (1024 * 1024)

        peak_memory = max(peak_memory, memory)


# ================= LOAD MODEL =================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME, device="cpu")


# ================= CHROMADB CONNECTION =================

client = chromadb.PersistentClient(
    path=VECTOR_DB_FOLDER
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ================= PDF EXTRACTION AND CHUNKING =================

def extract_pdf_chunks(pdf_path):

    buffer = ""

    try:

        with fitz.open(pdf_path) as document:

            for page in document:

                page_text = page.get_text("text")

                buffer += page_text + "\n"

                while len(buffer) >= CHUNK_SIZE:

                    chunk = buffer[:CHUNK_SIZE].strip()

                    if chunk:
                        yield chunk

                    buffer = buffer[
                        CHUNK_SIZE - CHUNK_OVERLAP:
                    ]

        if buffer.strip():
            yield buffer.strip()

    except Exception as e:

        print(f"Error reading {pdf_path}: {e}")
        raise


# ================= CHECK EXISTING PDF =================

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


# ================= PROCESS PDF =================

def process_pdf(pdf_path):

    print(f"\nProcessing: {pdf_path.name}")

    absolute_path = str(pdf_path.resolve())

    modified_time = os.path.getmtime(pdf_path)

    batch_chunks = []
    total_chunks = 0

    # Unique identifier for this indexing operation
    indexing_token = str(uuid.uuid4())

    def insert_batch(chunks, start_index):

        embeddings = model.encode(
            chunks,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        ids = [
            f"{absolute_path}_{indexing_token}_{i}"
            for i in range(
                start_index,
                start_index + len(chunks)
            )
        ]

        metadatas = [
            {
                "pdf_path": absolute_path,
                "file_name": pdf_path.name,
                "chunk_index": start_index + i,
                "modified_time": modified_time,
                "indexing_token": indexing_token
            }
            for i in range(len(chunks))
        ]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

    # STEP 1: Generate and insert new chunks
    try:

        for chunk in extract_pdf_chunks(pdf_path):

            batch_chunks.append(chunk)

            if len(batch_chunks) >= INSERT_BATCH_SIZE:

                insert_batch(batch_chunks, total_chunks)

                total_chunks += len(batch_chunks)

                batch_chunks = []

        if batch_chunks:

            insert_batch(batch_chunks, total_chunks)

            total_chunks += len(batch_chunks)

        if total_chunks == 0:

            raise ValueError(
                "No chunks generated. Existing records preserved."
            )

    except Exception:

        # Remove only newly inserted temporary records
        collection.delete(
            where={
                "$and": [
                    {"pdf_path": absolute_path},
                    {"indexing_token": indexing_token}
                ]
            }
        )

        raise

    # STEP 2: Find previously indexed records
    existing_records = collection.get(
        where={"pdf_path": absolute_path},
        include=["metadatas"]
    )

    old_ids = [
        record_id
        for record_id, metadata in zip(
            existing_records["ids"],
            existing_records["metadatas"]
        )
        if metadata.get("indexing_token") != indexing_token
    ]

    # STEP 3: Delete old records after successful indexing
    if old_ids:

        collection.delete(ids=old_ids)

    print(f"Chunks stored: {total_chunks}")

    return total_chunks


# ================= MAIN FUNCTION =================

def main():

    global peak_memory

    data_path = Path(DATA_FOLDER)

    pdf_files = list(data_path.rglob("*.pdf"))

    print(f"\nTotal PDF files found: {len(pdf_files)}")

    if not pdf_files:
        print("No PDF files found.")
        return

    processed = 0
    skipped = 0
    failed = 0
    total_new_chunks = 0

    # Start performance monitoring

    initial_memory = process.memory_info().rss / (1024 * 1024)

    peak_memory = initial_memory

    stop_monitoring.clear()

    monitor_thread = threading.Thread(
        target=monitor_memory,
        daemon=True
    )

    monitor_thread.start()

    start_time = time.perf_counter()

    try:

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

        # Remove records belonging to deleted PDFs

        for path in deleted_paths:

            collection.delete(
                where={"pdf_path": path}
            )

            print(f"Removed deleted PDF: {path}")

        # Process all available PDFs

        for index, pdf_path in enumerate(pdf_files, start=1):

            print(f"\n[{index}/{len(pdf_files)}]")

            try:

                if is_already_indexed(pdf_path):

                    print(f"Skipped: {pdf_path.name}")

                    skipped += 1
                    continue

                chunks = process_pdf(pdf_path)

                if chunks > 0:

                    processed += 1
                    total_new_chunks += chunks

                else:

                    failed += 1

            except Exception as e:

                print(f"Failed: {pdf_path.name} - {e}")

                failed += 1

    finally:

        end_time = time.perf_counter()

        stop_monitoring.set()

        monitor_thread.join()

        final_memory = process.memory_info().rss / (1024 * 1024)

        peak_memory = max(
            peak_memory,
            final_memory
        )

    # ================= FINAL REPORT =================

    execution_time = end_time - start_time

    indexing_speed = (
        total_new_chunks / execution_time
        if execution_time > 0
        else 0
    )

    print("\n========== INDEXING REPORT ==========")

    print(f"Total PDFs found: {len(pdf_files)}")
    print(f"New/updated PDFs: {processed}")
    print(f"Skipped PDFs: {skipped}")
    print(f"Failed PDFs: {failed}")

    print(f"New chunks indexed: {total_new_chunks}")
    print(f"Total indexed chunks: {collection.count()}")

    print("\n========== PERFORMANCE REPORT ==========")

    print(f"Execution time: {execution_time:.2f} seconds")

    print(f"Initial RAM usage: {initial_memory:.2f} MB")

    print(f"Peak RAM usage: {peak_memory:.2f} MB")

    print(f"Final RAM usage: {final_memory:.2f} MB")

    print(f"Indexing speed: {indexing_speed:.2f} chunks/second")

    print("\n========== INDEXING COMPLETED ==========")


if __name__ == "__main__":
    main()