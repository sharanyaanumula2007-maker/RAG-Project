from sentence_transformers import SentenceTransformer

with open("extracted_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunk_size = 1000
chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)