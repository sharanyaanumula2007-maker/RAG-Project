with open("extracted_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunk_size = 1000

chunks = []

for i in range(0, len(text), chunk_size):
    chunks.append(text[i:i + chunk_size])

print("Total chunks:", len(chunks))
print("\nFirst chunk:\n")
print(chunks[0])