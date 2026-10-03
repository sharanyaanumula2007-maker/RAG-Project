import fitz

pdf_path = "data/A_K_Gopalan_vs_The_State_Of_Madras_Union_Of_India__on_19_May_1950_1.pdf"

doc = fitz.open(pdf_path)

with open("extracted_text.txt", "w", encoding="utf-8") as f:
    for page in doc:
        f.write(page.get_text())

print("Text extracted successfully!")