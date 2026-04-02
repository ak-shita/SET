import fitz  # PyMuPDF
import re

def extract_text_from_pdf(pdf_file):
    # Streamlit uploads are file-like objects, so we read the stream
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
    text = re.sub(r'\[.*?\]', '', text) # Remove citations like [1, 2]
    return text.lower()