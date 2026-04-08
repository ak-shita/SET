import fitz  #PyMuPDF
import re

def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)  
    text = re.sub(r'\[.*?\]', '', text) #citation
    return text.lower()