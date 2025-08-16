# Carga de pdf / pagina web y chunkin
from src.rag.text_splitter import get_text_splitter
from langchain_community.document_loaders import PyPDFLoader

def load_and_chunk(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    return get_text_splitter(documents=docs)