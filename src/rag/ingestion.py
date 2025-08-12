# Carga de pdf / pagina web y chunkin

from langchain.document_loaders import PyPDFLoader

def load_and_chunk(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load_and_split()
    return docs