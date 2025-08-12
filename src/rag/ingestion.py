# Carga de pdf / pagina web y chunkin

from langchain.document_loaders import PyPDFLoader

def load_and_chunk(pdf_path, chunk_size=1000, overlap=100):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load_and_split(chunk_size=chunk_size, chunk_overlap=overlap)
    return docs