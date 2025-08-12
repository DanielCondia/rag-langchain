from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

def load_pdf():
    file_path = '../../../data/preguntas_frecuentes.pdf'
    loader = PyPDFLoader(file_path)
    return loader.load_and_split()



