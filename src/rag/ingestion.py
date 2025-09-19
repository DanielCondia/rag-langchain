# Carga de pdf / pagina web y chunkin
import logging

from src.aws.S3DocumentService import S3DocumentService
from src.rag.text_splitter import get_text_splitter
from langchain_community.document_loaders import PyPDFLoader

from src.rag.vector_store.vectorstore import create_vector_store

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_pdf_files_from_s3():
    s3_service = S3DocumentService("rag-documents-bucket-revo-chat-bot")
    return s3_service.get_pdf_files_for_processing()

def load_and_chunk(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    return get_text_splitter(documents=docs)

def process_documents(source: str = "local"):
    pdfs = get_pdf_files_from_s3()
    vector_store = None
    for pdf in pdfs:
        vector_store = create_vector_store(load_and_chunk(pdf), source)
    if vector_store is not None:
        logger.info("Background task completed: Documents loaded successfully.")
    else:
        logger.error("Background task failed: Error creating vector store.")