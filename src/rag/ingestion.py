# Carga de pdf / pagina web y chunkin
import logging
import time
from concurrent.futures import ThreadPoolExecutor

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
    start_time = time.perf_counter()
    pdfs = get_pdf_files_from_s3()
    if not pdfs:
        logger.warning("No PDFs found to process.")
        return

    all_chunks = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        chunk_futures = [executor.submit(load_and_chunk, pdf) for pdf in pdfs]
        for future in chunk_futures:
            try:
                chunks = future.result()
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Error processing PDF: {e}")

    vector_store = None
    if all_chunks:
        vector_store = create_vector_store(all_chunks, source)
        end_time = time.perf_counter()
        logger.info(f"Ingestion completed in {end_time - start_time:.2f} seconds. Processed {len(all_chunks)} chunks from {len(pdfs)} PDFs.")
    else:
        logger.error("No chunks generated.")
        return

    if vector_store is not None:
        logger.info("Background task completed: Documents loaded successfully.")
    else:
        logger.error("Background task failed: Error creating vector store.")