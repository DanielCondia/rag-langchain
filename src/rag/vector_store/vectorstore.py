import logging
import os

from langchain_chroma import Chroma
from ..embeddings import get_embeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_vector_store(docs, persistence_directory=None):
    if persistence_directory is None:
        persistence_directory = './chroma_db_pdf'

    embeddings = get_embeddings()
    
    try:
        vector_store = Chroma.from_documents(
            docs, 
            embeddings, 
            persist_directory=persistence_directory
        )
        logger.info(f"Vector store created successfully")
        return vector_store
    except Exception as e:
        logger.error(f"Error creating vector store: {str(e)}")
        raise


def get_vector_store(persistence_directory=None):
    if persistence_directory is None:
        persistence_directory = './chroma_db_pdf'

    try:
        vector_store = Chroma(persist_directory=persistence_directory, embedding_function=get_embeddings())
        logger.info(f"Vector store loaded successfully")
        return vector_store
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise
