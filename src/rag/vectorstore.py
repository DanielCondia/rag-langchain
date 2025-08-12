import os
import logging
from pathlib import Path
from langchain_chroma import Chroma
from .embeddings import get_gemini_embeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Get the absolute path to the project root
PROJECT_ROOT = Path(__file__).parent.parent.parent.absolute()
DEFAULT_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")

def create_vector_store(docs, persistence_directory=None):
    """
    Creates a vector store from documents using Gemini embeddings.
    
    Args:
        docs: List of documents to store
        persistence_directory: Directory to persist the vector store. If None, uses the default.
        
    Returns:
        A Chroma vector store instance
    """
    if persistence_directory is None:
        persistence_directory = DEFAULT_DB_DIR
    
    # Ensure the directory exists
    os.makedirs(persistence_directory, exist_ok=True)
    
    logger.info(f"Creating vector store in {persistence_directory}")
    embeddings = get_gemini_embeddings()
    
    try:
        vector_store = Chroma.from_documents(
            docs, 
            embeddings, 
            persist_directory=persistence_directory
        )
        # Explicitly persist to ensure data is saved
        vector_store.persist()
        logger.info(f"Vector store created successfully with {len(docs)} documents")
        return vector_store
    except Exception as e:
        logger.error(f"Error creating vector store: {str(e)}")
        raise

def get_vector_store(persistence_directory=None):
    """
    Loads an existing vector store.
    
    Args:
        persistence_directory: Directory where the vector store is persisted. If None, uses the default.
        
    Returns:
        A Chroma vector store instance, or None if it doesn't exist
    """
    if persistence_directory is None:
        persistence_directory = DEFAULT_DB_DIR
    
    if not os.path.exists(persistence_directory):
        logger.warning(f"Vector store directory {persistence_directory} does not exist")
        return None
    
    try:
        logger.info(f"Loading vector store from {persistence_directory}")
        embeddings = get_gemini_embeddings()
        vector_store = Chroma(
            persist_directory=persistence_directory,
            embedding_function=embeddings
        )
        logger.info(f"Vector store loaded successfully with {vector_store._collection.count()} documents")
        return vector_store
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise