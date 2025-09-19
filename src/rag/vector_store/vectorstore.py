import json
import logging
import os

from langchain_chroma import Chroma
from ..embeddings import get_embeddings
from ...base_models.OutputResponse import OutputResponse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_EFS_MOUNT_PATH = os.getenv("EFS_MOUNT_PATH", "/mnt/efs")

def create_vector_store(docs, source: str = "local"):
    persistence_directory = _get_path_from_source(source)

    os.makedirs(persistence_directory, exist_ok=True)
    embeddings = get_embeddings()
    
    try:
        vector_store = Chroma.from_documents(
            docs, 
            embeddings, 
            persist_directory=persistence_directory
        )
        logger.info(f"Vector store created successfully in {persistence_directory}")
        return vector_store
    except Exception as e:
        logger.error(f"Error creating vector store: {str(e)}")
        raise


def get_vector_store(source: str = "local"):
    """
    Obtiene el vector store

    Args:
        source: local or production

    Returns: vector store

    """
    persistence_directory = _get_path_from_source(source)

    if not os.path.exists(persistence_directory):
        raise ValueError(f"Vector store directory {persistence_directory} does not exist")

    try:
        vector_store = Chroma(persist_directory=persistence_directory, embedding_function=get_embeddings())
        logger.info(f"Vector store loaded successfully from {persistence_directory}")
        return vector_store
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise

def find_cached_vector_store(question):
    cache_db = _get_cached_vector_store()
    result = cache_db.similarity_search_with_score(question, k=2)
    if result:
        doc, score = result[0]
        if score <= 0.2:
            try:
                cached_data = json.loads(doc.metadata['output_response'])
                return OutputResponse(**cached_data)
            except (json.JSONDecoder, KeyError, TypeError) as e:
                logger.error(f"Error decoding JSON: {str(e)}")
                return None
    return None

def save_cached_vector_store(question, output_response):
    cache_db = _get_cached_vector_store()
    response_json = output_response.model_dump_json()
    cache_db.add_texts([question], metadatas=[{'output_response': response_json}])

def _get_path_from_source(source: str):
    """
    Obtiene el path de persistencia según el source
    Args:
        source: local o production

    Returns: path de persistencia

    """
    if source == "local":
        return 'src/chroma_db_pdf'
    elif source == "production":
        return os.path.join(_EFS_MOUNT_PATH, "chroma_db_pdf")
    else:
        raise ValueError("Invalid source. Must be 'local' or 'production'")


def _get_cached_vector_store(source: str = "local"):
    if source == "local":
        persistence_directory = 'src/chroma_db_cache'
    elif source == "production":
        persistence_directory = os.path.join(_EFS_MOUNT_PATH, "chroma_db_cache")
    else:
        raise ValueError("Invalid source. Must be 'local' or 'production'")

    if not os.path.exists(persistence_directory):
        raise ValueError(f"Vector store directory {persistence_directory} does not exist")

    return Chroma(
        collection_name='qa_cache',
        embedding_function=get_embeddings(),
        persist_directory=persistence_directory
    )