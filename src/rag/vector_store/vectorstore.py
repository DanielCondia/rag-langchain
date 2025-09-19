import json
import logging
import os
import time

from langchain_chroma import Chroma
from ..embeddings import get_model_embedding
from ...base_models.OutputResponse import OutputResponse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from collections import OrderedDict
_response_cache = OrderedDict()

_cache_vector_store = None

_EFS_MOUNT_PATH = os.getenv("EFS_MOUNT_PATH", "/mnt/efs")

def create_vector_store(docs, source: str = "local"):
    persistence_directory = _get_path_from_source(source)

    os.makedirs(persistence_directory, exist_ok=True)
    embeddings = get_model_embedding()
    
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
        vector_store = Chroma(persist_directory=persistence_directory, embedding_function=get_model_embedding())
        logger.info(f"Vector store loaded successfully from {persistence_directory}")
        return vector_store
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise

def find_cached_vector_store(question):
    # Check in-memory cache first
    in_memory_resp = get_cached_response(question)
    if in_memory_resp is not None:
        return in_memory_resp
    
    # Fallback to Chroma similarity search
    cache_db = _get_cached_vector_store()
    result = cache_db.similarity_search_with_score(question, k=2)
    if result:
        doc, score = result[0]
        if score <= 0.3:
            try:
                cached_data = json.loads(doc.metadata['output_response'])
                # Add to in-memory cache on hit
                resp = OutputResponse(**cached_data)
                _response_cache[question] = resp
                _response_cache.move_to_end(question)
                if len(_response_cache) > 100:
                    _response_cache.popitem(last=False)
                return resp
            except (json.JSONDecoder, KeyError, TypeError) as e:
                logger.error(f"Error decoding JSON: {str(e)}")
                return None
    return None

def save_cached_vector_store(question, output_response):
    # In-memory cache
    _response_cache[question] = output_response
    _response_cache.move_to_end(question)
    if len(_response_cache) > 100:
        _response_cache.popitem(last=False)
    
    # Chroma cache
    cache_db = _get_cached_vector_store()
    response_json = output_response.model_dump_json()
    timestamp = time.time()
    cache_db.add_texts([question], metadatas=[{'output_response': response_json, 'timestamp': timestamp}])


def get_cached_response(question):
    if question in _response_cache:
        response = _response_cache[question]
        _response_cache.move_to_end(question)
        logger.info(f"In-memory cache hit for question: {question[:50]}...")
        return response
    return None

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
    global _cache_vector_store
    if _cache_vector_store is None:
        persistence_directory = _get_path_from_source(source)

        if not os.path.exists(persistence_directory):
            raise ValueError(f"Vector store directory {persistence_directory} does not exist")

        _cache_vector_store = Chroma(
            collection_name='qa_cache',
            embedding_function=get_model_embedding(),
            persist_directory=persistence_directory
        )
    return _cache_vector_store


def warm_cache(source: str = "local", max_entries: int = 100):
    """Warm the in-memory cache by loading recent entries from persistent Chroma cache."""
    global _response_cache
    cache_db = _get_cached_vector_store(source)
    all_docs = cache_db.get()
    if not all_docs['metadatas']:
        logger.info("No cached entries to warm.")
        return

    docs_with_time = []
    for i, metadata in enumerate(all_docs['metadatas']):
        if 'timestamp' in metadata and 'output_response' in metadata:
            try:
                timestamp = metadata['timestamp']
                question = all_docs['documents'][i]
                resp_json = metadata['output_response']
                docs_with_time.append((timestamp, question, resp_json))
            except (KeyError, IndexError) as e:
                logger.warning(f"Skipping invalid cache entry: {e}")
                continue

    if not docs_with_time:
        logger.info("No valid cached entries to warm.")
        return

    # Sort by timestamp descending (most recent first)
    sorted_docs = sorted(docs_with_time, key=lambda x: x[0], reverse=True)
    warmed_count = 0
    for _, question, resp_json in sorted_docs[:max_entries]:
        try:
            resp = OutputResponse.model_validate_json(resp_json)
            _response_cache[question] = resp
            warmed_count += 1
        except Exception as e:
            logger.warning(f"Failed to load cache entry for question '{question[:50]}...': {e}")
            continue

    logger.info(f"Warmed in-memory cache with {warmed_count} recent entries from persistent store.")