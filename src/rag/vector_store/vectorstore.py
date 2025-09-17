import json
import logging
import pathlib

from langchain_chroma import Chroma
from ..embeddings import get_embeddings
from ...base_models.OutputResponse import OutputResponse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# Obtener la ruta del directorio base del proyecto
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
S3_BUCKET_NAME = "your-s3-bucket-name"

def create_vector_store(docs, source: str = "local"):
    if source == "local":
        persistence_directory = 'src/chroma_db_pdf'
    elif source == "production":
        persistence_directory = f"s3://{S3_BUCKET_NAME}/chroma_db_pdf"
    else:
        raise ValueError("Invalid source. Must be 'local' or 'production'")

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
        persistence_directory = 'src/chroma_db_pdf'

    try:
        vector_store = Chroma(persist_directory=persistence_directory, embedding_function=get_embeddings())
        logger.info(f"Vector store loaded successfully")
        return vector_store
    except Exception as e:
        logger.error(f"Error loading vector store: {str(e)}")
        raise

def get_cached_vector_store():
    return Chroma(
        collection_name='qa_cache',
        embedding_function=get_embeddings(),
        persist_directory='src/chroma_db_cache'
    )

def find_cached_vector_store(question):
    cache_db = get_cached_vector_store()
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
    cache_db = get_cached_vector_store()
    response_json = output_response.model_dump_json()
    cache_db.add_texts([question], metadatas=[{'output_response': response_json}])
