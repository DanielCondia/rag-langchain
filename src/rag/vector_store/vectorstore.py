import logging
import os
import sys
from multiprocessing import freeze_support

from langchain_chroma import Chroma
from ..embeddings import get_embeddings

# Add Windows multiprocessing support
if __name__ == '__main__':
    freeze_support()
    if sys.platform.startswith('win'):
        # Set the start method to 'spawn' for Windows
        from multiprocessing import set_start_method
        set_start_method('spawn', force=True)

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

def get_cached_vector_store():
    return Chroma(collection_name='qa_cache', embedding_function=get_embeddings(), persist_directory='./chroma_db_cache')

def find_cached_vector_store(question):
    cache_db = get_cached_vector_store()
    result = cache_db.similarity_search_with_score(question, k=1)
    print(result)
    if result:
        doc, score = result[0]
        if score <= 0.2:
            return doc.metadata['answer']
    return None

def save_cached_vector_store(question, answer):
    cache_db = get_cached_vector_store()
    cache_db.add_texts([question], metadatas=[{'answer': answer}])
