import logging
import os
import pathlib

from src.rag.retrieval import process_query
from src.base_models.Query import Query
from src.rag.ingestion import load_and_chunk
from src.rag.vector_store.vectorstore import get_vector_store, create_vector_store, find_cached_vector_store, \
    save_cached_vector_store
from fastapi import FastAPI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if API key is available
# Comentado temporalmente para testing
# if not os.getenv("GOOGLE_API_KEY"):
#     raise ValueError("GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")

# if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
#     raise ValueError("HUGGINGFACEHUB_API_TOKEN environment variable is not set. Please set it in the .env file.")

# if not os.getenv("LANGSMITH_API_KEY"):
#     raise ValueError("LANGSMITH_API_KEY environment variable is not set. Please set it in the .env file.")

app = FastAPI(title="RAG Service with Gemini", 
              description="A RAG service using Google's Gemini model for embeddings and text generation")


logger = logging.getLogger(__name__)
# Obtener la ruta del directorio base del proyecto
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "RAG with Gemini",
        "endpoints": {
            "query": "/api/v1/rag/",
            "conversations": "/api/v1/conversations/"
        }
    }

@app.post("/api/v1/conversations/")
def get_message(message: Query):
    logger.info(f"Processing query for conversation {message.phone_number}: {message.question}")
    cached_response = find_cached_vector_store(message.question)
    if cached_response is not None and cached_response.status_code != "1001":
        cached_response.phone_number = message.phone_number
        logger.info(f"Returning cached response for query: {message.question}")
        return cached_response
    output_response = process_query(get_vector_store(), message.phone_number, message.question)
    save_cached_vector_store(message.question, output_response)
    return output_response

@app.post("/api/v1/rag/load_documents/")
def load_documents():
    vector_store = create_vector_store(get_load_pdf('src/data/preguntas_frecuentes.pdf'))
    if vector_store is not None:
        return {
            'status': 'success',
            'message': 'Documents loaded successfully'
        }
    else:
        return {
            'status': 'error',
            'message': 'Failed to load documents'
        }

def get_load_pdf(pdf_path):
    # Unir el directorio base con la ruta relativa del PDF
    full_path = BASE_DIR / pdf_path
    return load_and_chunk(full_path)
