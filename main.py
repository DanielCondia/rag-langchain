import logging
import os
import pathlib

from src.rag.retrieval import process_query
from src.base_models.Query import Query
from src.rag.ingestion import process_documents
from src.rag.vector_store.vectorstore import get_vector_store, create_vector_store, find_cached_vector_store, \
    save_cached_vector_store, warm_cache
from fastapi import FastAPI, BackgroundTasks
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if API key is available
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")

if not os.getenv("LANGSMITH_API_KEY"):
    raise ValueError("LANGSMITH_API_KEY environment variable is not set. Please set it in the .env file.")

app = FastAPI(title="RAG Service with Gemini", 
              description="A RAG service using Google's Gemini model for embeddings and text generation")


logger = logging.getLogger(__name__)
# Obtener la ruta del directorio base del proyecto
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

@app.on_event("startup")
async def startup_event():
    warm_cache()
    logger.info("RAG application started. Cache warmed from persistent store.")

def _init_background_task(source: str = "local"):
    logger.info("Starting background task to load documents...")
    process_documents(source)
    logger.info("Background task completed: Documents loaded successfully.")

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
async def get_message(message: Query):
    logger.info(f"Processing query for conversation {message.phone_number}: {message.question}")
    cached_response = find_cached_vector_store(message.question)
    if cached_response is not None and cached_response.status_code != "1001":
        cached_response.phone_number = message.phone_number
        logger.info(f"Returning cached response for query: {message.question}")
        return cached_response
    output_response = await process_query(get_vector_store(message.source), message.phone_number, message.question)
    save_cached_vector_store(message.question, output_response, message.source)
    return output_response

@app.post("/api/v1/rag/load_documents/")
def load_documents(background_tasks: BackgroundTasks, source: str = "local"):
    logger.info("Received request to load documents. Starting background task.")
    background_tasks.add_task(_init_background_task, source)

    return {
        'status': 'processing',
        'message': 'La carga de documentos ha comenzado y se está ejecutando en segundo plano.',
        'info': 'El proceso puede tardar varios minutos. No se requiere esperar la respuesta del servidor.'
    }
