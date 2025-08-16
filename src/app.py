import logging
import os
import sys
import pathlib

from multiprocessing import freeze_support, set_start_method
from src.rag.retrieval import build_rag_chain
from src.base_models.Query import Query
from src.rag.ingestion import load_and_chunk
from src.rag.vector_store.vectorstore import get_vector_store, create_vector_store, find_cached_vector_store, \
    save_cached_vector_store
from fastapi import FastAPI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if API key is available
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")

if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    raise ValueError("HUGGINGFACEHUB_API_TOKEN environment variable is not set. Please set it in the .env file.")

if not os.getenv("LANGSMITH_API_KEY"):
    raise ValueError("LANGSMITH_API_KEY environment variable is not set. Please set it in the .env file.")

app = FastAPI(title="RAG Service with Gemini", 
              description="A RAG service using Google's Gemini model for embeddings and text generation")


logger = logging.getLogger(__name__)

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
    response_cache = find_cached_vector_store(message.question)
    print(response_cache)
    if response_cache is not None:
        return {
            'phone_number': message.phone_number,
            'query': message.question,
            'response': response_cache
        }
    chain = build_rag_chain(get_vector_store())
    result = chain.invoke(message.question)
    save_cached_vector_store(message.question, result.content)
    return {
        'phone_number': message.phone_number,
        'query': message.question,
        'response': result.content
    }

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

# Obtener la ruta del directorio base del proyecto
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

def get_load_pdf(pdf_path):
    # Unir el directorio base con la ruta relativa del PDF
    full_path = BASE_DIR / pdf_path
    return load_and_chunk(full_path)
