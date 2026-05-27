import os

from dotenv import load_dotenv

# .env puede overridear si quieres permitir descargas; por defecto: offline total.
# Debe estar ANTES de cualquier import que cargue huggingface_hub/transformers.
load_dotenv()
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import logging
import pathlib
import shutil
from typing import List

from src.rag.retrieval import process_query, stream_query
from src.base_models.Query import Query
from src.rag.ingestion import process_documents
from src.rag.vector_store.vectorstore import get_vector_store, create_vector_store, find_cached_vector_store, \
    save_cached_vector_store, warm_cache, clear_all_cache
import json as json_module

from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

# Check if API key is available
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")

if not os.getenv("LANGSMITH_API_KEY"):
    raise ValueError("LANGSMITH_API_KEY environment variable is not set. Please set it in the .env file.")

app = FastAPI(title="RAG Service with Gemini",
              description="A RAG service using Google's Gemini model for embeddings and text generation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger(__name__)
BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_LOCAL_DIR = BASE_DIR / "data_local"

# Estado global de indexación — se actualiza desde el background task
_indexing_state: dict = {
    "status": "idle",   # idle | processing | done | error
    "files": [],
    "message": "",
}

@app.on_event("startup")
async def startup_event():
    warm_cache()
    logger.info("RAG application started. Cache warmed from persistent store.")

@app.get("/api/v1/rag/indexing_status/")
def get_indexing_status():
    return _indexing_state

def _init_background_task(file_paths: list, filenames: list):
    global _indexing_state
    _indexing_state = {
        "status": "processing",
        "files": filenames,
        "message": f"Generando embeddings para {len(filenames)} documento(s)...",
    }
    logger.info(f"Starting background task to process {len(file_paths)} document(s)...")
    try:
        process_documents(file_paths=file_paths)
        _indexing_state = {
            "status": "done",
            "files": filenames,
            "message": f"{len(filenames)} documento(s) indexado(s) correctamente.",
        }
        logger.info("Background task completed: Documents loaded successfully.")
    except Exception as e:
        _indexing_state = {
            "status": "error",
            "files": filenames,
            "message": f"Error al generar embeddings: {str(e)}",
        }
        logger.error(f"Background task failed: {str(e)}")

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
    logger.info(f"Processing query for conversation {message.session_id}: {message.question}")
    cached_response = find_cached_vector_store(message.question)
    if cached_response is not None and cached_response.status_code != "1001":
        cached_response.session_id = message.session_id
        logger.info(f"Returning cached response for query: {message.question}")
        return cached_response
    effective_history = message.conversation_history or message.history
    output_response = await process_query(
        get_vector_store(message.source), message.session_id, message.question, effective_history
    )
    save_cached_vector_store(message.question, output_response, message.source)
    return output_response

@app.post("/api/v1/conversations/stream/")
async def stream_message(message: Query):
    async def generate():
        # Cache hit: devolver respuesta cacheada como chunk único
        cached_response = find_cached_vector_store(message.question)
        if cached_response is not None and cached_response.status_code != "1001":
            cached_response.session_id = message.session_id
            yield f"data: {json_module.dumps({'type': 'chunk', 'content': cached_response.response})}\n\n"
            yield f"data: {json_module.dumps({'type': 'done', 'status_code': cached_response.status_code, 'full_response': cached_response.response})}\n\n"
            return

        full_response = ""
        status_code = "1001"

        effective_history = message.conversation_history or message.history
        async for event in stream_query(
            get_vector_store(message.source), message.session_id, message.question, effective_history
        ):
            if event['type'] == 'done':
                full_response = event.get('full_response', full_response)
                status_code = event['status_code']
            yield f"data: {json_module.dumps(event)}\n\n"

        # Guardar en caché después de completar el stream
        if full_response:
            from src.base_models.OutputResponse import OutputResponse as OR
            save_cached_vector_store(
                message.question,
                OR(session_id=message.session_id, query=message.question, response=full_response, status_code=status_code),
                message.source,
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/rag/documents/")
def list_documents():
    if not DATA_LOCAL_DIR.exists():
        return {"documents": []}
    pdfs = sorted(DATA_LOCAL_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "documents": [
            {"filename": p.name, "size": p.stat().st_size, "modified": p.stat().st_mtime}
            for p in pdfs
        ]
    }


@app.get("/api/v1/rag/documents/{filename}")
def get_document(filename: str):
    safe_name = pathlib.Path(filename).name
    file_path = DATA_LOCAL_DIR / safe_name
    if not file_path.exists() or file_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail=f"Documento no encontrado: {filename}")
    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'}
    )


@app.delete("/api/v1/rag/documents/{filename}")
def delete_document(filename: str):
    safe_name = pathlib.Path(filename).name
    file_path = DATA_LOCAL_DIR / safe_name
    if not file_path.exists() or file_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail=f"Documento no encontrado: {filename}")
    try:
        file_path.unlink()
        logger.info(f"Deleted document: {safe_name}")
        # Limpia el vector store para que no queden chunks del documento eliminado
        clear_all_cache("local")
        return {"status": "success", "message": f"Documento '{safe_name}' eliminado correctamente."}
    except Exception as e:
        logger.error(f"Error deleting document {safe_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Error al eliminar el documento: {str(e)}")


@app.delete("/api/v1/rag/clear_cache/")
def clear_cache(source: str = "local"):
    logger.info(f"Received request to clear cache for source: {source}")
    try:
        clear_all_cache(source)
        return {
            'status': 'success',
            'message': 'El cache de respuestas ha sido limpiado completamente (memoria y persistente).'
        }
    except Exception as e:
        logger.error(f"Error clearing cache: {str(e)}")
        return {
            'status': 'error',
            'message': f'Error al limpiar el cache: {str(e)}'
        }, 500

@app.post("/api/v1/rag/load_documents/")
async def load_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    if not files:
        raise HTTPException(status_code=400, detail="No se recibieron archivos.")

    DATA_LOCAL_DIR.mkdir(exist_ok=True)

    saved_paths = []
    saved_names = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Solo se permiten archivos PDF. Archivo recibido: {file.filename}"
            )
        dest_path = DATA_LOCAL_DIR / file.filename
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_paths.append(str(dest_path))
        saved_names.append(file.filename)
        logger.info(f"Saved uploaded file: {dest_path}")

    background_tasks.add_task(_init_background_task, saved_paths, saved_names)

    return {
        'status': 'processing',
        'files': saved_names,
        'message': f'{len(saved_names)} documento(s) guardado(s). La indexación ha comenzado en segundo plano.',
        'info': 'El proceso puede tardar varios minutos según el tamaño de los documentos.'
    }

