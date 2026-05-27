"""Coordinación de VRAM entre Ollama (LLM) y bge-m3 (embeddings).

En GPUs con poco VRAM (~8 GB), el LLM y el modelo de embeddings no caben
simultáneamente. Este módulo libera VRAM del LLM durante ingestión batch
para que bge-m3 pueda usar la GPU, y la libera al terminar para que Ollama
recargue en la siguiente query.
"""
import gc
import logging
import os
from contextlib import contextmanager

import requests
import torch

logger = logging.getLogger(__name__)

OLLAMA_BASE = os.getenv('OLLAMA_BASE', 'http://localhost:11434')


def _is_ollama_loaded(model_name: str) -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/ps", timeout=5)
        if r.status_code != 200:
            return False
        loaded = r.json().get('models', [])
        return any(
            m.get('name') == model_name or m.get('model') == model_name
            for m in loaded
        )
    except Exception:
        return False


def _unload_ollama_model(model_name: str) -> bool:
    """keep_alive=0 hace que Ollama descargue el modelo de VRAM tras la request."""
    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": model_name, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=30,
        )
        return r.status_code == 200
    except Exception as e:
        logger.warning(f"Falló la descarga de {model_name} en Ollama: {e}")
        return False


@contextmanager
def gpu_ingestion_session():
    """Context manager para ingestión batch con embeddings en GPU.

    Al entrar: si hay CUDA y Ollama tiene el LLM cargado, lo descarga
               para liberar ~5 GB de VRAM.
    Al salir:  libera la memoria de PyTorch. Ollama recarga el LLM
               automáticamente en la próxima query (~5-10 s warmup).

    Yields: 'cuda' si la GPU está disponible, 'cpu' como fallback.
    """
    if not torch.cuda.is_available():
        logger.info("CUDA no disponible — ingestión continuará en CPU.")
        yield 'cpu'
        return

    model_name = os.getenv('OLLAMA_MODEL', 'gemma3:12b')
    if _is_ollama_loaded(model_name):
        logger.info(f"Descargando Ollama {model_name} de VRAM para ingestión GPU…")
        _unload_ollama_model(model_name)

    try:
        yield 'cuda'
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("VRAM liberada tras ingestión. Ollama recargará en la próxima query.")
