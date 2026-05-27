"""Inicialización de embeddings (bge-m3) y LLM (Ollama).

CRÍTICO: este módulo se ejecuta SIEMPRE en modo offline.
HF_HUB_OFFLINE=1 y TRANSFORMERS_OFFLINE=1 se establecen ANTES de
importar HuggingFace para que ni huggingface_hub ni transformers
intenten contactar https://huggingface.co.
"""
import os

from dotenv import load_dotenv

# Cargar .env primero por si el usuario tiene overrides explícitos
load_dotenv()

# Forzar modo offline si .env no lo desactivó explícitamente.
# Estas vars deben estar en os.environ ANTES de importar huggingface_hub/transformers.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', 'true')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import logging

import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)

# Archivos mínimos que un snapshot completo de bge-m3 debe tener para cargarse offline
_REQUIRED_FILES = ('config.json', 'tokenizer.json', 'sentence_bert_config.json')
_WEIGHT_FILES = ('pytorch_model.bin', 'model.safetensors')

# Singleton CPU — usado para queries (1 embedding por llamada, ~80 ms)
_cpu_embedding_model = None


def _snapshot_is_complete(snap_path: str) -> bool:
    """Un snapshot es usable si tiene config + tokenizer + al menos un fichero de pesos."""
    if not all(os.path.exists(os.path.join(snap_path, f)) for f in _REQUIRED_FILES):
        return False
    return any(os.path.exists(os.path.join(snap_path, w)) for w in _WEIGHT_FILES)


def _find_bge_m3_local_path() -> str:
    """Localiza un snapshot COMPLETO de bge-m3 en caché local. Sin red.

    Orden de búsqueda:
    1. BGE_M3_LOCAL_PATH (override explícito vía .env)
    2. HF_HOME/hub/models--BAAI--bge-m3/snapshots/<hash>/
    3. ~/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/<hash>/

    Returns: ruta absoluta al snapshot completo.
    Raises: FileNotFoundError si no se encuentra ningún snapshot usable.
    """
    candidates = []

    override = os.getenv('BGE_M3_LOCAL_PATH')
    if override:
        candidates.append(override)

    hf_home = os.getenv('HF_HOME')
    cache_roots = []
    if hf_home:
        cache_roots.append(os.path.join(hf_home, 'hub'))
    cache_roots.append(os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub'))

    for root in cache_roots:
        snapshots_dir = os.path.join(root, 'models--BAAI--bge-m3', 'snapshots')
        if not os.path.isdir(snapshots_dir):
            continue
        try:
            snaps = os.listdir(snapshots_dir)
        except OSError:
            continue
        # Más reciente primero por mtime
        snaps_sorted = sorted(
            (os.path.join(snapshots_dir, s) for s in snaps),
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        candidates.extend(snaps_sorted)

    for path in candidates:
        if path and os.path.isdir(path) and _snapshot_is_complete(path):
            return path

    raise FileNotFoundError(
        "bge-m3 no encontrado en caché local. El proyecto corre en modo offline.\n"
        "Soluciones:\n"
        "  1) Pre-descarga el modelo con red activa: "
        "huggingface-cli download BAAI/bge-m3\n"
        "  2) Copia un snapshot completo y configura BGE_M3_LOCAL_PATH en .env\n"
        f"Rutas inspeccionadas: {[os.path.join(r, 'models--BAAI--bge-m3', 'snapshots') for r in cache_roots]}"
    )


def _build_embedding(device: str):
    """Construye una instancia de HuggingFaceEmbeddings en el device especificado.

    Carga SIEMPRE desde caché local (sin red). Si no hay snapshot completo,
    levanta FileNotFoundError con instrucciones claras.
    """
    batch_size = 64 if device == 'cuda' else 32
    local_path = _find_bge_m3_local_path()
    emb = HuggingFaceEmbeddings(
        model_name=local_path,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True, 'batch_size': batch_size},
    )
    logger.info(f"bge-m3 cargado en {device} desde {local_path} (batch_size={batch_size})")
    return emb


def get_model_embedding(device: str = 'cpu'):
    """Retorna el modelo de embeddings bge-m3.

    device='cpu' (default): singleton compartido para queries.
                            Rápido para 1 embedding, siempre disponible.
    device='cuda': instancia NUEVA cada llamada — usar dentro de
                   gpu_ingestion_session() para ingestión batch
                   (~25-50x más rápida que CPU).
    """
    if device == 'cuda':
        if not torch.cuda.is_available():
            logger.warning("Se pidió device='cuda' pero torch.cuda no está disponible. Usando CPU.")
            device = 'cpu'
        else:
            return _build_embedding('cuda')

    global _cpu_embedding_model
    if _cpu_embedding_model is None:
        _cpu_embedding_model = _build_embedding('cpu')
    return _cpu_embedding_model


def get_ollama_llm():
    """LLM con format='json' para queries no-streaming.

    keep_alive=300: libera VRAM después de 5 min de inactividad.
                    Da margen para que bge-m3 use GPU si se necesita.
    """
    model_name = os.getenv('OLLAMA_MODEL', 'gemma3:12b')
    return ChatOllama(
        model=model_name,
        temperature=0.1,
        format="json",
        num_predict=1024,
        num_ctx=4096,
        keep_alive=300,
    )


def get_ollama_llm_streaming():
    """LLM sin format='json' para streaming token a token via astream()."""
    model_name = os.getenv('OLLAMA_MODEL', 'gemma3:12b')
    return ChatOllama(
        model=model_name,
        temperature=0.1,
        num_predict=1024,
        num_ctx=4096,
        keep_alive=300,
    )
