# Carga de PDF y chunking — usa pdfplumber para mejor extracción de tablas
import gc
import logging
import re
import time
import os
import glob
from concurrent.futures import ThreadPoolExecutor

import pdfplumber
import torch
from langchain.schema import Document

from src.rag.embeddings import get_model_embedding
from src.rag.gpu_manager import gpu_ingestion_session
from src.rag.text_splitter import get_text_splitter
from src.rag.text_cleaner import clean_page_text
from src.rag.vector_store.vectorstore import create_vector_store, create_vector_store_gpu

# Regex para detectar encabezados de sección numerados en documentos médicos
# Ejemplos: "54 | CAUSAS QUIRURGICAS", "55 | CAUSAS NO QUIRURGICAS", "H. MEDIAS PREOPERATORIAS"
_SECTION_HEADER_RE = re.compile(
    r'(?<!\n)\n('
    r'\d{2,}\s*\|'           # "54 |", "55 |", "56 |" ...
    r'|[A-Z]\.\s+[A-ZÁÉÍÓÚÑ]'  # "G. PISTAS", "H. MEDIAS", "I. RECOMENDACIONES"
    r')',
    re.MULTILINE
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_pdf_files_from_local():
    local_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data_local')
    if not os.path.exists(local_dir):
        logger.warning(f"Local directory {local_dir} does not exist.")
        return []

    pdf_files = glob.glob(os.path.join(local_dir, '*.pdf'))
    if not pdf_files:
        logger.warning(f"No PDF files found in {local_dir}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF files in local directory.")
    return pdf_files


def _extract_page_text_pdfplumber(page) -> str:
    """
    Extrae el texto de una página usando pdfplumber.
    Primero intenta extraer tablas como texto estructurado para preservar
    el contenido de celdas que PyPDFLoader pierde o desordena.
    """
    parts = []

    # 1. Extraer tablas como texto delimitado
    tables = page.extract_tables()
    table_bboxes = []
    for table in tables:
        rows = []
        for row in table:
            cells = [str(cell).strip() if cell else "" for cell in row]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                rows.append(row_text)
        if rows:
            parts.append("\n".join(rows))
        # Guardar bboxes de las tablas para no duplicar el texto
        for bbox in page.find_tables():
            table_bboxes.append(bbox.bbox)

    # 2. Extraer texto fuera de las tablas
    if table_bboxes:
        # Excluir las zonas de tabla del texto plano para evitar duplicados
        remaining = page.filter(
            lambda obj: not any(
                obj["x0"] >= bbox[0] and obj["top"] >= bbox[1] and
                obj["x1"] <= bbox[2] and obj["bottom"] <= bbox[3]
                for bbox in table_bboxes
            )
        )
        plain = remaining.extract_text() or ""
    else:
        plain = page.extract_text() or ""

    if plain.strip():
        parts.append(plain)

    return "\n\n".join(parts)


def _insert_section_breaks(text: str) -> str:
    """
    Inserta saltos de sección dobles antes de encabezados numerados y de letras
    para forzar que el text_splitter los trate como fronteras de chunk.
    Ejemplo: "54 | CAUSAS QUIRURGICAS" y "55 | CAUSAS NO QUIRURGICAS" quedan
    en chunks separados aunque estén en la misma página.
    """
    return _SECTION_HEADER_RE.sub(r'\n\n\n\1', text)


def load_and_chunk(pdf_path: str) -> list:
    """
    Carga un PDF con pdfplumber, preservando el contenido de tablas,
    limpia el texto, fuerza cortes en fronteras de sección y divide en chunks.
    """
    docs = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = _extract_page_text_pdfplumber(page)
                text = clean_page_text(text)
                text = _insert_section_breaks(text)
                if text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": pdf_path, "page": page_num}
                    ))
        logger.info(f"pdfplumber extracted {len(docs)} pages from {os.path.basename(pdf_path)}")
    except Exception as e:
        logger.error(f"pdfplumber failed for {pdf_path}: {e}. Falling back to PyPDFLoader.")
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(pdf_path)
        raw_docs = loader.load()
        for doc in raw_docs:
            doc.page_content = clean_page_text(doc.page_content)
            doc.page_content = _insert_section_breaks(doc.page_content)
        docs = [d for d in raw_docs if d.page_content.strip()]

    return get_text_splitter(documents=docs)


def process_documents(source: str = "local", file_paths: list = None):
    start_time = time.perf_counter()

    if file_paths:
        pdfs = [p for p in file_paths if os.path.exists(p)]
        if len(pdfs) < len(file_paths):
            missing = set(file_paths) - set(pdfs)
            logger.warning(f"Some files were not found and will be skipped: {missing}")
        logger.info(f"Processing {len(pdfs)} specific uploaded file(s).")
    else:
        pdfs = get_pdf_files_from_local()

    if not pdfs:
        logger.warning("No PDFs found to process.")
        return

    all_chunks = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        chunk_futures = {executor.submit(load_and_chunk, pdf): pdf for pdf in pdfs}
        for future, pdf_path in chunk_futures.items():
            try:
                chunks = future.result()
                all_chunks.extend(chunks)
                logger.info(f"  {os.path.basename(pdf_path)}: {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"Error processing {os.path.basename(pdf_path)}: {e}")

    if not all_chunks:
        logger.error("No chunks generated.")
        return

    # Híbrido GPU/CPU: descarga Ollama, usa bge-m3 en GPU para el batch,
    # libera VRAM y deja que Ollama recargue en la próxima query.
    with gpu_ingestion_session() as device:
        if device == 'cuda':
            gpu_embedding = None
            try:
                gpu_embedding = get_model_embedding('cuda')
                create_vector_store_gpu(all_chunks, source, gpu_embedding, file_paths=pdfs)
            except torch.cuda.OutOfMemoryError as oom:
                logger.warning(f"CUDA OOM durante ingestión: {oom}. Fallback a CPU.")
                if gpu_embedding is not None:
                    del gpu_embedding
                gc.collect()
                torch.cuda.empty_cache()
                create_vector_store(all_chunks, source, file_paths=pdfs)
            else:
                del gpu_embedding
        else:
            create_vector_store(all_chunks, source, file_paths=pdfs)

    end_time = time.perf_counter()
    logger.info(
        f"Ingestion completed in {end_time - start_time:.2f}s "
        f"(device={device}). {len(all_chunks)} chunks from {len(pdfs)} PDFs."
    )
