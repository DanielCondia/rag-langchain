# RAG Service — Hospital San Rafael

Servicio FastAPI que implementa un sistema de Recuperación Aumentada de Generación (RAG) para el Hospital San Rafael. Responde consultas clínicas basándose exclusivamente en los documentos PDF indexados.

## Stack tecnológico

| Componente | Detalle |
|---|---|
| Framework | FastAPI + Uvicorn |
| LLM | `gemma3:12b` via Ollama (GPU) |
| Embeddings | `BAAI/bge-m3` via HuggingFace (CPU) |
| Vector store | ChromaDB |
| Retrieval | EnsembleRetriever: BM25 (40%) + semántico (60%), k=3 |
| PDF loader | pdfplumber + PyPDFLoader (fallback) |
| Chunking | RecursiveCharacterTextSplitter — chunk_size=1200, overlap=250 |

## Requisitos previos

- Python 3.11
- [Ollama](https://ollama.com/) instalado y corriendo con el modelo descargado:
  ```bash
  ollama pull gemma3:12b
  ```

## Instalación

```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno (Windows)
.venv\Scripts\activate
# Activar entorno (Linux/macOS)
source .venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

> **Alternativa con `uv`** (más rápido):
> ```bash
> uv venv --python 3.11 .venv
> uv pip install -r requirements.txt
> ```

## Variables de entorno

Crea un archivo `.env` en la raíz del proyecto:

```env
GOOGLE_API_KEY=...              # Para langchain-google-genai (requerido al arrancar)
LANGSMITH_API_KEY=...           # Para trazabilidad LangSmith (requerido al arrancar)
OLLAMA_MODEL=gemma3:12b         # Modelo LLM. Cambiar para usar otro modelo Ollama.
HUGGINGFACEHUB_API_TOKEN=...    # Token HuggingFace (para bge-m3 si no está en caché local)

# Solo en producción (AWS)
EFS_MOUNT_PATH=/mnt/efs
AWS_DEFAULT_REGION=...
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
S3_BUCKET_NAME=...
```

## Iniciar el servidor

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

El servicio estará disponible en `http://localhost:8000`.

Con hot-reload para desarrollo:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/api/v1/conversations/` | Envía una consulta al sistema RAG |
| `GET` | `/api/v1/rag/documents/` | Lista los PDFs indexados |
| `GET` | `/api/v1/rag/documents/{filename}` | Descarga/visualiza un PDF |
| `DELETE` | `/api/v1/rag/documents/{filename}` | Elimina un PDF y limpia su índice |
| `POST` | `/api/v1/rag/load_documents/` | Sube e indexa PDFs (multipart) |
| `GET` | `/api/v1/rag/indexing_status/` | Estado del proceso de indexación en background |
| `DELETE` | `/api/v1/rag/clear_cache/` | Limpia caché de respuestas (memoria + ChromaDB) |

### Ejemplo de consulta

```bash
curl -X POST http://localhost:8000/api/v1/conversations/ \
  -H "Content-Type: application/json" \
  -d '{
    "question": "¿Cuál es el protocolo para manejo de dolor postoperatorio?",
    "phone_number": "573001234567",
    "source": "local"
  }'
```

Respuesta:
```json
{
  "phone_number": "573001234567",
  "query": "¿Cuál es el protocolo para manejo de dolor postoperatorio?",
  "response": "...\n\nReferencia: protocolo_dolor.pdf (Pág. 4)",
  "status_code": "1000"
}
```

`status_code: "1000"` — respondido con información del contexto.  
`status_code: "1001"` — no hay información disponible en los documentos.

## Documentos

Coloca los PDFs en `data_local/` o súbelos vía el endpoint `POST /api/v1/rag/load_documents/`. La indexación ocurre en background; consulta el estado en `/api/v1/rag/indexing_status/`.

## Ejecución con Docker

```bash
# Construir imagen
docker build -t service-rag .

# Ejecutar (requiere Ollama accesible desde el contenedor)
docker run --env-file .env -p 8000:8000 service-rag
```

## Contribuir

1. Haz un fork del repositorio
2. Crea una rama para tu feature (`git checkout -b feature/nombre-feature`)
3. Haz commit de tus cambios (`git commit -m 'Descripción del cambio'`)
4. Haz push a la rama (`git push origin feature/nombre-feature`)
5. Abre un Pull Request
