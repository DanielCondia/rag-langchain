# RAG Service with Google Gemini

Servicio encargado de contener la lógica y la conexión con los LLMs encargados de generar la respuesta con los datos de la Universidad.

Este servicio implementa un sistema de Recuperación Aumentada de Generación (RAG) utilizando el modelo Gemini de Google para embeddings y generación de texto.

## Arquitectura

El sistema RAG consta de los siguientes componentes:

1. **Ingestion**: Carga documentos PDF y los divide en fragmentos manejables.
2. **Embeddings**: Utiliza el modelo Gemini para convertir texto en vectores.
3. **Vector Store**: Almacena los vectores en ChromaDB para búsqueda eficiente.
4. **Retrieval**: Recupera documentos relevantes basados en consultas.
5. **API**: Proporciona endpoints para interactuar con el sistema.

## Requisitos

- Python 3.8+
- API Key de Google (para acceder a Gemini)
- Dependencias listadas en `requirements.txt`

## Configuración

1. Clona el repositorio:
   ```
   git clone <repository-url>
   cd service-rag
   ```

2. Instala las dependencias:
   ```
   pip install -r requirements.txt
   ```

3. Crea un archivo `.env` en la raíz del proyecto con tu API key de Google:
   ```
   GOOGLE_API_KEY=tu_api_key_aquí
   ```

## Uso

### Ejecutar el servicio

```
cd src
python app.py
```

El servicio estará disponible en `http://localhost:8000`.

### Probar el sistema RAG

Puedes probar el sistema RAG completo ejecutando:

```
python test_rag.py
```

Este script verifica que todos los componentes del sistema RAG funcionen correctamente.

### API Endpoints

- `GET /`: Información básica sobre el servicio
- `POST /api/v1/rag/`: Envía una consulta al sistema RAG
  ```json
  {
    "question": "¿Cuáles son los horarios de atención?",
    "conversation_id": "optional-conversation-id"
  }
  ```
- `GET /api/v1/conversations/`: Lista todas las conversaciones
- `GET /api/v1/conversations/{conversation_id}`: Obtiene una conversación específica

## Persistencia

El sistema utiliza ChromaDB para persistir los embeddings de documentos. Los datos se almacenan en el directorio `chroma_db` en la raíz del proyecto. Las conversaciones se mantienen en memoria durante la ejecución del servicio.

## Componentes Principales

### Embeddings (src/rag/embeddings.py)

Este módulo proporciona funciones para obtener embeddings y el modelo de lenguaje Gemini:

- `get_gemini_embeddings()`: Devuelve un modelo de embeddings Gemini para almacenamiento vectorial.
- `get_gemini_llm()`: Devuelve un modelo de lenguaje Gemini para generación de texto.

### Vector Store (src/rag/vectorstore.py)

Este módulo gestiona el almacenamiento y recuperación de vectores:

- `create_vector_store()`: Crea un almacén de vectores a partir de documentos.
- `get_vector_store()`: Carga un almacén de vectores existente.

### Ingestion (src/rag/ingestion.py)

Este módulo maneja la carga y fragmentación de documentos:

- `load_and_chunk()`: Carga un PDF y lo divide en fragmentos.

### Retrieval (src/rag/retrieval.py)

Este módulo construye la cadena RAG para responder consultas:

- `build_rag_chain()`: Construye una cadena RAG utilizando el modelo Gemini y un recuperador de almacén de vectores.

## Ejemplo de Uso

```python
from dotenv import load_dotenv

load_dotenv()

from src.rag.ingestion import load_and_chunk
from src.rag.vector_store.vectorstore import create_vector_store
from src.rag.retrieval import build_rag_chain

# Cargar documentos
docs = load_and_chunk('src/data/preguntas_frecuentes.pdf')

# Crear almacén de vectores
vector_store = create_vector_store(docs)

# Construir cadena RAG
qa_chain = build_rag_chain(vector_store)

# Hacer una consulta
result = qa_chain.run("¿Cuáles son los horarios de atención?")
print(result)
```

## Contribuir

1. Haz un fork del repositorio
2. Crea una rama para tu característica (`git checkout -b feature/amazing-feature`)
3. Haz commit de tus cambios (`git commit -m 'Add some amazing feature'`)
4. Haz push a la rama (`git push origin feature/amazing-feature`)
5. Abre un Pull Request
