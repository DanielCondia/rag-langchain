import logging
import time
import os
import json
import re
import traceback

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from .embeddings import get_ollama_llm, get_ollama_llm_streaming
from .store.SingletonStore import SingletonStore

from ..base_models.OutputResponse import OutputResponse
from ..base_models.PromptResponse import PromptResponse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_rag_chain = None
_streaming_chain = None

# Retriever híbrido: se construye una vez al primer query y se reutiliza
_hybrid_retriever = None

# Formato de salida compacto (~40 tokens vs ~300 de PydanticOutputParser)
_FORMAT_HINT = (
    'FORMATO DE RESPUESTA OBLIGATORIO (JSON):\n'
    '{{"status_code": "1000", "response": "<tu respuesta aquí>"}}\n'
    'Si no hay información: {{"status_code": "1001", "response": "<explicación>"}}'
)


def build_rag_chain():
    llm = get_ollama_llm()
    output_parser = PydanticOutputParser(pydantic_object=PromptResponse)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""Eres un asistente médico experto del Hospital San Rafael.
                Tu propósito es responder consultas de salud basándote EXCLUSIVAMENTE en los documentos proporcionados.

                {_FORMAT_HINT}

                REGLAS:
                1. Si el "Contexto" contiene información útil -> status_code "1000" y respuesta detallada.
                2. Si el "Contexto" NO tiene la información -> status_code "1001" y explica que no dispones de esa información.
                3. NUNCA inventes datos fuera del contexto. NUNCA devuelvas el esquema JSON.
                4. Tono cordial y profesional.

                CONTEXTO:
                {{context}}
                """
            ),
            MessagesPlaceholder(variable_name="messages")
        ]
    )

    return prompt_template | llm | output_parser


def build_hybrid_retriever(vector_store, k: int = 5):
    """
    Construye un EnsembleRetriever combinando:
    - BM25 (40%): búsqueda por palabras exactas
    - ChromaDB semántico (60%): búsqueda por similitud de significado
    k=5 para cubrir secciones con contenido relevante en varias páginas.
    """
    all_data = vector_store.get()
    if not all_data["documents"]:
        logger.warning("Vector store vacío -- usando solo retriever semántico")
        return vector_store.as_retriever(search_kwargs={"k": k})

    from langchain.schema import Document as LCDocument
    docs_for_bm25 = [
        LCDocument(page_content=text, metadata=meta)
        for text, meta in zip(all_data["documents"], all_data["metadatas"])
    ]

    bm25 = BM25Retriever.from_documents(docs_for_bm25)
    bm25.k = k

    semantic = vector_store.as_retriever(search_kwargs={"k": k})

    ensemble = EnsembleRetriever(
        retrievers=[bm25, semantic],
        weights=[0.4, 0.6],
    )
    logger.info(f"Hybrid retriever built: BM25({k}) + Semantic({k}), weights=[0.4, 0.6]")
    return ensemble


def _expand_context_chunks(retrieved_docs, vector_store, max_next_page: int = 3):
    """
    Para cada chunk recuperado en la pagina N:
      1. Agrega TODOS los chunks hermanos de la misma pagina N (siblings),
         intercalados justo despues del chunk padre. Esto captura tablas y
         listas largas que el text_splitter dividio en multiples chunks.
      2. Agrega hasta max_next_page chunks de la pagina N+1 (continuacion).

    Los siblings se intercalan antes de los chunks menos relevantes,
    garantizando que entren dentro del limite de contexto (10 chunks).
    """
    from langchain.schema import Document as LCDocument

    result = []
    seen = set(d.page_content[:80] for d in retrieved_docs)
    seen_next_pages = set()

    for doc in retrieved_docs:
        result.append(doc)
        source = doc.metadata.get("source", "")
        page = doc.metadata.get("page")
        if page is None or not isinstance(page, int):
            continue

        # 1. Todos los chunks de la misma pagina (siblings)
        try:
            same_page = vector_store.get(
                where={"$and": [{"source": {"$eq": source}}, {"page": {"$eq": page}}]}
            )
            for text, meta in zip(same_page["documents"], same_page["metadatas"]):
                key = text[:80]
                if key not in seen:
                    seen.add(key)
                    result.append(LCDocument(page_content=text, metadata=meta))
        except Exception:
            pass

        # 2. Chunks de la pagina siguiente
        next_page = page + 1
        np_key = (source, next_page)
        if np_key in seen_next_pages:
            continue
        seen_next_pages.add(np_key)
        try:
            next_pg = vector_store.get(
                where={"$and": [{"source": {"$eq": source}}, {"page": {"$eq": next_page}}]}
            )
            for text, meta in zip(
                next_pg["documents"][:max_next_page],
                next_pg["metadatas"][:max_next_page]
            ):
                key = text[:80]
                if key not in seen:
                    seen.add(key)
                    result.append(LCDocument(page_content=text, metadata=meta))
        except Exception:
            pass

    return result


def _build_messages(session_history, query, history=None):
    """
    Construye la lista de mensajes para el LLM.
    Si el frontend provee historial, se usa como fuente de verdad (soporta
    recargas de pagina y seleccion de conversaciones antiguas).
    Sin historial, cae al SingletonStore en memoria (compatibilidad WhatsApp).
    """
    if history:
        msgs = []
        for msg in history:
            if msg.role == 'user':
                msgs.append(HumanMessage(content=msg.content))
            elif msg.role == 'assistant':
                msgs.append(AIMessage(content=msg.content))
        msgs.append(HumanMessage(content=query))
        return msgs
    return list(session_history.messages)[-10:] + [HumanMessage(content=query)]


async def process_query(vector_store, session_id, query, history=None):
    global _rag_chain, _hybrid_retriever
    start_time = time.perf_counter()
    try:
        singleton_store = SingletonStore()
        session_history = singleton_store.get_session_history(session_id)

        if _rag_chain is None:
            _rag_chain = build_rag_chain()

        if _hybrid_retriever is None:
            _hybrid_retriever = build_hybrid_retriever(vector_store, k=5)

        # --- Recuperacion hibrida + expansion de contexto ---
        t_search = time.perf_counter()
        docs = _hybrid_retriever.invoke(query)
        docs = _expand_context_chunks(docs, vector_store)
        logger.info(f"Hybrid retrieval + expansion: {time.perf_counter() - t_search:.2f}s -- {len(docs)} chunks candidatos")

        context_parts = []
        sources_info = []
        seen = set()
        for d in docs:
            if len(context_parts) >= 10:
                break
            key = d.page_content[:80]
            if key in seen:
                continue
            seen.add(key)
            name = os.path.basename(d.metadata.get("source", "Documento.pdf"))
            page = d.metadata.get("page", "?")
            if isinstance(page, int):
                page += 1
            context_parts.append(f"[Fuente: {name}, Pag: {page}]\n{d.page_content}")
            sources_info.append(f"{name} (Pag. {page})")

        context_text = "\n\n---\n\n".join(context_parts)
        unique_sources = sorted(set(sources_info))
        sources_footer = "\n\nReferencia: " + ", ".join(unique_sources) if unique_sources else ""

        # Mensajes de contexto: historial del frontend tiene prioridad
        messages = _build_messages(session_history, query, history)

        # --- Inferencia LLM ---
        t_llm = time.perf_counter()
        response = await _rag_chain.ainvoke({
            "messages": messages,
            "context": context_text,
        })
        logger.info(f"LLM inference: {time.perf_counter() - t_llm:.2f}s")

        session_history.add_user_message(query)

        if isinstance(response, PromptResponse):
            final_response_text = ""
            if isinstance(response.response, (list, dict)):
                try:
                    if isinstance(response.response, list):
                        lines = []
                        for item in response.response:
                            if isinstance(item, dict):
                                cause = item.get("cause", item.get("causa", ""))
                                desc = item.get("description", item.get("descripcion", ""))
                                lines.append(f"* *{cause}*: {desc}" if cause else f"* {json.dumps(item)}")
                            else:
                                lines.append(f"* {str(item)}")
                        final_response_text = "\n".join(lines)
                    else:
                        final_response_text = json.dumps(response.response, indent=2, ensure_ascii=False)
                except Exception:
                    final_response_text = str(response.response)
            else:
                final_response_text = str(response.response)

            final_response_text = re.sub(r"\(?Referencia:.*$", "", final_response_text, flags=re.MULTILINE | re.IGNORECASE).strip()
            final_response_text = re.sub(r"\(?Fuente:.*$", "", final_response_text, flags=re.MULTILINE | re.IGNORECASE).strip()

            if sources_footer:
                final_response_text += sources_footer

            session_history.add_ai_message(final_response_text)
            logger.info(f"Query total: {time.perf_counter() - start_time:.2f}s")
            return OutputResponse(
                session_id=session_id,
                query=query,
                response=final_response_text,
                status_code=response.status_code,
            )
        else:
            error_message = str(response) if response else "Respuesta Vacia"
            session_history.add_ai_message(f"Error: {error_message}")
            logger.info(f"Query total (non-PromptResponse): {time.perf_counter() - start_time:.2f}s")
            return OutputResponse(
                session_id=session_id,
                query=query,
                response=error_message,
                status_code="1001",
            )

    except Exception as e:
        logger.error(f"Error en query [{session_id}]: {str(e)} -- {time.perf_counter() - start_time:.2f}s")
        traceback.print_exc()

        try:
            singleton_store = SingletonStore()
            session_history = singleton_store.get_session_history(session_id)
            session_history.add_user_message(query)
            session_history.add_ai_message(f"Error: {str(e)}")
        except Exception:
            pass

        return OutputResponse(
            session_id=session_id,
            query=query,
            response=str(e),
            status_code="1001",
        )


def build_streaming_chain():
    llm = get_ollama_llm_streaming()
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            """Eres un asistente médico experto del Hospital San Rafael.
            Responde consultas de salud basándote EXCLUSIVAMENTE en los documentos del contexto.

            REGLAS OBLIGATORIAS:
            1. Si el contexto tiene información útil -> respuesta detallada y profesional.
            2. Si el contexto NO tiene la información -> explica que no dispones de esos datos.
            3. NUNCA generes datos fuera del contexto.
            4. Incluye referencias, fuentes o citas al final de tu respuesta únicamente si hace parte del knowlegde corpus.
            5. Tono cordial y profesional.

            CONTEXTO:
            {context}
            """
        ),
        MessagesPlaceholder(variable_name="messages")
    ])
    return prompt_template | llm


async def stream_query(vector_store, session_id: str, query: str, history=None):
    """
    Async generator para streaming SSE.
    Yields dicts:
      {"type": "chunk", "content": str}
      {"type": "done", "status_code": str, "full_response": str}
      {"type": "error", "content": str}
    """
    global _streaming_chain, _hybrid_retriever
    start_time = time.perf_counter()

    try:
        singleton_store = SingletonStore()
        session_history = singleton_store.get_session_history(session_id)

        if _streaming_chain is None:
            _streaming_chain = build_streaming_chain()

        if _hybrid_retriever is None:
            _hybrid_retriever = build_hybrid_retriever(vector_store, k=5)

        # --- Recuperacion hibrida + expansion de contexto ---
        t_search = time.perf_counter()
        docs = _hybrid_retriever.invoke(query)
        docs = _expand_context_chunks(docs, vector_store)
        logger.info(f"[stream] Hybrid retrieval + expansion: {time.perf_counter() - t_search:.2f}s -- {len(docs)} chunks candidatos")

        context_parts = []
        sources_info = []
        seen = set()
        for d in docs:
            if len(context_parts) >= 10:
                break
            key = d.page_content[:80]
            if key in seen:
                continue
            seen.add(key)
            name = os.path.basename(d.metadata.get("source", "Documento.pdf"))
            page = d.metadata.get("page", "?")
            if isinstance(page, int):
                page += 1
            context_parts.append(f"[Fuente: {name}, Pag: {page}]\n{d.page_content}")
            sources_info.append(f"{name} (Pag. {page})")

        context_text = "\n\n---\n\n".join(context_parts)
        unique_sources = sorted(set(sources_info))
        sources_footer = "\n\nReferencia: " + ", ".join(unique_sources) if unique_sources else ""

        # Mensajes de contexto: historial del frontend tiene prioridad
        messages = _build_messages(session_history, query, history)

        # Stream LLM tokens
        t_llm = time.perf_counter()
        full_response = ""
        async for chunk in _streaming_chain.astream({"messages": messages, "context": context_text}):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                full_response += token
                yield {"type": "chunk", "content": token}

        logger.info(f"[stream] LLM streaming: {time.perf_counter() - t_llm:.2f}s")

        # Limpiar referencias que el LLM pudiera haber generado
        clean_response = re.sub(r"\n?\(?Referencia:.*$", "", full_response, flags=re.MULTILINE | re.IGNORECASE).strip()
        clean_response = re.sub(r"\n?\(?Fuente:.*$", "", clean_response, flags=re.MULTILINE | re.IGNORECASE).strip()

        # Enviar el pie de fuentes como chunk final
        if sources_footer:
            yield {"type": "chunk", "content": sources_footer}
            clean_response += sources_footer

        session_history.add_user_message(query)
        session_history.add_ai_message(clean_response)

        status_code = "1000" if docs else "1001"
        logger.info(f"[stream] Query total: {time.perf_counter() - start_time:.2f}s")
        yield {"type": "done", "status_code": status_code, "full_response": clean_response}

    except Exception as e:
        logger.error(f"[stream] Error en query [{session_id}]: {str(e)}")
        traceback.print_exc()
        yield {"type": "error", "content": str(e)}
