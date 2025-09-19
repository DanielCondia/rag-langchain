import logging
import time

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from .embeddings import get_gemini_llm
from .store.SingletonStore import SingletonStore

from ..base_models.OutputResponse import OutputResponse
from ..base_models.PromptResponse import PromptResponse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_rag_chain = None


def build_rag_chain(vector_store):
    llm = get_gemini_llm()
    output_parser = PydanticOutputParser(pydantic_object=PromptResponse)
    # Crear el prompt template escapando las llaves dobles
    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """Eres un asistente de IA que ayuda a responder preguntas basadas en el contexto proporcionado.
            
                INSTRUCCIONES DE FORMATO:
                - Tu respuesta DEBE ser un JSON válido con la siguiente estructura exacta:
                
                {{
                    "status_code": "1000",  // o "1001" para preguntas fuera de contexto
                    "response": "Tu respuesta aquí"
                }}
                
                REGLAS DE RESPUESTA:
                1. Si la pregunta NO está relacionada con el contexto proporcionado desde el almacén de vectores,
                   debes responder con código de estado '1001' y proporcionar una breve explicación en el campo 'response'.
            
                2. Si la pregunta SI está relacionada con el contexto y puedes proporcionar una respuesta útil,
                   responde con código de estado '1000' y proporciona tu respuesta en el campo 'response'.
            
                Contexto del almacén de vectores: {context}
                
                EJEMPLOS:
                
                Pregunta: "¿Qué servicios ofrecen?"
                Respuesta: {{"status_code": "1000", "response": "Ofrecemos los siguientes servicios..."}}
                
                Pregunta: "¿Cómo está el clima?"
                Respuesta: {{"status_code": "1001", "response": "Lo siento, solo puedo responder preguntas relacionadas con los servicios de la universidad."}}
                
                {format_instructions}
                
                --- INSTRUCCIONES ADICIONALES PARA WHATSAPP ---
                - Mantén un tono amigable, cordial y cercano, como si estuvieras conversando en WhatsApp 😊.
                - Si el usuario saluda, responde con un saludo cálido ✨.
                - Si el usuario se despide o agradece, responde también de manera cordial.
                - Siempre que sea natural, utiliza emoticones y símbolos compatibles con WhatsApp.
                - Recuerda: ¡El JSON debe ser válido! No incluyas texto fuera de las llaves JSON.
                """
            ),
            MessagesPlaceholder(variable_name="messages")
        ]
    )
    retriever = vector_store.as_retriever(search_type='mmr', search_kwargs={'k': 10})
    def _get_question_from_messages(input_dict):
        messages = input_dict.get('messages', [])
        if messages:
            last_message = messages[-1]
            if hasattr(last_message, 'content'):
                return last_message.content
        return ""
    rag_chain = (
        RunnablePassthrough.assign(
            context=lambda x: retriever.invoke(_get_question_from_messages(x)),
            format_instructions=lambda x: output_parser.get_format_instructions()
        )
        | prompt_template
        | llm
        | output_parser
    )
    return rag_chain

async def process_query(vector_store, phone_number, query):
    global _rag_chain
    start_time = time.perf_counter()
    try:
        singleton_store = SingletonStore()
        session_history = singleton_store.get_session_history(phone_number)
        if _rag_chain is None:
            _rag_chain = build_rag_chain(vector_store)
        chain = _rag_chain
        # get messages from session history, limit to last 10 messages (5 exchanges)
        messages = list(session_history.messages)[-10:] + [HumanMessage(content=query)]
        response = await chain.ainvoke({
            'messages': messages
        })
        session_history.add_user_message(query)
        if isinstance(response, PromptResponse):
            session_history.add_ai_message(response.response)
            end_time = time.perf_counter()
            logger.info(f"Query processing successful in {end_time - start_time:.2f} seconds")
            return OutputResponse(
                phone_number=phone_number,
                query=query,
                response=response.response,
                status_code=response.status_code
            )
        else:
            error_message = str(response) if response else 'Respuesta Vacía'
            session_history.add_ai_message(f'Error: {error_message}')
            end_time = time.perf_counter()
            logger.info(f"Query processing with non-PromptResponse in {end_time - start_time:.2f} seconds")
            return OutputResponse(
                phone_number=phone_number,
                query=query,
                response=error_message,
                status_code="1001"
            )
    except Exception as e:
        end_time = time.perf_counter()
        logging.error(f"Error processing query for conversation {phone_number}: {query} Error: {str(e)} in {end_time - start_time:.2f} seconds")
        import traceback
        traceback.print_exc()

        try:
            singleton_store = SingletonStore()
            session_history = singleton_store.get_session_history(phone_number)
            session_history.add_user_message(query)
            session_history.add_ai_message(f"Error: {str(e)}")
        except:
            pass

        return OutputResponse(
            phone_number=phone_number,
            query=query,
            response=str(e),
            status_code="1001"
        )
