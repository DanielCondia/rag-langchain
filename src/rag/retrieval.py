import logging

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from .embeddings import get_gemini_llm
from .store.SingletonStore import SingletonStore

from ..base_models.OutputResponse import OutputResponse
from ..base_models.PromptResponse import PromptResponse

logger = logging.getLogger(__name__)

def build_rag_chain(vector_store):
    llm = get_gemini_llm()
    output_parser = PydanticOutputParser(pydantic_object=PromptResponse)
    # Crear el prompt template escapando las llaves dobles
    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """Eres un asistente de IA que ayuda a responder preguntas basadas en el contexto proporcionado.

                1. Si la pregunta NO está relacionada con el contexto proporcionado desde el almacén de vectores,
                debes responder con código de estado '1001' y proporcionar una breve explicación en el campo de respuesta.

                2. Si la pregunta SI está relacionada con el contexto y puedes proporcionar una respuesta útil,
                respondes con código de estado '1000' y proporcionas tu respuesta en el campo de respuesta.

                Contexto del almacén de vectores: {context}

                {format_instructions}

                Recuerda: Utiliza código de estado '1001' para preguntas irrelevantes y '1000' para preguntas relevantes."""
            ),
            MessagesPlaceholder(variable_name="messages")
        ]
    )
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 5})
    def get_question_from_messages(input_dict):
        messages = input_dict.get('messages', [])
        if messages:
            last_message = messages[-1]
            if hasattr(last_message, 'content'):
                return last_message.content
        return ""
    rag_chain = (
        RunnablePassthrough.assign(
            context=lambda x: retriever.invoke(get_question_from_messages(x)),
            format_instructions=lambda x: output_parser.get_format_instructions()
        )
        | prompt_template
        | llm
        | output_parser
    )
    return rag_chain

def process_query(vector_store, phone_number, query):
    try:
        singleton_store = SingletonStore()
        session_history = singleton_store.get_session_history(phone_number)
        chain = build_rag_chain(vector_store)
        # get messages from session history
        messages = list(session_history.messages) + [HumanMessage(content=query)]
        response = chain.invoke({
            'messages': messages
        })
        session_history.add_user_message(query)
        if isinstance(response, PromptResponse):
            session_history.add_ai_message(response.response)
            return OutputResponse(
                phone_number=phone_number,
                query=query,
                response=response.response,
                status_code=response.status_code
            )
        else:
            error_message = str(response) if response else 'Respuesta Vacía'
            session_history.add_ai_message(f'Error: {error_message}')
            return OutputResponse(
                phone_number=phone_number,
                query=query,
                response=error_message,
                status_code="1001"
            )
    except Exception as e:
        logging.error(f"Error processing query for conversation {phone_number}: {query} Error: {str(e)}")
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
