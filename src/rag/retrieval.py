from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from .embeddings import get_gemini_llm

from ..base_models.OutputResponse import OutputResponse
from ..base_models.PromptResponse import PromptResponse


def build_rag_chain(vector_store):
    llm = get_gemini_llm()
    output_parser = PydanticOutputParser(pydantic_object=PromptResponse)
    # Crear el prompt template escapando las llaves dobles
    prompt_template = ChatPromptTemplate.from_template(
        """Somos un asistente de IA que ayuda a responder preguntas basadas en el contexto proporcionado.
        
        1. Si la pregunta NO está relacionada con el contexto proporcionado desde el almacén de vectores,
        debes responder con código de estado '1001' y proporcionar una breve explicación en el campo de respuesta.
        
        2. Si la pregunta SI está relacionada con el contexto y puedes proporcionar una respuesta útil,
        respondes con código de estado '1000' y proporcionas tu respuesta en el campo de respuesta.
        
        Contexto del almacén de vectores: {context}
    
        Pregunta: {question}
    
        Debes responder en el siguiente formato JSON:
        {format_instructions}
        
        Recuerda: Utiliza código de estado '1001' para preguntas irrelevantes y '1000' para preguntas relevantes."""
    )
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 5})
    return (
        {
            'context': retriever,
            'question': RunnablePassthrough(),
            'format_instructions': RunnableLambda(lambda x: output_parser.get_format_instructions())
        }
        | prompt_template
        | llm
        | output_parser
    )

def process_query(vector_store, phone_number, query):
    try:
        chain = build_rag_chain(vector_store)
        result = chain.invoke(query)
        if isinstance(result, PromptResponse):
            result = OutputResponse(
                phone_number=phone_number,
                query=query,
                response=result.response,
                status_code=result.status_code
            )
            return result

        return OutputResponse(
            phone_number=phone_number,
            query=query,
            response=str(result.response),
            status_code="1000"
        )
    except Exception as e:
        return OutputResponse(
            phone_number=phone_number,
            query=query,
            response=str(e),
            status_code="1001"
        )
