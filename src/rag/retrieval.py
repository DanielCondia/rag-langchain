from langsmith import Client
from langchain_core.runnables import RunnablePassthrough
from .embeddings import get_gemini_llm
from dotenv import load_dotenv
import os

load_dotenv()

def build_rag_chain(vector_store):
    llm = get_gemini_llm()
    client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    prompt = client.pull_prompt('rlm/rag-prompt', include_model=True)
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 5})
    return (
        {
            'context': retriever,
            'question': RunnablePassthrough()
        }
        | prompt
        | llm
    )
