from langchain.chains import RetrievalQA
from .embeddings import get_gemini_llm


def build_rag_chain(vector_store):
    """
    Builds a RAG chain using the Gemini language model and a vector store retriever.
    
    Args:
        vector_store: The vector store to use for retrieval
        
    Returns:
        A RetrievalQA chain
    """
    llm = get_gemini_llm()
    retriever = vector_store.as_retriever()
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa_chain