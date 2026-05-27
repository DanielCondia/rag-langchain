import os
from src.rag.vector_store.vectorstore import get_vector_store
from src.rag.embeddings import get_model_embedding

def test():
    vs = get_vector_store("local")
    query = "causas metabólicas de dolor abdominal"
    print(f"Testing retrieval for: {query}")
    docs = vs.similarity_search(query, k=5)
    print(f"Found {len(docs)} documents.")
    for i, doc in enumerate(docs):
        print(f"\n--- Document {i+1} ---\n")
        print(doc.page_content[:500])

if __name__ == "__main__":
    test()
