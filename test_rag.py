#!/usr/bin/env python3
"""
Test script for the RAG pipeline.
This script tests the complete RAG pipeline by:
1. Loading the environment variables
2. Loading or creating a vector store
3. Building a RAG chain
4. Running a test query
"""

import os
import sys
from dotenv import load_dotenv

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

# Import the RAG components
from src.rag.ingestion import load_and_chunk
from src.rag.vector_store.vectorstore import get_vector_store, create_vector_store
from src.rag.retrieval import build_rag_chain

# Load environment variables
load_dotenv()

# Check if API key is available
if not os.getenv("GOOGLE_API_KEY"):
    print("ERROR: GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")
    sys.exit(1)

def test_rag_pipeline():
    """Test the complete RAG pipeline."""
    print("Testing RAG pipeline...")
    
    # Step 1: Try to load existing vector store
    print("Step 1: Loading vector store...")
    vector_store = get_vector_store()
    
    # Step 2: If no vector store exists, create a new one
    if vector_store is None:
        print("No existing vector store found. Creating a new one...")
        docs = load_and_chunk('src/data/preguntas_frecuentes.pdf')
        print(f"Loaded {len(docs)} document chunks")
        vector_store = create_vector_store(docs)
    else:
        print("Using existing vector store")
    
    # Step 3: Build the RAG chain
    print("Step 3: Building RAG chain...")
    qa_chain = build_rag_chain(vector_store)
    
    # Step 4: Run a test query
    print("Step 4: Running test query...")
    test_questions = [
        "¿Cuáles son los horarios de atención?",
        "¿Cómo puedo contactar al servicio de soporte?",
        "¿Qué documentos necesito para inscribirme?"
    ]
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        try:
            result = qa_chain.run(question)
            print(f"Answer: {result}")
        except Exception as e:
            print(f"Error: {str(e)}")
    
    print("\nRAG pipeline test completed!")

if __name__ == "__main__":
    test_rag_pipeline()