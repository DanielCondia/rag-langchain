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
from langchain_core.messages import HumanMessage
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
    
    # Check if vector store has documents
    doc_count = len(vector_store.get()['ids'])
    print(f"Vector store has {doc_count} documents")
    
    # Step 2: If no documents exist, create a new one
    if doc_count == 0:
        print("No documents found in vector store. Attempting to load from data_local...")
        pdf_path = 'data_local/CG-GPC.EXT-06 Anexo-4-dolor-abdominal-2023.pdf'
        if os.path.exists(pdf_path):
            docs = load_and_chunk(pdf_path)
            print(f"Loaded {len(docs)} document chunks")
            vector_store = create_vector_store(docs)
        else:
            print(f"ERROR: PDF file not found at {pdf_path}")
            return
    else:
        print("Using existing vector store")
    
    # Step 3: Build the RAG chain
    print("Step 3: Building RAG chain...")
    qa_chain = build_rag_chain(vector_store)
    
    # Step 4: Run a test query
    print("Step 4: Running test query...")
    test_questions = [
        "¿Qué es el dolor abdominal?",
        "¿Cómo se clasifica el dolor abdominal?",
        "¿Cuáles son las causas más comunes de dolor abdominal?"
    ]
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        try:
            # Use invoke instead of run for LangChain LCEL chains
            result = qa_chain.invoke({"messages": [HumanMessage(content=question)]})
            print(f"Answer: {result}")
        except Exception as e:
            print(f"Error: {str(e)}")
    
    print("\nRAG pipeline test completed!")

if __name__ == "__main__":
    test_rag_pipeline()