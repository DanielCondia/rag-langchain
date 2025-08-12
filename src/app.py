from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os

from rag.ingestion import load_and_chunk
from rag.retrieval import build_rag_chain

# Load environment variables
load_dotenv()

# Check if API key is available
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Please set it in the .env file.")

app = FastAPI(title="RAG Service with Gemini", 
              description="A RAG service using Google's Gemini model for embeddings and text generation")

# Initialize vector store
from rag.vectorstore import get_vector_store, create_vector_store
import logging

logger = logging.getLogger(__name__)

# Try to load existing vector store first
vector_store = get_vector_store()

# If no vector store exists, create a new one
if vector_store is None:
    logger.info("No existing vector store found. Creating a new one...")
    docs = load_and_chunk('data/preguntas_frecuentes.pdf')
    vector_store = create_vector_store(docs)
else:
    logger.info("Using existing vector store")

# Build the RAG chain
qa_chain = build_rag_chain(vector_store)

class Query(BaseModel):
    question: str
    conversation_id: str = None

class Conversation(BaseModel):
    conversation_id: str
    messages: list = []

# Store conversations in memory (in a production app, this would be in a database)
conversations = {}

@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "RAG with Gemini",
        "endpoints": {
            "query": "/api/v1/rag/",
            "conversations": "/api/v1/conversations/"
        }
    }

@app.post("/api/v1/rag/")
def get_message(message: Query):
    # Generate a conversation ID if not provided
    if not message.conversation_id:
        import uuid
        message.conversation_id = str(uuid.uuid4())
    
    # Get or create conversation history
    if message.conversation_id not in conversations:
        conversations[message.conversation_id] = Conversation(
            conversation_id=message.conversation_id,
            messages=[]
        )
    
    # Log the query
    logger.info(f"Processing query for conversation {message.conversation_id}: {message.question}")
    
    # Run the query through the RAG chain
    result = qa_chain.run(message.question)
    
    # Store the conversation
    conversations[message.conversation_id].messages.append({
        "role": "user",
        "content": message.question
    })
    conversations[message.conversation_id].messages.append({
        "role": "assistant",
        "content": result
    })
    
    return {
        'conversation_id': message.conversation_id,
        'query': message.question,
        'response': result
    }

@app.get("/api/v1/conversations/")
def list_conversations():
    return {
        "conversations": list(conversations.keys())
    }

@app.get("/api/v1/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    if conversation_id not in conversations:
        return {"error": "Conversation not found"}, 404
    
    return conversations[conversation_id]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
