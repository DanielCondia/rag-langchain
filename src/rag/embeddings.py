import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Load environment variables from .env file
load_dotenv()

def get_gemini_embeddings():
    """
    Returns a Gemini embeddings model for vector storage.
    Uses the GOOGLE_API_KEY from environment variables.
    """
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

def get_gemini_llm():
    """
    Returns a Gemini language model for text generation.
    Uses the GOOGLE_API_KEY from environment variables.
    """
    return ChatGoogleGenerativeAI(
        model='gemini-2.5-pro',
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )