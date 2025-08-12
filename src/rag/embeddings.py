import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()

def get_embeddings():
    return HuggingFaceEndpointEmbeddings(
        repo_id='BAAI/bge-m3',
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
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