import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()


os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = 'true'

def get_model_embedding():
    # El modelo multilingüe recomendado para español
    model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name
        )
    except Exception as e:
        # Aquí podrías manejar el error, pero el modelo se descargará
        # automáticamente en el primer uso.
        print(f"Error al cargar el modelo de embeddings: {e}")
        raise

def get_gemini_llm():
    """
    Returns a Gemini language model for text generation.
    Uses the GOOGLE_API_KEY from environment variables.
    """
    return ChatGoogleGenerativeAI(
        model='gemini-2.5-pro',
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.8
    )