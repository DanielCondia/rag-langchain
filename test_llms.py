import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def test_ollama():
    print("Testing Ollama (llama3.1:8b)...")
    try:
        llm = ChatOllama(model='llama3.1:8b', temperature=0.1)
        response = llm.invoke("Hola, ¿estás funcionando?")
        print(f"Ollama response: {response.content}")
        return True
    except Exception as e:
        print(f"Ollama error: {e}")
        return False

def test_gemini():
    print("\nTesting Gemini (gemini-1.5-flash)...")
    try:
        if not os.getenv("GOOGLE_API_KEY"):
            print("GOOGLE_API_KEY not found")
            return False
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
        response = llm.invoke("Hola, ¿estás funcionando?")
        print(f"Gemini response: {response.content}")
        return True
    except Exception as e:
        print(f"Gemini error: {e}")
        return False

if __name__ == "__main__":
    ollama_ok = test_ollama()
    gemini_ok = test_gemini()
    
    if ollama_ok:
        print("\nOllama is working.")
    else:
        print("\nOllama is NOT working.")
        
    if gemini_ok:
        print("Gemini is working.")
    else:
        print("Gemini is NOT working.")
