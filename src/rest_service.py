from fastapi import FastAPI
from rag.llm.gpt_2 import get_message_llm
from models.message_request import MessageRequest


app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/api/v1/rag/")
def get_message(message: MessageRequest):
    return get_message_llm(message.message)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
