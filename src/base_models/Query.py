from pydantic import BaseModel


class Query(BaseModel):
    question: str
    phone_number: str = None
    source: str = "local"
