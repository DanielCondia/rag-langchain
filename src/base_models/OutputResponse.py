from pydantic import BaseModel


class OutputResponse(BaseModel):
    phone_number: str
    query: str
    response: str
    status_code: str