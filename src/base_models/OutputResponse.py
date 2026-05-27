from pydantic import BaseModel


class OutputResponse(BaseModel):
    session_id: str
    query: str
    response: str
    status_code: str
