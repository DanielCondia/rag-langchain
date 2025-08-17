from pydantic import BaseModel


class PromptResponse(BaseModel):
    status_code: str
    response: str