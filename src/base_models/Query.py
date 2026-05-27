from typing import Optional, List
from pydantic import BaseModel


class HistoryMessage(BaseModel):
    role: str
    content: str


class Query(BaseModel):
    question: str
    session_id: str = None
    source: str = "local"
    history: Optional[List[HistoryMessage]] = None
    conversation_history: Optional[List[HistoryMessage]] = None
