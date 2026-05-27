from pydantic import BaseModel
from typing import Union, List, Dict, Any


class PromptResponse(BaseModel):
    status_code: str
    response: Union[str, List[Any], Dict[str, Any]]