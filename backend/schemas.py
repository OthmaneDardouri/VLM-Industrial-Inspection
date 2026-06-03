from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    text: str
    top_k: int = 3

class QARequest(BaseModel):
    image_id: str
    question: str

class RetrievalItem(BaseModel):
    image_id: str
    filename: str
    score: float
    url: str

class QueryResponse(BaseModel):
    query: str
    results: List[RetrievalItem]

class QAResponse(BaseModel):
    image_id: str
    question: str
    answer: str
    heatmap_url: Optional[str] = None
