# RAG_Core/api/schemas.py

from pydantic import BaseModel
from typing import List, Optional, Union, Literal


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    history: Optional[Union[List[str], List[ChatMessage]]] = []
    stream: Optional[bool] = True
    include_expired: Optional[bool] = False


class CalculationRequest(BaseModel):
    calc_type: Literal["declining_balance", "annuity", "simple_interest", "savings"] = "declining_balance"
    principal: float
    annual_rate_pct: float
    term_months: Optional[int] = None
    days: Optional[int] = None
    compound_monthly: Optional[bool] = False


class StreamChunk(BaseModel):
    type: Literal["start", "chunk", "references", "end", "error"]
    content: Optional[str] = None
    references: Optional[List["DocumentReference"]] = None
    status: Optional[str] = None


class DocumentReference(BaseModel):
    """Thông tin trích dẫn nguồn tài liệu kèm vị trí và trạng thái hiệu lực văn bản."""

    document_id: str
    type: str  # FAQ, DOCUMENT, TOOL, SUPPORT, SYSTEM
    description: Optional[str] = None

    url: Optional[str] = None
    filename: Optional[str] = None
    file_type: Optional[str] = None

    section_path: Optional[str] = None
    page_num: Optional[int] = None

    # Document lifecycle & retrieval metadata
    doc_number: Optional[str] = None
    effective_date: Optional[str] = None
    effective_status: Optional[str] = None
    retrieval_source: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    references: List[DocumentReference]
    status: str = "SUCCESS"


class HealthResponse(BaseModel):
    status: str
    message: str
    database_connected: bool
