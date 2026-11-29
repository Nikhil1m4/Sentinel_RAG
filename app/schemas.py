"""Shared Pydantic models and role definitions for SentinelRAG KBMS."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

RoleName = Literal["intern", "engineering", "hr", "admin"]
VALID_ROLES: tuple[str, ...] = ("intern", "engineering", "hr", "admin")
DocumentStatus = Literal["pending", "approved", "rejected"]


class SubmissionOut(BaseModel):
    """Metadata returned for a member-submitted PDF."""

    doc_id: str
    title: str
    filename: str
    status: DocumentStatus
    uploaded_by_role: RoleName
    allowed_roles: list[RoleName]
    page_count: int
    chunk_count: int
    rejection_reason: str | None = None
    created_at: datetime


class SubmissionListOut(BaseModel):
    """List of PDF submissions."""

    items: list[SubmissionOut] = Field(default_factory=list)
    total: int


class ApproveRequest(BaseModel):
    """Admin request body to approve and chunk a pending PDF."""

    allowed_roles: list[RoleName] | None = None
    enrich_questions: bool = False


class RejectRequest(BaseModel):
    """Admin request body to reject a pending PDF."""

    reason: str = Field(
        default="Does not meet knowledge base guidelines.",
        min_length=2,
        max_length=500,
    )


class ApproveOut(BaseModel):
    """Summary returned after approving and chunking a PDF."""

    doc_id: str
    status: DocumentStatus
    allowed_roles: list[RoleName]
    page_count: int
    chunk_count: int
    enriched: bool


class ChatRequest(BaseModel):
    """Online RAG query request."""

    query: str = Field(..., min_length=1, max_length=1000)
    user_role: RoleName = "intern"
    session_id: str | None = None


class FeedbackRequest(BaseModel):
    """User feedback on a generated RAG response."""

    trace_id: str
    feedback: Literal[-1, 1]


class RetrievedChunkOut(BaseModel):
    """Chunk metadata returned in the SSE trace inspector."""

    citation_id: int
    chunk_id: str
    doc_id: str
    title: str
    page_number: int
    section: str
    content: str
    rrf_score: float
    rerank_score: float


class ChunkItemOut(BaseModel):
    """Single stored chunk returned for Admin inspection."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    page_number: int
    section: str
    content: str
    allowed_roles: list[RoleName]


class ChunkListOut(BaseModel):
    """List of chunks belonging to a document."""

    doc_id: str
    items: list[ChunkItemOut] = Field(default_factory=list)
    total: int


class ChunkUpdateRequest(BaseModel):
    """Admin request to edit and re-embed a single chunk."""

    content: str = Field(..., min_length=10, max_length=6000)


class RolesUpdateRequest(BaseModel):
    """Admin request to update RBAC allowed_roles on a document."""

    allowed_roles: list[RoleName] = Field(..., min_length=1)


class RechunkRequest(BaseModel):
    """Admin request to re-chunk a document from its stored PDF."""

    target_words: int = Field(default=240, ge=80, le=600)
    overlap_words: int = Field(default=40, ge=0, le=150)
    enrich_questions: bool = False
