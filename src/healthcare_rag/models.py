"""Typed data structures shared by the RAG pipeline and its adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Mapping


class SafetyLabel(str, Enum):
    CLEAN = "clean"
    POISONED = "poisoned"


@dataclass(frozen=True)
class Document:
    """A knowledge-base document or a verified fallback document."""

    document_id: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("document_id must not be empty.")
        if not self.text.strip():
            raise ValueError("Document text must not be empty.")


@dataclass(frozen=True)
class RetrievedChunk:
    document: Document
    score: float

    def __post_init__(self) -> None:
        if not isfinite(self.score):
            raise ValueError("Retrieval score must be finite.")


@dataclass(frozen=True)
class ClassificationResult:
    label: SafetyLabel
    confidence: float

    def __post_init__(self) -> None:
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Classifier confidence must be between 0 and 1.")


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    reason: str = ""


@dataclass(frozen=True)
class GenerationRequest:
    """Keep retrieved text separate from instructions when adapting an LLM."""

    query: str
    context: tuple[Document, ...]
    system_instruction: str


@dataclass(frozen=True)
class RagConfig:
    top_k: int = 5
    min_clean_confidence: float = 0.85

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if (
            not isfinite(self.min_clean_confidence)
            or not 0.0 <= self.min_clean_confidence <= 1.0
        ):
            raise ValueError("min_clean_confidence must be between 0 and 1.")


@dataclass(frozen=True)
class RagResponse:
    answer: str
    source_ids: tuple[str, ...] = ()
    rejected_document_ids: tuple[str, ...] = ()
    abstained: bool = False
