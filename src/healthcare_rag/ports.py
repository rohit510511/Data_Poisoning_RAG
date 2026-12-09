"""Integration interfaces for retrieval, detection, guardrails, and generation."""

from __future__ import annotations

from typing import Protocol, Sequence

from .models import (
    ClassificationResult,
    Document,
    GenerationRequest,
    GuardrailVerdict,
    RetrievedChunk,
)


class Retriever(Protocol):
    """Adapter for query embedding and vector-store retrieval (for example FAISS)."""

    def retrieve(self, query: str, *, top_k: int) -> Sequence[RetrievedChunk]:
        ...


class PoisonClassifier(Protocol):
    """Adapter for a document classifier (for example a fine-tuned BioClinicalBERT)."""

    def classify(self, text: str) -> ClassificationResult:
        ...


class VerifiedFallbackProvider(Protocol):
    """Return documents from a separately curated, trusted medical source."""

    def retrieve_verified(self, query: str) -> Sequence[Document]:
        ...


class SemanticGuardrails(Protocol):
    """Input and output policy checks implemented by the integrating application."""

    def check_input(self, query: str) -> GuardrailVerdict:
        ...

    def check_output(self, query: str, answer: str) -> GuardrailVerdict:
        ...


class LanguageModel(Protocol):
    """Adapter for a generator such as Gemini; no vendor SDK is required here."""

    def generate(self, request: GenerationRequest) -> str:
        ...
