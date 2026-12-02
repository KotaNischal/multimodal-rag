"""Shared data models for the production multimodal RAG pipeline."""
from dataclasses import dataclass, field


@dataclass
class Doc:
    id: str
    text: str
    allowed_roles: set[str]
    source: str
    company: str = "acme"
    department: str = "general"
    year: str = "2025"
    summary: str = ""
    raw_html: str = ""
    raw_bytes: bytes | None = None
    filename: str = ""
    tables_html: list[str] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    precomputed_chunks: list[dict] = field(default_factory=list)
    file_hash: str = ""
    file_size: int = 0

    @property
    def partition(self) -> str:
        return f"{self.company}/{self.department}/{self.year}"


@dataclass
class User:
    id: str
    roles: set[str]
    company: str = "acme"
    email: str = ""
    display_name: str = ""
    primary_role: str = "employee"


@dataclass
class InputCheck:
    blocked: bool
    clean_query: str
    flags: list[str] = field(default_factory=list)


@dataclass
class IngestionCheck:
    allowed: bool
    reason: str = ""
    flags: list[str] = field(default_factory=list)
    clean_text: str = ""
