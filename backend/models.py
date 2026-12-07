from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AuthStatusResponse(BaseModel):
    has_users: bool
    has_admin: bool
    allow_first_admin: bool = False
    authenticated: bool
    user: Optional["UserPublicInfo"] = None


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=4, max_length=128)
    full_name: Optional[str] = ""


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class UserPublicInfo(BaseModel):
    id: int
    username: str
    full_name: str
    role: Literal["admin", "user"]
    created_at: str
    last_login_at: Optional[str] = None


class AuthResponse(BaseModel):
    access_token: str
    user: UserPublicInfo


class SettingsResponse(BaseModel):
    provider: Literal["gemini", "openai", "local"]
    gemini_api_key_set: bool
    gemini_api_key_masked: str
    gemini_chat_model: str
    gemini_embedding_model: str
    openai_api_key_set: bool
    openai_api_key_masked: str
    openai_chat_model: str
    openai_embedding_model: str
    active_key_configured: bool


class SettingsUpdateRequest(BaseModel):
    provider: Literal["gemini", "openai", "local"] = "gemini"
    gemini_api_key: Optional[str] = None
    gemini_chat_model: Optional[str] = None
    gemini_embedding_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_chat_model: Optional[str] = None
    openai_embedding_model: Optional[str] = None
    persist_to_env: bool = True


class NoteFileInfo(BaseModel):
    filename: str
    extension: str
    size_bytes: int
    modified_at: str
    indexed: bool
    chunk_count: int = 0


class NotePreviewResponse(BaseModel):
    filename: str
    extension: str
    content: str
    size_bytes: int
    char_count: int
    indexed: bool
    chunk_count: int


class IndexResponse(BaseModel):
    status: str
    indexed_files: int
    total_chunks: int
    skipped_files: List[str] = Field(default_factory=list)
    message: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    filename: Optional[str] = None
    history: List[ChatMessage] = Field(default_factory=list)


class Citation(BaseModel):
    source: str
    section: str
    snippet: str
    score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]


class SummaryRequest(BaseModel):
    filename: Optional[str] = None  # None means summarize all notes


class SummaryResponse(BaseModel):
    scope: str
    summary: str
    sources: List[str]


class FlashcardItem(BaseModel):
    front: str
    back: str
    topic: Optional[str] = None
    source: Optional[str] = None


class FlashcardRequest(BaseModel):
    filename: Optional[str] = None
    count: int = Field(default=8, ge=3, le=20)


class FlashcardResponse(BaseModel):
    scope: str
    cards: List[FlashcardItem]


class QuizQuestion(BaseModel):
    question: str
    options: List[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str
    source: Optional[str] = None


class QuizRequest(BaseModel):
    filename: Optional[str] = None
    count: int = Field(default=5, ge=3, le=15)


class QuizResponse(BaseModel):
    scope: str
    questions: List[QuizQuestion]
