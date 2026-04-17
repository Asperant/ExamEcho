"""FastAPI application entrypoint for ExamEcho services."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from io import BytesIO
import json
import logging
import os
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from src.core.llm_interface import BaseLLMProvider
from src.models.domain import ExamBlueprint, ExamFormat, Question, SubjectType
from src.observability import ObservabilityMetrics, get_observability_metrics
from src.orchestration import LLMOrchestrator
from src.repositories import FeedbackRepository, FeedbackRepositoryInterface
from src.services.blueprint_generator import BlueprintGenerationError, BlueprintGenerator
from src.services.context_retriever import ContextRetriever
from src.services.adaptive_engine import AdaptiveEngine
from src.services.exam_orchestration_service import (
    ExamOrchestrationNoValidQuestionsError,
    ExamOrchestrationPartialOutputError,
    ExamOrchestrationResult,
    ExamOrchestrationService,
)
from src.services.feedback_service import FeedbackService
from src.services.analytics_service import AnalyticsService
from src.services.document_processor import DocumentProcessor
from src.services.policy_engine import PolicyEngine
from src.services.groq_provider import GroqProvider
from src.services.question_generator import QuestionGenerationError, QuestionGenerator
from src.services.vector_store import VectorStoreError, VectorStoreManager

app = FastAPI(title="ExamEcho API")
LOGGER = logging.getLogger(__name__)
_TEXT_EXTENSIONS = {
    "txt",
    "md",
    "markdown",
    "csv",
    "json",
    "yml",
    "yaml",
    "xml",
    "html",
    "htm",
    "tex",
    "rst",
    "log",
}
_MAX_UPLOAD_FILE_BYTES = 15 * 1024 * 1024
_MAX_TEXT_CHARS_PER_FILE = 80_000
_VECTOR_COLLECTION_NAME = "syllabus_chunks"


@app.get("/")
def root_status() -> dict[str, str]:
    """Return lightweight backend health/status info."""

    return {
        "service": "ExamEcho Backend API",
        "status": "ok",
        "docs_url": "/docs",
        "openapi_url": "/openapi.json",
    }


@app.on_event("startup")
def initialize_application_container() -> None:
    """Initialize shared dependency container once at application startup."""

    _ensure_application_container()


@app.on_event("startup")
def log_vector_store_startup_diagnostics() -> None:
    """Log vector-store startup status without forcing heavy initialization."""

    container = _ensure_application_container()
    manager = container.vector_store_manager
    if manager is None:
        LOGGER.info(
            (
                "Startup semantic retrieval status deferred: active=%s strict_mode=%s "
                "sentence_transformers_import_ok=%s package_version='%s' "
                "python_executable='%s' rag_disabled_reason='%s'"
            ),
            False,
            "unknown",
            "unknown",
            "unknown",
            "unknown",
            "deferred_until_first_vector_access",
        )
        return

    diagnostics = manager.get_runtime_diagnostics()
    LOGGER.info(
        (
            "Startup semantic retrieval status: active=%s strict_mode=%s "
            "sentence_transformers_import_ok=%s package_version='%s' "
            "python_executable='%s' rag_disabled_reason='%s'"
        ),
        diagnostics["semantic_retrieval_active"],
        diagnostics["strict_mode"],
        diagnostics["sentence_transformers_import_ok"],
        diagnostics["sentence_transformers_version"] or "unknown",
        diagnostics["python_executable"],
        diagnostics["rag_disabled_reason"] or "none",
    )


@app.on_event("shutdown")
async def shutdown_application_container() -> None:
    """Release shared dependency container resources on shutdown."""

    container = getattr(app.state, "container", None)
    if not isinstance(container, ApplicationContainer):
        return

    close_method = getattr(container.llm_provider, "aclose", None)
    if callable(close_method):
        close_result = close_method()
        if asyncio.iscoroutine(close_result):
            await close_result
    _clear_application_container_cache()


def _safe_decode_text_payload(raw_bytes: bytes) -> str:
    """Decode text payload using common encodings with safe fallbacks."""

    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1254"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def _extract_text_from_upload(upload: UploadFile, raw_bytes: bytes) -> str:
    """Extract text content from supported text/pdf/docx files."""

    filename = (upload.filename or "unknown").strip()
    extension = filename.rsplit(".", maxsplit=1)[-1].lower() if "." in filename else ""
    content_type = (upload.content_type or "").lower()

    is_text_payload = content_type.startswith("text/") or extension in _TEXT_EXTENSIONS
    if is_text_payload:
        return _safe_decode_text_payload(raw_bytes)

    if extension == "pdf" or content_type == "application/pdf":
        try:
            from pypdf import PdfReader
        except ModuleNotFoundError as exc:
            raise ValueError("PDF ayrıştırma için `pypdf` paketi kurulu değil.") from exc

        reader = PdfReader(BytesIO(raw_bytes))
        page_texts: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            cleaned = extracted.strip()
            if cleaned:
                page_texts.append(cleaned)
        return "\n\n".join(page_texts)

    if extension == "docx" or content_type in {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    }:
        try:
            from docx import Document
        except ModuleNotFoundError as exc:
            raise ValueError("DOCX ayrıştırma için `python-docx` paketi kurulu değil.") from exc

        document = Document(BytesIO(raw_bytes))
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        return "\n\n".join(paragraphs)

    raise ValueError(
        "Desteklenmeyen dosya türü. Desteklenenler: metin tabanlı dosyalar, PDF ve DOCX."
    )


class ExamGenerationRequest(BaseModel):
    """Request payload for full exam generation flow.

    Attributes:
        user_id: User identifier for user-aware adaptive behavior.
        syllabus_text: Course syllabus text used to build the exam blueprint.
        requested_format: Requested exam format strategy.
        subject: Requested exam subject domain.
    """

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1)
    syllabus_text: str = Field(..., min_length=1)
    requested_format: ExamFormat
    subject: SubjectType


class CoverageGapSummary(BaseModel):
    """Coverage diagnostics aligned with blueprint targets."""

    model_config = ConfigDict(strict=True, extra="forbid")

    missing_total_count: int
    expected_topic_counts: dict[str, int]
    actual_topic_counts: dict[str, int]
    missing_topic_counts: dict[str, int]
    expected_difficulty_counts: dict[int, int]
    actual_difficulty_counts: dict[int, int]
    missing_difficulty_counts: dict[int, int]


class ExamGenerationMetadata(BaseModel):
    """Truthful generation metadata for full/partial output signaling."""

    model_config = ConfigDict(strict=True, extra="forbid")

    is_partial_output: bool
    expected_question_count: int
    generated_question_count: int
    difficulty_distribution_aligned: bool
    coverage_gap_summary: CoverageGapSummary


class ExamGenerationResponse(BaseModel):
    """Response payload containing generated blueprint and questions.

    Attributes:
        blueprint: Generated exam blueprint.
        questions: Generated list of validated questions.
        generation_metadata: Truthful metadata for generation completeness.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    blueprint: ExamBlueprint
    questions: list[Question]
    generation_metadata: ExamGenerationMetadata


class DocumentExtractedFile(BaseModel):
    """Per-file extraction diagnostics."""

    model_config = ConfigDict(strict=True, extra="forbid")

    filename: str
    character_count: int
    chunk_count: int


class DocumentExtractionResponse(BaseModel):
    """Response payload for file extraction and optional indexing."""

    model_config = ConfigDict(strict=True, extra="forbid")

    combined_text: str
    extracted_files: list[DocumentExtractedFile]
    skipped_files: list[str]
    vector_chunks_indexed: int


@dataclass(slots=True)
class ApplicationContainer:
    """Central dependency container for API runtime services."""

    llm_provider: BaseLLMProvider | None = None
    llm_orchestrator: LLMOrchestrator | None = None
    feedback_repository: FeedbackRepositoryInterface | None = None
    feedback_service: FeedbackService | None = None
    analytics_service: AnalyticsService | None = None
    policy_engine: PolicyEngine | None = None
    adaptive_engine: AdaptiveEngine | None = None
    metrics_service: ObservabilityMetrics | None = None
    vector_store_manager: VectorStoreManager | None = None
    context_retriever: ContextRetriever | None = None
    blueprint_generator: BlueprintGenerator | None = None
    question_generator: QuestionGenerator | None = None
    exam_orchestration_service: ExamOrchestrationService | None = None


def _build_llm_provider_from_environment() -> BaseLLMProvider:
    """Build and return the configured LLM provider.

    Environment variables:
    - ``LLM_MODE``: ``local``, ``openrouter``, or ``mock`` (default: ``local``)
    - ``LOCAL_LLM_BASE_URL``: Local LLM HTTP base URL
    - ``LOCAL_LLM_MODEL``: Local model identifier
    - ``OPENROUTER_API_KEY``: OpenRouter bearer token
    - ``OPENROUTER_MODEL``: OpenRouter model identifier

    Returns:
        A provider instance implementing ``BaseLLMProvider``.

    Raises:
        HTTPException: If ``LLM_MODE`` is unsupported.
    """

    LOGGER.info("Using Groq LLM Provider")
    return GroqProvider()


def _build_vector_store_manager() -> VectorStoreManager:
    """Create vector-store manager instance with runtime diagnostics."""

    persistent_path = os.getenv("CHROMA_PERSIST_PATH", "./chroma_data")
    strict_mode = os.getenv("VECTOR_STORE_STRICT_MODE", "false").strip().lower() in {
        "1", "true", "yes", "on",
    }
    manager = VectorStoreManager(
        persistent_path=persistent_path,
        strict_mode=strict_mode,
    )
    diagnostics = manager.get_runtime_diagnostics()
    LOGGER.info(
        (
            "Vector store dependency initialized: semantic_retrieval_active=%s "
            "strict_mode=%s sentence_transformers_import_ok=%s package_version='%s' "
            "python_executable='%s' rag_disabled_reason='%s'"
        ),
        diagnostics["semantic_retrieval_active"],
        diagnostics["strict_mode"],
        diagnostics["sentence_transformers_import_ok"],
        diagnostics["sentence_transformers_version"] or "unknown",
        diagnostics["python_executable"],
        diagnostics["rag_disabled_reason"] or "none",
    )
    return manager


def _build_application_container() -> ApplicationContainer:
    """Create full application dependency container."""

    llm_provider = GroqProvider()
    llm_orchestrator = LLMOrchestrator(
        llm_provider=llm_provider,
        max_retries=0,
    )
    feedback_repository = FeedbackRepository(db_path=os.getenv("FEEDBACK_DB_PATH", "./data/feedback.db"))
    feedback_service = FeedbackService(repository=feedback_repository)
    analytics_service = AnalyticsService(feedback_service=feedback_service)
    policy_engine = PolicyEngine()
    adaptive_engine = AdaptiveEngine(
        analytics_service=analytics_service,
        feedback_service=feedback_service,
        policy_engine=policy_engine,
    )
    metrics_service = get_observability_metrics()
    return ApplicationContainer(
        llm_provider=llm_provider,
        llm_orchestrator=llm_orchestrator,
        feedback_repository=feedback_repository,
        feedback_service=feedback_service,
        analytics_service=analytics_service,
        policy_engine=policy_engine,
        adaptive_engine=adaptive_engine,
        metrics_service=metrics_service,
    )


def _clear_application_container_cache() -> None:
    """Clear app-level dependency container for test/runtime re-initialization."""

    if hasattr(app.state, "container"):
        delattr(app.state, "container")


def _ensure_application_container() -> ApplicationContainer:
    """Return existing container or build one lazily."""

    container = getattr(app.state, "container", None)
    if isinstance(container, ApplicationContainer):
        return container
    new_container = _build_application_container()
    app.state.container = new_container
    return new_container


def _resolve_container(container: object) -> ApplicationContainer:
    """Resolve container object from DI context or fallback lazy initialization."""

    if isinstance(container, ApplicationContainer):
        return container
    return _ensure_application_container()


def get_application_container(request: Request) -> ApplicationContainer:
    """Dependency resolver that serves the shared application container."""

    container = getattr(request.app.state, "container", None)
    if isinstance(container, ApplicationContainer):
        return container
    new_container = _build_application_container()
    request.app.state.container = new_container
    return new_container


def get_llm_provider(
    container: ApplicationContainer = Depends(get_application_container),
) -> BaseLLMProvider:
    """Return configured LLM provider from the central container."""

    resolved_container = _resolve_container(container)
    if resolved_container.llm_provider is None:
        raise RuntimeError("Application container is missing llm_provider.")
    return resolved_container.llm_provider


def get_blueprint_generator(
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
    container: ApplicationContainer = Depends(get_application_container),
) -> BlueprintGenerator:
    """Create `BlueprintGenerator` dependency instance.

    Args:
        llm_provider: Injected provider used for structured generation.

    Returns:
        A configured `BlueprintGenerator` instance.
    """

    resolved_container = _resolve_container(container)
    if (
        llm_provider is resolved_container.llm_provider
        and resolved_container.blueprint_generator is not None
    ):
        return resolved_container.blueprint_generator

    generator = BlueprintGenerator(llm_provider=llm_provider)
    if llm_provider is resolved_container.llm_provider:
        resolved_container.blueprint_generator = generator
    return generator


def get_vector_store_manager(
    container: ApplicationContainer = Depends(get_application_container),
) -> VectorStoreManager:
    """Return shared vector-store manager from the container."""

    resolved_container = _resolve_container(container)
    if resolved_container.vector_store_manager is None:
        resolved_container.vector_store_manager = _build_vector_store_manager()
    return resolved_container.vector_store_manager


def get_context_retriever(
    vector_store_manager: VectorStoreManager = Depends(get_vector_store_manager),
    container: ApplicationContainer = Depends(get_application_container),
) -> ContextRetriever:
    """Create `ContextRetriever` dependency instance.

    Args:
        vector_store_manager: Injected vector store manager.

    Returns:
        A configured `ContextRetriever` instance.
    """

    resolved_container = _resolve_container(container)
    if (
        resolved_container.vector_store_manager is vector_store_manager
        and resolved_container.context_retriever is not None
    ):
        return resolved_container.context_retriever

    retriever = ContextRetriever(vector_store=vector_store_manager)
    if resolved_container.vector_store_manager is vector_store_manager:
        resolved_container.context_retriever = retriever
    return retriever


def get_document_processor() -> DocumentProcessor:
    """Return stateless document processor dependency."""

    return DocumentProcessor()


def get_feedback_repository(
    container: ApplicationContainer = Depends(get_application_container),
) -> FeedbackRepositoryInterface:
    """Return shared feedback repository from the container."""

    return _resolve_container(container).feedback_repository


def get_feedback_service(
    repository: FeedbackRepositoryInterface = Depends(get_feedback_repository),
    container: ApplicationContainer = Depends(get_application_container),
) -> FeedbackService:
    """Return feedback service from container or build override-aware instance."""

    resolved_container = _resolve_container(container)
    if repository is resolved_container.feedback_repository:
        return resolved_container.feedback_service
    return FeedbackService(repository=repository)


def get_analytics_service(
    feedback_service: FeedbackService = Depends(get_feedback_service),
    container: ApplicationContainer = Depends(get_application_container),
) -> AnalyticsService:
    """Return analytics service from container or build override-aware instance."""

    resolved_container = _resolve_container(container)
    if feedback_service is resolved_container.feedback_service:
        return resolved_container.analytics_service
    return AnalyticsService(feedback_service=feedback_service)


def get_policy_engine(
    container: ApplicationContainer = Depends(get_application_container),
) -> PolicyEngine:
    """Return shared policy engine from the container."""

    return _resolve_container(container).policy_engine


def get_adaptive_engine(
    analytics_service: AnalyticsService = Depends(get_analytics_service),
    feedback_service: FeedbackService = Depends(get_feedback_service),
    policy_engine: PolicyEngine = Depends(get_policy_engine),
    container: ApplicationContainer = Depends(get_application_container),
) -> AdaptiveEngine:
    """Return adaptive engine from container or build override-aware instance."""

    resolved_container = _resolve_container(container)
    if (
        analytics_service is resolved_container.analytics_service
        and feedback_service is resolved_container.feedback_service
        and policy_engine is resolved_container.policy_engine
    ):
        return resolved_container.adaptive_engine
    return AdaptiveEngine(
        analytics_service=analytics_service,
        feedback_service=feedback_service,
        policy_engine=policy_engine,
    )


def get_question_generator(
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
    context_retriever: ContextRetriever = Depends(get_context_retriever),
    feedback_service: FeedbackService = Depends(get_feedback_service),
    analytics_service: AnalyticsService = Depends(get_analytics_service),
    adaptive_engine: AdaptiveEngine = Depends(get_adaptive_engine),
    container: ApplicationContainer = Depends(get_application_container),
) -> QuestionGenerator:
    """Create `QuestionGenerator` dependency instance.

    Args:
        llm_provider: Injected provider used for structured generation.
        context_retriever: Injected retriever used for RAG context retrieval.
        feedback_service: Shared feedback memory service.
        analytics_service: Shared analytics engine.
        adaptive_engine: Shared adaptive decision engine.

    Returns:
        A configured `QuestionGenerator` instance.
    """

    resolved_container = _resolve_container(container)
    if (
        llm_provider is resolved_container.llm_provider
        and resolved_container.context_retriever is context_retriever
        and feedback_service is resolved_container.feedback_service
        and analytics_service is resolved_container.analytics_service
        and adaptive_engine is resolved_container.adaptive_engine
        and resolved_container.question_generator is not None
    ):
        return resolved_container.question_generator

    generator = QuestionGenerator(
        llm_provider=llm_provider,
        context_retriever=context_retriever,
        feedback_service=feedback_service,
        analytics_service=analytics_service,
        adaptive_engine=adaptive_engine,
    )
    if (
        llm_provider is resolved_container.llm_provider
        and resolved_container.context_retriever is context_retriever
        and feedback_service is resolved_container.feedback_service
        and analytics_service is resolved_container.analytics_service
        and adaptive_engine is resolved_container.adaptive_engine
    ):
        resolved_container.question_generator = generator
    return generator


def get_metrics_service(
    container: ApplicationContainer = Depends(get_application_container),
) -> ObservabilityMetrics:
    """Return shared in-memory observability metrics service."""

    return _resolve_container(container).metrics_service


def get_exam_orchestration_service(
    blueprint_generator: BlueprintGenerator = Depends(get_blueprint_generator),
    question_generator: QuestionGenerator = Depends(get_question_generator),
    feedback_service: FeedbackService = Depends(get_feedback_service),
    adaptive_engine: AdaptiveEngine = Depends(get_adaptive_engine),
    metrics_service: ObservabilityMetrics = Depends(get_metrics_service),
    container: ApplicationContainer = Depends(get_application_container),
) -> ExamOrchestrationService:
    """Create API orchestration service dependency instance."""

    resolved_container = _resolve_container(container)
    if (
        resolved_container.blueprint_generator is blueprint_generator
        and resolved_container.question_generator is question_generator
        and feedback_service is resolved_container.feedback_service
        and adaptive_engine is resolved_container.adaptive_engine
        and metrics_service is resolved_container.metrics_service
        and resolved_container.exam_orchestration_service is not None
    ):
        return resolved_container.exam_orchestration_service

    orchestration_service = ExamOrchestrationService(
        blueprint_generator=blueprint_generator,
        question_generator=question_generator,
        feedback_service=feedback_service,
        adaptive_engine=adaptive_engine,
        metrics_service=metrics_service,
    )
    if (
        resolved_container.blueprint_generator is blueprint_generator
        and resolved_container.question_generator is question_generator
        and feedback_service is resolved_container.feedback_service
        and adaptive_engine is resolved_container.adaptive_engine
        and metrics_service is resolved_container.metrics_service
    ):
        resolved_container.exam_orchestration_service = orchestration_service
    return orchestration_service


for _cache_clear_compatible_dependency in (
    get_llm_provider,
    get_vector_store_manager,
    get_feedback_repository,
    get_feedback_service,
    get_analytics_service,
    get_policy_engine,
    get_adaptive_engine,
    get_metrics_service,
):
    setattr(_cache_clear_compatible_dependency, "cache_clear", _clear_application_container_cache)


@app.post("/api/v1/documents/extract", response_model=DocumentExtractionResponse)
async def extract_documents(
    files: list[UploadFile] = File(...),
    source_label: str = Form("Kaynak"),
    user_id: str = Form("api_user_1"),
    vector_store_manager: VectorStoreManager = Depends(get_vector_store_manager),
    document_processor: DocumentProcessor = Depends(get_document_processor),
) -> DocumentExtractionResponse:
    """Extract text from uploaded files and index chunks for retrieval."""

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="En az bir dosya yüklenmelidir.",
        )

    extracted_blocks: list[str] = []
    extracted_files: list[DocumentExtractedFile] = []
    skipped_files: list[str] = []
    chunk_payloads: list[str] = []
    chunk_metadatas: list[dict[str, str | int | float | bool]] = []

    for upload in files:
        filename = (upload.filename or "unknown").strip() or "unknown"
        raw_bytes = await upload.read()

        if not raw_bytes:
            skipped_files.append(f"{filename}: dosya boş.")
            continue
        if len(raw_bytes) > _MAX_UPLOAD_FILE_BYTES:
            skipped_files.append(
                f"{filename}: dosya boyutu {_MAX_UPLOAD_FILE_BYTES // (1024 * 1024)}MB sınırını aşıyor."
            )
            continue

        try:
            extracted_text = _extract_text_from_upload(upload=upload, raw_bytes=raw_bytes)
        except ValueError as exc:
            skipped_files.append(f"{filename}: {exc}")
            continue

        normalized = " ".join(extracted_text.split()).strip()
        if not normalized:
            skipped_files.append(f"{filename}: okunabilir metin bulunamadı.")
            continue

        clipped_text = normalized[:_MAX_TEXT_CHARS_PER_FILE]
        extracted_blocks.append(f"[{source_label}] {filename}\n{clipped_text}")

        chunks = document_processor.chunk_text(
            raw_text=clipped_text,
            chunk_size=1000,
            overlap=200,
        )
        for index, chunk in enumerate(chunks, start=1):
            chunk_payloads.append(chunk)
            chunk_metadatas.append(
                {
                    "source_label": source_label,
                    "filename": filename,
                    "user_id": user_id,
                    "chunk_index": index,
                }
            )
        extracted_files.append(
            DocumentExtractedFile(
                filename=filename,
                character_count=len(clipped_text),
                chunk_count=len(chunks),
            )
        )

    if not extracted_blocks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Yüklenen dosyalardan metin çıkarılamadı. "
                "Desteklenen türler: metin tabanlı dosyalar, PDF, DOCX."
            ),
        )

    indexed_chunk_count = 0
    if chunk_payloads:
        try:
            vector_store_manager.add_documents(
                collection_name=_VECTOR_COLLECTION_NAME,
                documents=chunk_payloads,
                metadatas=chunk_metadatas,
            )
            indexed_chunk_count = len(chunk_payloads)
        except (ValueError, VectorStoreError) as exc:
            LOGGER.warning(
                "Document extraction completed but vector indexing failed. error='%s'",
                str(exc),
            )

    return DocumentExtractionResponse(
        combined_text="\n\n".join(extracted_blocks),
        extracted_files=extracted_files,
        skipped_files=skipped_files,
        vector_chunks_indexed=indexed_chunk_count,
    )


def _is_question_quality_failure(error_message: str) -> bool:
    """Return whether generation error is a quality/validation failure."""

    normalized = error_message.lower()
    return any(
        token in normalized
        for token in (
            "quality filtering did not recover enough questions",
            "produced 0 valid questions",
            "unable to generate enough valid questions",
            "missing count",
            "unable to generate enough questions after regeneration",
            "question generation deadline exceeded",
            "deadline exceeded during regeneration loop",
            "question count alignment failed",
            "difficulty distribution alignment failed",
            "topic alignment failed",
            "produced 0 questions in skip-validation mode",
        )
    )


def _is_timeout_failure(error_message: str) -> bool:
    """Return whether generation error is timeout-related."""

    normalized = error_message.lower()
    return any(
        token in normalized
        for token in (
            "timed out",
            "timeout",
            "deadline exceeded",
        )
    )


@app.post("/api/v1/exams/generate")
async def generate_exam(
    request: ExamGenerationRequest,
    blueprint_generator: BlueprintGenerator = Depends(get_blueprint_generator),
    question_generator: QuestionGenerator = Depends(get_question_generator),
) -> StreamingResponse:
    """Generate an exam blueprint and question set from input materials."""

    async def event_generator() -> AsyncIterator[str]:
        try:
            blueprint = await blueprint_generator.generate(
                syllabus_text=request.syllabus_text,
                requested_format=request.requested_format,
                requested_subject=request.subject,
            )
            yield f"data: {json.dumps({'type': 'blueprint', 'data': blueprint.model_dump(mode='json')}, ensure_ascii=False)}\n\n"
        except BlueprintGenerationError as exc:
            yield f"data: {json.dumps({'type': 'error', 'stage': 'blueprint', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return
        except (RuntimeError, ValueError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'stage': 'blueprint', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        try:
            async for payload in question_generator.generate_questions_stream(
                blueprint=blueprint,
                user_id=request.user_id,
                source_context_text=request.syllabus_text,
                record_feedback=False,
                skip_validation=False,
            ):
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except QuestionGenerationError as exc:
            yield f"data: {json.dumps({'type': 'error', 'stage': 'question_generation', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return
        except (asyncio.TimeoutError, TimeoutError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'stage': 'timeout', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return
        except (RuntimeError, ValueError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'stage': 'runtime', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        yield "data: {\"type\":\"done\"}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
