"""RAG context retrieval service backed by vector similarity search."""

from __future__ import annotations

import hashlib
import logging

from src.services.vector_store import VectorStoreError, VectorStoreManager

LOGGER = logging.getLogger(__name__)
_FALLBACK_CONTEXT_MAX_LENGTH = 1800
_BOOTSTRAP_CHUNK_SIZE = 500
_BOOTSTRAP_CHUNK_OVERLAP = 80
_BOOTSTRAP_MAX_CHUNKS = 40


class ContextRetriever:
    """Retrieve relevant context chunks from vector storage."""

    def __init__(self, vector_store: VectorStoreManager) -> None:
        """Initialize retriever dependencies.

        Args:
            vector_store: Vector store manager used for semantic retrieval.
        """

        self._vector_store = vector_store
        self._collection_name = "syllabus_chunks"
        self._bootstrapped_signatures: set[str] = set()

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        fallback_source_text: str | None = None,
    ) -> str:
        """Retrieve ranked context via backward-compatible API."""

        return self.retrieve_ranked_context(
            query=query,
            top_k=top_k,
            fallback_source_text=fallback_source_text,
        )

    def retrieve_ranked_context(
        self,
        query: str,
        top_k: int = 5,
        fallback_source_text: str | None = None,
    ) -> str:
        """Retrieve and merge top-k semantically similar chunks."""

        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        self._try_bootstrap_collection_from_source(fallback_source_text=fallback_source_text)

        try:
            candidate_chunks = self._vector_store.search(
                collection_name=self._collection_name,
                query=query,
                top_k=top_k,
            )
        except VectorStoreError as exc:
            fallback_context = self._build_fallback_context(
                query=query,
                fallback_source_text=fallback_source_text,
            )
            LOGGER.error(
                "RAG_SYSTEM_DEGRADED flag=true collection_name='%s' error_type='%s'",
                self._collection_name,
                type(exc).__name__,
                extra={
                    "metric": "rag_fallback_count",
                    "component": "context_retriever",
                },
            )
            LOGGER.warning(
                (
                    "Context retrieval fallback activated. vector_context_fallback_used=%s "
                    "collection_name='%s' error_type='%s' fallback_reason='%s'"
                ),
                True,
                self._collection_name,
                type(exc).__name__,
                "vector_store_error",
            )
            return fallback_context

        if not candidate_chunks:
            fallback_context = self._build_fallback_context(
                query=query,
                fallback_source_text=fallback_source_text,
            )
            LOGGER.warning(
                (
                    "Context retrieval fallback activated. vector_context_fallback_used=%s "
                    "collection_name='%s' error_type='%s' fallback_reason='%s'"
                ),
                True,
                self._collection_name,
                "none",
                "empty_vector_results",
            )
            return fallback_context

        merged_context = self._merge_chunks(chunks=candidate_chunks)
        LOGGER.info(
            "Context retrieval successful. selected_chunks=%s merged_length=%s",
            len(candidate_chunks),
            len(merged_context),
        )
        LOGGER.info(
            (
                "Context retrieval status. vector_context_fallback_used=%s "
                "collection_name='%s' error_type='%s' fallback_reason='%s'"
            ),
            False,
            self._collection_name,
            "none",
            "vector_search_success",
        )
        return merged_context

    def _try_bootstrap_collection_from_source(self, fallback_source_text: str | None) -> None:
        """Index fallback source text into vector store for semantic retrieval."""

        if fallback_source_text is None:
            return
        normalized_source = " ".join(fallback_source_text.split()).strip()
        if not normalized_source:
            return

        source_signature = hashlib.sha1(normalized_source.encode("utf-8")).hexdigest()
        if source_signature in self._bootstrapped_signatures:
            return

        chunks = self._chunk_text(normalized_source)
        if not chunks:
            return

        metadatas = [
            {
                "source_signature": source_signature,
                "chunk_index": index,
                "source": "request_fallback_text",
            }
            for index, _ in enumerate(chunks)
        ]
        try:
            self._vector_store.add_documents(
                collection_name=self._collection_name,
                documents=chunks,
                metadatas=metadatas,
            )
            self._bootstrapped_signatures.add(source_signature)
            LOGGER.info(
                (
                    "Vector collection bootstrap completed. collection_name='%s' "
                    "chunk_count=%s source_signature='%s'"
                ),
                self._collection_name,
                len(chunks),
                source_signature,
            )
        except VectorStoreError as exc:
            LOGGER.warning(
                (
                    "Vector collection bootstrap failed. collection_name='%s' "
                    "error_type='%s' reason='%s'"
                ),
                self._collection_name,
                type(exc).__name__,
                str(exc),
            )

    @staticmethod
    def _chunk_text(source_text: str) -> list[str]:
        """Split source text into overlapping fixed-size chunks."""

        if not source_text:
            return []

        chunks: list[str] = []
        step = max(_BOOTSTRAP_CHUNK_SIZE - _BOOTSTRAP_CHUNK_OVERLAP, 1)
        for start in range(0, len(source_text), step):
            chunk = source_text[start:start + _BOOTSTRAP_CHUNK_SIZE].strip()
            if not chunk:
                continue
            chunks.append(chunk)
            if len(chunks) >= _BOOTSTRAP_MAX_CHUNKS:
                break
        return chunks

    @staticmethod
    def _merge_chunks(chunks: list[str]) -> str:
        """Merge chunk list into a single context string."""

        return "\n\n".join(chunk.strip() for chunk in chunks if chunk.strip())

    def _build_fallback_context(self, query: str, fallback_source_text: str | None) -> str:
        """Build deterministic fallback context when vector retrieval is unavailable."""

        source = fallback_source_text if fallback_source_text is not None else query
        normalized = " ".join(source.split()).strip()
        if not normalized:
            normalized = query.strip()
        if len(normalized) <= _FALLBACK_CONTEXT_MAX_LENGTH:
            return normalized
        return normalized[:_FALLBACK_CONTEXT_MAX_LENGTH]
