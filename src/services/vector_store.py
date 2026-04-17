"""ChromaDB-backed vector store manager with embedding-based cosine search."""

from __future__ import annotations

import importlib.metadata
import logging
import math
import os
import sys
from typing import Any
from uuid import uuid4

import chromadb
from chromadb.api.models.Collection import Collection

LOGGER = logging.getLogger(__name__)
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MetadataValue = str | int | float | bool


class VectorStoreError(Exception):
    """Raised when vector store operations fail."""


class VectorStoreManager:
    """Manage document storage and real embedding search with ChromaDB."""

    def __init__(self, persistent_path: str, strict_mode: bool = False) -> None:
        """Initialize a persistent ChromaDB client.

        Args:
            persistent_path: Filesystem path where ChromaDB data is stored.
            strict_mode: Whether semantic-retrieval misconfiguration should
                raise immediately and fail startup.

        Raises:
            VectorStoreError: If the persistent client cannot be created.
        """

        try:
            self._client = chromadb.PersistentClient(path=persistent_path)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to initialize ChromaDB persistent client at '{persistent_path}'."
            ) from exc
        self._strict_mode = strict_mode
        self._embedding_model = None
        self._sentence_transformer_class = None
        self._embedding_model_initialized = False
        self._semantic_search_enabled = False
        self._rag_disabled_reason: str | None = None
        self._sentence_transformers_import_ok = False
        self._sentence_transformers_version: str | None = None
        self._hf_token_configured = False
        self._last_search_status: dict[str, Any] = {
            "vector_search_executed": False,
            "vector_results_found": False,
            "rag_mode": "fallback-only",
            "reason": "not_run",
        }
        self._initialize_embedding_runtime()

    @property
    def is_semantic_search_enabled(self) -> bool:
        """Whether semantic retrieval is active and usable."""

        return self._semantic_search_enabled

    def get_runtime_diagnostics(self) -> dict[str, Any]:
        """Return runtime diagnostics for startup/request observability."""

        return {
            "python_executable": sys.executable,
            "strict_mode": self._strict_mode,
            "sentence_transformers_import_ok": self._sentence_transformers_import_ok,
            "sentence_transformers_version": self._sentence_transformers_version,
            "semantic_retrieval_active": self._semantic_search_enabled,
            "rag_disabled_reason": self._rag_disabled_reason,
            "embedding_model_name": _EMBEDDING_MODEL_NAME,
            "hf_token_configured": self._hf_token_configured,
        }

    def get_last_search_status(self) -> dict[str, Any]:
        """Return latest per-request vector search outcome metadata."""

        return dict(self._last_search_status)

    def add_documents(
        self,
        collection_name: str,
        documents: list[str],
        metadatas: list[dict[str, MetadataValue]] | None = None,
    ) -> None:
        """Add documents into a target collection with generated embeddings.

        Args:
            collection_name: Collection where documents will be stored.
            documents: Text documents to persist.
            metadatas: Optional metadata records aligned by index with `documents`.

        Raises:
            ValueError: If inputs are invalid.
            VectorStoreError: If collection access or upsert operation fails.
        """

        if not collection_name.strip():
            raise ValueError("collection_name must not be empty.")
        if not documents:
            raise ValueError("documents must not be empty.")
        if metadatas is not None and len(metadatas) != len(documents):
            raise ValueError("metadatas length must match documents length.")

        normalized_documents = [document.strip() for document in documents]
        if any(not document for document in normalized_documents):
            raise ValueError("documents must not contain empty strings.")

        if metadatas is None:
            payload_metadatas: list[dict[str, MetadataValue]] = [{} for _ in normalized_documents]
        else:
            payload_metadatas = metadatas

        ids = [str(uuid4()) for _ in normalized_documents]
        self._ensure_semantic_search_available()
        embeddings = self._embed_texts(normalized_documents)
        if len(embeddings) != len(normalized_documents):
            raise VectorStoreError("Failed to generate embeddings for all documents.")

        try:
            collection = self._client.get_or_create_collection(name=collection_name)
            collection.upsert(
                ids=ids,
                documents=normalized_documents,
                embeddings=embeddings,
                metadatas=payload_metadatas,
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to add documents into collection '{collection_name}'."
            ) from exc

    def search(self, collection_name: str, query: str, top_k: int = 3) -> list[str]:
        """Search for semantically similar documents using cosine similarity.

        Args:
            collection_name: Collection to query.
            query: User query for semantic similarity search.
            top_k: Maximum number of similar documents to return.

        Returns:
            A list of matched documents ordered by cosine similarity.

        Raises:
            ValueError: If inputs are invalid.
            VectorStoreError: If collection lookup or query execution fails.
        """

        if not collection_name.strip():
            raise ValueError("collection_name must not be empty.")
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        self._ensure_semantic_search_available()
        query_embedding = self._embed_text(query)
        if query_embedding is None:
            self._update_last_search_status(
                vector_search_executed=True,
                vector_results_found=False,
                reason="query_embedding_unavailable",
            )
            raise VectorStoreError("Failed to generate query embedding for semantic retrieval.")

        try:
            collection = self._get_collection(collection_name=collection_name)
            results = collection.get(include=["documents", "embeddings"])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to execute semantic search in collection '{collection_name}'."
            ) from exc

        scored_documents = self._score_documents_by_cosine(
            results=results,
            query_embedding=query_embedding,
        )
        if not scored_documents:
            query_fallback_documents = self._query_documents_via_chroma(
                collection=collection,
                query_embedding=query_embedding,
                top_k=top_k,
            )
            if query_fallback_documents:
                self._update_last_search_status(
                    vector_search_executed=True,
                    vector_results_found=True,
                    reason="vector_search_success_query_fallback",
                )
                return query_fallback_documents
            self._update_last_search_status(
                vector_search_executed=True,
                vector_results_found=False,
                reason="empty_vector_results",
            )
            return []

        scored_documents.sort(key=lambda item: item[1], reverse=True)
        self._update_last_search_status(
            vector_search_executed=True,
            vector_results_found=True,
            reason="vector_search_success",
        )
        return [document for document, _ in scored_documents[:top_k]]

    def _query_documents_via_chroma(
        self,
        collection: Collection,
        query_embedding: list[float],
        top_k: int,
    ) -> list[str]:
        """Fallback query path when direct embedding payload scoring is unavailable."""

        try:
            query_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents"],
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Chroma query fallback failed with %s.",
                type(exc).__name__,
            )
            return []

        documents_payload = query_results.get("documents")
        if not isinstance(documents_payload, list):
            return []

        flattened_documents: list[str] = []
        for node in documents_payload:
            if isinstance(node, str):
                normalized = node.strip()
                if normalized:
                    flattened_documents.append(normalized)
                continue
            if isinstance(node, list):
                for child in node:
                    if isinstance(child, str):
                        normalized = child.strip()
                        if normalized:
                            flattened_documents.append(normalized)

        deduplicated_documents = list(dict.fromkeys(flattened_documents))
        if len(deduplicated_documents) > top_k:
            return deduplicated_documents[:top_k]
        return deduplicated_documents

    def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[str],
        metadatas: list[dict[str, MetadataValue]] | None = None,
    ) -> None:
        """Backward-compatible alias for `add_documents`."""

        self.add_documents(
            collection_name=collection_name,
            documents=chunks,
            metadatas=metadatas,
        )

    def search_similar(self, collection_name: str, query: str, top_k: int = 3) -> list[str]:
        """Backward-compatible alias for `search`."""

        return self.search(collection_name=collection_name, query=query, top_k=top_k)

    def list_chunks(self, collection_name: str) -> list[str]:
        """Return all chunk documents stored in a collection.

        Args:
            collection_name: Collection name to read from.

        Returns:
            Ordered list of non-empty chunk documents.

        Raises:
            ValueError: If `collection_name` is invalid.
            VectorStoreError: If collection access fails.
        """

        if not collection_name.strip():
            raise ValueError("collection_name must not be empty.")

        try:
            collection = self._get_collection(collection_name=collection_name)
            results = collection.get(include=["documents"])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to list chunks from collection '{collection_name}'."
            ) from exc

        documents = results.get("documents")
        if not documents:
            return []

        if all(isinstance(document, str) for document in documents):
            return [document for document in documents if document]

        flattened: list[str] = []
        for batch in documents:
            if isinstance(batch, str):
                if batch:
                    flattened.append(batch)
                continue
            if isinstance(batch, list):
                flattened.extend(
                    document
                    for document in batch
                    if isinstance(document, str) and document
                )
        return flattened

    def _get_collection(self, collection_name: str) -> Collection:
        """Get an existing collection by name.

        Args:
            collection_name: Target collection name.

        Returns:
            The resolved ChromaDB collection.

        Raises:
            VectorStoreError: If the collection does not exist or cannot be loaded.
        """

        try:
            return self._client.get_collection(name=collection_name)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Collection '{collection_name}' does not exist or is unavailable."
            ) from exc

    def _score_documents_by_cosine(
        self,
        results: dict[str, Any],
        query_embedding: list[float],
    ) -> list[tuple[str, float]]:
        """Pair documents with cosine scores against the query embedding."""

        documents_payload = results.get("documents")
        embeddings_payload = results.get("embeddings")
        if not isinstance(documents_payload, list) or not isinstance(embeddings_payload, list):
            return []

        scored: list[tuple[str, float]] = []
        for document_node, embedding_node in zip(documents_payload, embeddings_payload, strict=False):
            scored.extend(self._iter_scored_pairs(document_node, embedding_node, query_embedding))
        return scored

    def _iter_scored_pairs(
        self,
        document_node: Any,
        embedding_node: Any,
        query_embedding: list[float],
    ) -> list[tuple[str, float]]:
        """Recursively extract scored `(document, cosine_similarity)` pairs."""

        if isinstance(document_node, str):
            document = document_node.strip()
            embedding = self._to_float_vector(embedding_node)
            if not document or embedding is None:
                return []
            score = self._cosine_similarity(vector_a=query_embedding, vector_b=embedding)
            return [(document, score)]

        if isinstance(document_node, list) and isinstance(embedding_node, list):
            pairs: list[tuple[str, float]] = []
            for child_document, child_embedding in zip(document_node, embedding_node, strict=False):
                pairs.extend(self._iter_scored_pairs(child_document, child_embedding, query_embedding))
            return pairs

        return []

    def _embed_text(self, text: str) -> list[float] | None:
        """Embed a single query/document text."""

        vectors = self._embed_texts([text])
        if not vectors:
            return None
        return vectors[0]

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed text list using sentence-transformers."""

        if not texts:
            return []

        model = self._get_embedding_model()
        if model is None:
            raise VectorStoreError("Embedding model is not initialized for semantic retrieval.")

        try:
            encoded = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Embedding encode failed for %s texts using model '%s': %s",
                len(texts),
                _EMBEDDING_MODEL_NAME,
                type(exc).__name__,
            )
            return []

        vectors: list[list[float]] = []
        for vector in encoded:
            normalized = self._to_float_vector(vector)
            if normalized is None:
                continue
            vectors.append(normalized)
        return vectors

    def _get_embedding_model(self):  # noqa: ANN202
        """Initialize sentence-transformer model lazily and cache it."""

        if self._embedding_model_initialized:
            return self._embedding_model

        self._initialize_embedding_runtime()
        return self._embedding_model

    def _initialize_embedding_runtime(self) -> None:
        """Initialize sentence-transformers import and embedding model once."""

        if self._embedding_model_initialized:
            return

        self._embedding_model_initialized = True
        self._sentence_transformers_version = self._resolve_sentence_transformers_version()

        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            self._sentence_transformers_import_ok = False
            self._semantic_search_enabled = False
            self._rag_disabled_reason = "sentence_transformers_module_not_found"
            self._update_last_search_status(
                vector_search_executed=False,
                vector_results_found=False,
                reason=self._rag_disabled_reason,
            )
            LOGGER.error(
                (
                    "Vector store startup diagnostics: sentence-transformers import failed "
                    "with ModuleNotFoundError. python_executable='%s' package_version='%s' strict_mode=%s"
                ),
                sys.executable,
                self._sentence_transformers_version or "unknown",
                self._strict_mode,
            )
            if self._strict_mode:
                raise VectorStoreError(
                    "sentence-transformers import failed with ModuleNotFoundError in strict mode. "
                    f"python_executable='{sys.executable}'."
                ) from exc
            LOGGER.warning("Semantic retrieval disabled; non-strict mode will use fallback-only retrieval.")
            return
        except Exception as exc:  # noqa: BLE001
            self._sentence_transformers_import_ok = False
            self._semantic_search_enabled = False
            self._rag_disabled_reason = f"sentence_transformers_import_error:{type(exc).__name__}"
            self._update_last_search_status(
                vector_search_executed=False,
                vector_results_found=False,
                reason=self._rag_disabled_reason,
            )
            LOGGER.exception(
                (
                    "Vector store startup diagnostics: sentence-transformers import failed. "
                    "python_executable='%s' package_version='%s' strict_mode=%s"
                ),
                sys.executable,
                self._sentence_transformers_version or "unknown",
                self._strict_mode,
            )
            if self._strict_mode:
                raise VectorStoreError(
                    "sentence-transformers import failed in strict mode. "
                    f"python_executable='{sys.executable}'."
                ) from exc
            LOGGER.warning("Semantic retrieval disabled; non-strict mode will use fallback-only retrieval.")
            return

        self._sentence_transformers_import_ok = True
        self._sentence_transformer_class = SentenceTransformer
        LOGGER.info(
            (
                "Vector store startup diagnostics: sentence-transformers import ok=%s "
                "python_executable='%s' package_version='%s' strict_mode=%s"
            ),
            self._sentence_transformers_import_ok,
            sys.executable,
            self._sentence_transformers_version or "unknown",
            self._strict_mode,
        )

        try:
            hf_token = (
                os.getenv("HF_TOKEN", "").strip()
                or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
            )
            model_init_kwargs: dict[str, str] = {}
            if hf_token:
                model_init_kwargs["token"] = hf_token
                self._hf_token_configured = True
            else:
                self._hf_token_configured = False
                LOGGER.warning(
                    (
                        "HF_TOKEN tanımlı değil. Hugging Face Hub istekleri anonim yapılacak; "
                        "indirme hızı ve rate limit etkilenebilir."
                    )
                )
            self._embedding_model = self._sentence_transformer_class(
                _EMBEDDING_MODEL_NAME,
                **model_init_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            self._embedding_model = None
            self._semantic_search_enabled = False
            self._rag_disabled_reason = f"embedding_model_init_failed:{type(exc).__name__}"
            self._update_last_search_status(
                vector_search_executed=False,
                vector_results_found=False,
                reason=self._rag_disabled_reason,
            )
            LOGGER.exception(
                "Failed to initialize embedding model '%s'. strict_mode=%s",
                _EMBEDDING_MODEL_NAME,
                self._strict_mode,
            )
            if self._strict_mode:
                raise VectorStoreError(
                    "Failed to initialize sentence-transformers embedding model in strict mode."
                ) from exc
            LOGGER.warning("Semantic retrieval disabled; non-strict mode will use fallback-only retrieval.")
            return

        self._semantic_search_enabled = True
        self._rag_disabled_reason = None
        LOGGER.info(
            "Semantic retrieval is ACTIVE. embedding_model='%s' strict_mode=%s",
            _EMBEDDING_MODEL_NAME,
            self._strict_mode,
        )

    def _ensure_semantic_search_available(self) -> None:
        """Ensure semantic retrieval runtime is ready or fail explicitly."""

        if self._semantic_search_enabled:
            return

        reason = self._rag_disabled_reason or "semantic_search_unavailable"
        self._update_last_search_status(
            vector_search_executed=False,
            vector_results_found=False,
            reason=reason,
        )
        raise VectorStoreError(f"Semantic search is disabled. reason='{reason}'.")

    def _update_last_search_status(
        self,
        *,
        vector_search_executed: bool,
        vector_results_found: bool,
        reason: str,
    ) -> None:
        """Persist request-level vector retrieval status for API reporting."""

        self._last_search_status = {
            "vector_search_executed": vector_search_executed,
            "vector_results_found": vector_results_found,
            "rag_mode": "vector-search" if vector_results_found else "fallback-only",
            "reason": reason,
        }

    @staticmethod
    def _resolve_sentence_transformers_version() -> str | None:
        """Resolve installed sentence-transformers version, if present."""

        try:
            return importlib.metadata.version("sentence-transformers")
        except importlib.metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _to_float_vector(raw_vector: Any) -> list[float] | None:
        """Convert an embedding payload to a float list."""

        if raw_vector is None:
            return None
        if hasattr(raw_vector, "tolist"):
            values = raw_vector.tolist()
        else:
            values = raw_vector

        if not isinstance(values, list):
            return None
        if not values:
            return None
        try:
            return [float(value) for value in values]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""

        if len(vector_a) != len(vector_b):
            return 0.0

        dot = sum(a * b for a, b in zip(vector_a, vector_b, strict=False))
        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        cosine = dot / (norm_a * norm_b)
        return min(max(cosine, -1.0), 1.0)
