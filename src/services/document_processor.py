"""Text chunking utilities for RAG-ready document ingestion pipelines."""

from __future__ import annotations


class DocumentProcessor:
    """Stateless processor that splits long text into overlap-aware chunks."""

    def chunk_text(self, raw_text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
        """Split input text into context-preserving chunks.

        This method is intentionally simple and deterministic so it can be
        replaced later with advanced splitters (for example, recursive
        splitters) without changing its public contract.

        Args:
            raw_text: Source text to split into chunks.
            chunk_size: Maximum character length for each chunk.
            overlap: Number of trailing characters to carry into the next chunk.

        Returns:
            A list of non-empty text chunks.

        Raises:
            ValueError: If `raw_text` is empty, `chunk_size` is not positive,
                `overlap` is negative, or `chunk_size` is less than or equal to
                `overlap`.
        """

        if not raw_text.strip():
            raise ValueError("raw_text must not be empty.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if overlap < 0:
            raise ValueError("overlap must be greater than or equal to 0.")
        if chunk_size <= overlap:
            raise ValueError("chunk_size must be greater than overlap.")

        text = raw_text.strip()
        text_length = len(text)
        step = chunk_size - overlap
        chunks: list[str] = []

        start = 0
        while start < text_length:
            tentative_end = min(start + chunk_size, text_length)
            end = tentative_end

            if tentative_end < text_length:
                end = self._find_split_boundary(text=text, start=start, tentative_end=tentative_end)

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = end - overlap
            if next_start <= start:
                next_start = start + step
            start = next_start

        return chunks

    @staticmethod
    def _find_split_boundary(text: str, start: int, tentative_end: int) -> int:
        """Find the best split point near the tentative end position.

        Args:
            text: Full source text.
            start: Current chunk start index.
            tentative_end: Preferred chunk end index based on size limit.

        Returns:
            A split index greater than `start` and less than or equal to
            `tentative_end`.
        """

        punctuation_marks = ".!?;\n"

        for index in range(tentative_end, start, -1):
            if text[index - 1] in punctuation_marks:
                return index

        for index in range(tentative_end, start, -1):
            if text[index - 1].isspace():
                return index

        return tentative_end
