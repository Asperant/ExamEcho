"""In-memory repository for user-scoped policy states."""

from __future__ import annotations

import logging
from threading import Lock

from src.services.policy_state import PolicyState

LOGGER = logging.getLogger(__name__)


class PolicyStateRepository:
    """Thread-safe in-memory repository for `PolicyState` objects."""

    def __init__(self) -> None:
        """Initialize internal state storage."""

        self._states: dict[str, PolicyState] = {}
        self._lock = Lock()

    def get_or_create(self, user_id: str) -> PolicyState:
        """Return user state, creating it lazily when missing.

        Args:
            user_id: User identifier.

        Returns:
            Existing or newly created `PolicyState`.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            existing_state = self._states.get(normalized_user_id)
            if existing_state is not None:
                return existing_state

            created_state = PolicyState(user_id=normalized_user_id)
            self._states[normalized_user_id] = created_state
            LOGGER.info("PolicyState created for user_id='%s'.", normalized_user_id)
            return created_state

    def update(self, state: PolicyState) -> None:
        """Replace cached policy state for a user.

        Args:
            state: Updated policy state object.
        """

        normalized_user_id = self._normalize_user_id(state.user_id)
        with self._lock:
            self._states[normalized_user_id] = state
        LOGGER.info("PolicyState updated for user_id='%s'.", normalized_user_id)

    def reset(self, user_id: str) -> None:
        """Reset policy state for a user.

        Args:
            user_id: User identifier.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            existed = normalized_user_id in self._states
            self._states.pop(normalized_user_id, None)
        if existed:
            LOGGER.info("PolicyState reset for user_id='%s'.", normalized_user_id)
        else:
            LOGGER.info("PolicyState reset skipped (not found) for user_id='%s'.", normalized_user_id)

    @staticmethod
    def _normalize_user_id(user_id: str) -> str:
        """Normalize and validate user identifier.

        Args:
            user_id: Raw user identifier.

        Returns:
            Normalized non-empty user identifier.

        Raises:
            ValueError: If user identifier is empty.
        """

        normalized = user_id.strip()
        if not normalized:
            raise ValueError("user_id must not be empty.")
        return normalized


_POLICY_STATE_REPOSITORY_SINGLETON: PolicyStateRepository | None = None
_POLICY_STATE_REPOSITORY_SINGLETON_LOCK = Lock()


def get_policy_state_repository() -> PolicyStateRepository:
    """Return global singleton instance of `PolicyStateRepository`.

    Returns:
        Shared repository instance suitable for process-wide reuse.
    """

    global _POLICY_STATE_REPOSITORY_SINGLETON

    if _POLICY_STATE_REPOSITORY_SINGLETON is not None:
        return _POLICY_STATE_REPOSITORY_SINGLETON

    with _POLICY_STATE_REPOSITORY_SINGLETON_LOCK:
        if _POLICY_STATE_REPOSITORY_SINGLETON is None:
            _POLICY_STATE_REPOSITORY_SINGLETON = PolicyStateRepository()
            LOGGER.info("PolicyStateRepository singleton initialized.")
        return _POLICY_STATE_REPOSITORY_SINGLETON
