"""State model for policy-driven adaptive decision workflows."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_INITIAL_EPSILON: float = 0.30
_EPSILON_DECAY_RATE: float = 0.995
_MIN_EPSILON: float = 0.05


class PolicyState(BaseModel):
    """Mutable user-level state container for policy decisions.

    Attributes:
        user_id: User identifier that owns this policy state.
        last_action: Most recently selected policy action.
        last_topic: Topic associated with the most recent action.
        last_difficulty: Difficulty level associated with the most recent action.
        last_reward: Last observed reward signal in range [0.0, 1.0].
        step_count: Number of decision steps processed so far.
        epsilon: Current exploration probability for epsilon-greedy decisions.
    """

    model_config = ConfigDict(strict=True, extra="forbid", validate_assignment=True)

    user_id: NonEmptyStr = Field(..., description="User identifier for this policy state.")
    last_action: NonEmptyStr | None = Field(
        default=None,
        description="Most recent policy action name.",
    )
    last_topic: NonEmptyStr | None = Field(
        default=None,
        description="Most recent topic selected by the policy.",
    )
    last_difficulty: Annotated[int, Field(ge=1, le=10)] | None = Field(
        default=None,
        description="Most recent difficulty level selected by the policy.",
    )
    last_reward: Annotated[float, Field(ge=0.0, le=1.0)] | None = Field(
        default=None,
        description="Most recent normalized reward signal.",
    )
    step_count: Annotated[int, Field(ge=0)] = Field(
        default=0,
        description="Total number of processed policy steps.",
    )
    epsilon: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=_INITIAL_EPSILON,
        description="Current epsilon value for epsilon-greedy exploration.",
    )

    def increment_step(self) -> None:
        """Increment internal decision step counter by one."""

        self.step_count += 1

    def decay_epsilon(self) -> float:
        """Compute and apply epsilon decay based on current step count.

        Formula: epsilon = max(MIN_EPSILON, INITIAL_EPSILON * DECAY_RATE ^ step_count)

        Returns:
            The updated epsilon value after decay.
        """

        decayed = _INITIAL_EPSILON * (_EPSILON_DECAY_RATE ** self.step_count)
        self.epsilon = max(_MIN_EPSILON, decayed)
        return self.epsilon

    def update_action(self, action: str, topic: str, difficulty: int) -> None:
        """Update latest action context for the policy state.

        Args:
            action: Selected action name.
            topic: Selected topic name.
            difficulty: Selected difficulty level in range [1, 10].
        """

        self.last_action = action
        self.last_topic = topic
        self.last_difficulty = difficulty
