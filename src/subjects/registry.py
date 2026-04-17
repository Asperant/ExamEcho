"""Subject strategy registry for resolving behavior by `SubjectType`."""

from __future__ import annotations

from src.models.domain import SubjectType
from src.subjects.base_strategy import BaseSubjectStrategy, GeneralSubjectStrategy
from src.subjects.mathematics_strategy import MathematicsSubjectStrategy
from src.subjects.software_strategy import SoftwareSubjectStrategy


def get_subject_strategy(subject: SubjectType) -> BaseSubjectStrategy:
    """Return strategy implementation for the given subject.

    Args:
        subject: Subject type used to resolve behavior strategy.

    Returns:
        Subject-specific strategy instance.
    """

    if subject == SubjectType.SOFTWARE:
        return SoftwareSubjectStrategy()
    if subject == SubjectType.MATHEMATICS:
        return MathematicsSubjectStrategy()
    return GeneralSubjectStrategy()
