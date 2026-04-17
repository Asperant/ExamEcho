"""Subject strategy abstractions and concrete implementations."""

from src.subjects.base_strategy import (
    BaseSubjectStrategy,
    DynamicRules,
    GeneralSubjectStrategy,
    PerformanceProvider,
)
from src.subjects.mathematics_strategy import MathematicsSubjectStrategy
from src.subjects.registry import get_subject_strategy
from src.subjects.software_strategy import SoftwareSubjectStrategy

__all__ = [
    "BaseSubjectStrategy",
    "DynamicRules",
    "GeneralSubjectStrategy",
    "PerformanceProvider",
    "MathematicsSubjectStrategy",
    "SoftwareSubjectStrategy",
    "get_subject_strategy",
]
