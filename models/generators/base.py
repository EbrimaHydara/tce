"""Common interface for optional distractor generators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping


class DistractorGenerator(ABC):
    """Base class for reproducibility-only distractor generators."""

    prompt_version = "unknown"

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate(self, annotation: str, *, seed: int | None = None) -> dict[str, str]:
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_id(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def revision(self) -> str:
        raise NotImplementedError
