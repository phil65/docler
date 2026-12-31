"""Data models for document representation."""

from contextlib import AsyncExitStack
import importlib.util
from types import UnionType
from typing import TYPE_CHECKING, Any, ClassVar, Self, Union, cast, get_args, get_origin

from pydantic import BaseModel

from docler.log import get_logger


if TYPE_CHECKING:
    from docler_config.provider import ProviderConfig

_MISSING = object()


def _accepts_none(annotation: Any) -> bool:
    if annotation is Any or annotation is type(None):
        return True
    origin = get_origin(annotation)
    return origin in (Union, UnionType) and type(None) in get_args(annotation)


class BaseProvider[TConfig: BaseModel]:
    """Base class for configurable providers."""

    Config: ClassVar[type[ProviderConfig]]
    REQUIRED_PACKAGES: ClassVar[set[str]] = set()
    """Packages required for this converter."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.logger = get_logger(__name__)
        self.exit_stack = AsyncExitStack()

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Async context manager exit."""

    @classmethod
    def get_available_providers(cls) -> list[type[Self]]:
        """Get a list of available provider classes."""
        return [kls for kls in cls.__subclasses__() if kls.has_required_packages()]

    @classmethod
    def has_required_packages(cls) -> bool:
        """Check if all required packages are available.

        Returns:
            True if all required packages are installed, False otherwise
        """
        for package in cls.REQUIRED_PACKAGES:
            if not importlib.util.find_spec(package.replace("-", "_")):
                return False
        return True

    @classmethod
    def from_config(cls, config: TConfig) -> BaseProvider[TConfig]:
        """Create an instance of the provider from a configuration object."""
        return cast("BaseProvider[TConfig]", cast("ProviderConfig", config).get_provider())

    def to_config(self) -> TConfig:
        """Extract configuration from the provider instance."""
        values: dict[str, Any] = {}
        for name, field in self.Config.model_fields.items():
            if name == "type":
                continue
            value = getattr(self, name, _MISSING)
            if value is _MISSING:
                continue
            if value is None and not _accepts_none(field.annotation):
                continue
            values[name] = value
        return cast("TConfig", self.Config(**values))


if __name__ == "__main__":
    from docler_config.chunker_configs import BaseChunkerConfig

    test = BaseChunkerConfig.resolve_type("")
