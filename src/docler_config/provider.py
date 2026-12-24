"""Data models for document representation."""

from typing import Any, Self

from pydantic import (
    Field,
    HttpUrl,
    ModelWrapValidatorHandler,
    SecretStr,
    ValidationError,
    field_serializer,
    model_validator,
)
from pydantic_core import InitErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseSettings):
    """Base configuration for document converters."""

    type: str = Field(init=False)
    """Type discriminator for provider configs."""

    model_config = SettingsConfigDict(
        frozen=True,
        use_attribute_docstrings=True,
        extra="forbid",
        env_file_encoding="utf-8",
    )

    @classmethod
    def resolve_type(cls, name: str) -> type[Self]:  # type: ignore
        """Get a the config class of given type."""
        return next(kls for kls in cls.__subclasses__() if kls.model_fields["type"].default == name)

    @model_validator(mode="wrap")
    @classmethod
    def _accept_only_fields(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Refuse every key of validated data that isn't a field.

        Pydantic validates a dict by calling `__init__(**data)`, where pydantic-settings
        takes its own arguments (`_env_file`, `_cli_parse_args`, ...) before `extra="forbid"`
        sees them. Only code may pass those, not data. Runs for nested configs, too.
        """
        if isinstance(data, dict):
            # Lowercased: pydantic-settings matches field names case-insensitively.
            unknown = [k for k in data if str(k).lower() not in cls.model_fields]
            if unknown:
                errors = [
                    InitErrorDetails(type="extra_forbidden", loc=(str(k),), input=data[k])
                    for k in unknown
                ]
                raise ValidationError.from_exception_data(cls.__name__, errors)
        return handler(data)

    @field_serializer("*", when_used="json-unless-none")
    def serialize_special_types(self, v: Any, _info: Any) -> Any:
        match v:
            case SecretStr():
                return v.get_secret_value()
            case HttpUrl():
                return str(v)
            case _:
                return v

    def get_config_fields(self) -> dict[str, Any]:
        return self.model_dump(exclude={"type"}, mode="json")

    def get_provider(self) -> Any:
        """Get the provider instance."""
        raise NotImplementedError
