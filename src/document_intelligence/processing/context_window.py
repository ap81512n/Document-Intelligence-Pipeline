"""Token-aware context-window budget management for document extraction."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_intelligence.utils.token_counter import TokenCounter


class ContextWindowExceededError(ValueError):
    """Raised when extraction content would exceed the configured model context."""


class ContextWindowConfig(BaseModel):
    """Model context size and non-document token reservations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    max_context_tokens: int = Field(gt=0)
    instruction_reserve_tokens: int = Field(default=1_000, ge=0)
    schema_reserve_tokens: int = Field(default=1_000, ge=0)
    output_reserve_tokens: int = Field(default=2_000, ge=0)
    safety_margin_tokens: int = Field(default=256, ge=0)

    @model_validator(mode="after")
    def validate_reservations(self) -> "ContextWindowConfig":
        """Ensure reserved tokens leave some room for document input."""
        if self.reserved_tokens >= self.max_context_tokens:
            raise ValueError("context reservations must be smaller than max_context_tokens")
        return self

    @property
    def reserved_tokens(self) -> int:
        """Return the configured non-document context reservation."""
        return (
            self.instruction_reserve_tokens
            + self.schema_reserve_tokens
            + self.output_reserve_tokens
            + self.safety_margin_tokens
        )


class ContextWindowUsage(BaseModel):
    """Breakdown of estimated request use against the configured model limit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content_tokens: int = Field(ge=0)
    instruction_tokens: int = Field(ge=0)
    schema_tokens: int = Field(ge=0)
    reserved_output_tokens: int = Field(ge=0)
    safety_margin_tokens: int = Field(ge=0)
    total_reserved_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    max_context_tokens: int = Field(gt=0)

    @property
    def fits(self) -> bool:
        """Whether the estimated request fits the model context window."""
        return self.total_tokens <= self.max_context_tokens


class ContextWindowManager:
    """Count and budget extraction prompts without exceeding model limits."""

    def __init__(
        self,
        config: ContextWindowConfig,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.config = config
        self.token_counter = token_counter or TokenCounter(config.model)

    @property
    def content_token_budget(self) -> int:
        """Maximum document tokens after configured reservations."""
        return self.config.max_context_tokens - self.config.reserved_tokens

    def count_tokens(self, text: str) -> int:
        """Count tokens using the configured model's tokenizer."""
        return self.token_counter.count_tokens(text)

    def available_content_tokens(
        self,
        instructions: str = "",
        schema: str = "",
    ) -> int:
        """Return content capacity using actual instructions/schema or larger reserves."""
        instruction_tokens = max(
            self.config.instruction_reserve_tokens,
            self.count_tokens(instructions),
        )
        schema_tokens = max(
            self.config.schema_reserve_tokens,
            self.count_tokens(schema),
        )
        reserved = (
            instruction_tokens
            + schema_tokens
            + self.config.output_reserve_tokens
            + self.config.safety_margin_tokens
        )
        return max(0, self.config.max_context_tokens - reserved)

    def estimate_usage(
        self,
        content: str,
        instructions: str = "",
        schema: str = "",
    ) -> ContextWindowUsage:
        """Estimate request tokens plus all output/safety reservations."""
        content_tokens = self.count_tokens(content)
        instruction_tokens = max(
            self.config.instruction_reserve_tokens,
            self.count_tokens(instructions),
        )
        schema_tokens = max(
            self.config.schema_reserve_tokens,
            self.count_tokens(schema),
        )
        reserved = (
            instruction_tokens
            + schema_tokens
            + self.config.output_reserve_tokens
            + self.config.safety_margin_tokens
        )
        return ContextWindowUsage(
            content_tokens=content_tokens,
            instruction_tokens=instruction_tokens,
            schema_tokens=schema_tokens,
            reserved_output_tokens=self.config.output_reserve_tokens,
            safety_margin_tokens=self.config.safety_margin_tokens,
            total_reserved_tokens=reserved,
            total_tokens=content_tokens + reserved,
            max_context_tokens=self.config.max_context_tokens,
        )

    def fits(
        self,
        content: str,
        instructions: str = "",
        schema: str = "",
    ) -> bool:
        """Check whether content and reservations fit the configured context."""
        return self.estimate_usage(content, instructions, schema).fits

    def ensure_fits(
        self,
        content: str,
        instructions: str = "",
        schema: str = "",
    ) -> ContextWindowUsage:
        """Return usage or raise an informative context overflow error."""
        usage = self.estimate_usage(content, instructions, schema)
        if not usage.fits:
            raise ContextWindowExceededError(
                f"Request requires {usage.total_tokens} tokens, exceeding the "
                f"{usage.max_context_tokens}-token context limit"
            )
        return usage