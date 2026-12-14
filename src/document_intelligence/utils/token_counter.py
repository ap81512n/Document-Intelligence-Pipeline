from functools import lru_cache

import tiktoken


@lru_cache(maxsize=16)
def get_encoding(model: str) -> tiktoken.Encoding:
    """Return the tokenizer associated with an OpenAI model."""

    try:
        return tiktoken.encoding_for_model(model)

    except KeyError as exc:
        raise ValueError(f"No tokenizer configured for model: {model}") from exc


class TokenCounter:
    """Count text tokens using a model-specific tokenizer."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.encoding = get_encoding(model)

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the supplied text."""

        return len(self.encoding.encode_ordinary(text))

    def fits_budget(
        self,
        text: str,
        max_tokens: int,
    ) -> bool:
        """Check whether text fits an allocated token budget."""

        if max_tokens <= 0:
            raise ValueError("Token budget must be greater than zero")

        return self.count_tokens(text) <= max_tokens
