import pytest

from document_intelligence.utils.token_counter import (
    TokenCounter,
    get_encoding,
)


@pytest.fixture
def counter() -> TokenCounter:
    return TokenCounter("gpt-4o-mini")


def test_empty_text(counter: TokenCounter) -> None:
    assert counter.count_tokens("") == 0


def test_non_empty_text(counter: TokenCounter) -> None:
    text = "This contract automatically renews."

    assert counter.count_tokens(text) > 0


def test_known_token_count(counter: TokenCounter) -> None:
    assert counter.count_tokens("hello") == 1


def test_consistent_token_count(counter: TokenCounter) -> None:
    text = "This agreement expires in December."

    assert counter.count_tokens(text) == counter.count_tokens(text)


def test_text_fits_budget(counter: TokenCounter) -> None:
    text = "This is a legal contract."

    assert counter.fits_budget(text, 100) is True


def test_text_exceeds_budget(counter: TokenCounter) -> None:
    text = "This is a commercial legal contract."

    assert counter.fits_budget(text, 1) is False


def test_exact_budget_boundary(counter: TokenCounter) -> None:
    text = "This agreement shall renew annually."

    token_count = counter.count_tokens(text)

    assert counter.fits_budget(text, token_count) is True


@pytest.mark.parametrize("budget", [0, -1])
def test_invalid_budget(
    counter: TokenCounter,
    budget: int,
) -> None:
    with pytest.raises(ValueError):
        counter.fits_budget("Contract", budget)


def test_special_token_text(counter: TokenCounter) -> None:
    text = "Contract contains <|endoftext|> as literal text."

    assert counter.count_tokens(text) > 0


def test_unsupported_model() -> None:
    with pytest.raises(ValueError):
        TokenCounter("unsupported-model-xyz")


def test_encoding_cache() -> None:
    first = get_encoding("gpt-4o-mini")
    second = get_encoding("gpt-4o-mini")

    assert first is second
