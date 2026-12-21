import pytest

from doubao_work2api.context import estimate_request_tokens
from doubao_work2api.models import ChatCompletionRequest
from doubao_work2api.token_estimate import estimate_text_tokens


def test_empty_text_costs_nothing() -> None:
    assert estimate_text_tokens("") == 0


def test_ascii_uses_four_characters_per_token() -> None:
    assert estimate_text_tokens("a" * 400) == 100
    assert estimate_text_tokens("hello world!") == 3


def test_non_ascii_uses_two_thirds_of_a_token_per_character() -> None:
    assert estimate_text_tokens("豆包") == 2  # ceil(4 / 3)
    assert estimate_text_tokens("你好世界") == 3  # ceil(8 / 3)


def test_mixed_text_adds_both_contributions() -> None:
    # 40 ASCII chars -> 10 tokens, 30 CJK chars -> 20 tokens.
    text = "a" * 40 + "汉" * 30
    assert estimate_text_tokens(text) == 30


def test_non_empty_text_is_at_least_one_token() -> None:
    assert estimate_text_tokens("a") == 1
    assert estimate_text_tokens("豆") == 1


def test_non_string_is_rejected() -> None:
    with pytest.raises(TypeError):
        estimate_text_tokens(b"abc")  # type: ignore[arg-type]


def test_request_estimate_is_token_based_not_utf8_bytes() -> None:
    messages = [{"role": "user", "content": "豆包" * 1000}]
    request = ChatCompletionRequest(messages=messages)
    estimate = estimate_request_tokens(request)
    # Rendered prompt is "User: " + 2000 CJK chars: ceil(6/4 + 4000/3) = 1335
    # tokens, plus 8 tokens of per-message overhead. The old byte-based
    # estimate reported >6000.
    assert estimate == 1343
    assert estimate < 2000
