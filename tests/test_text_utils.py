from kislis_agent.text_utils import contains_wake_phrase, extract_command_after_wake


def test_contains_wake_phrase_ru() -> None:
    assert contains_wake_phrase("Привет Кислис", ["кислис"])


def test_contains_wake_phrase_typo() -> None:
    assert contains_wake_phrase("kyslis сделай заметку", ["kislis"])


def test_extract_command_after_wake() -> None:
    text = "кислис открой сайт openai.com"
    out = extract_command_after_wake(text, ["кислис"])
    assert out == "открой сайт openai com"

