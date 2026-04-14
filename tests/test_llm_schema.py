from kislis_agent.llm import _try_parse_json_object, _validate_decision


def test_parse_json_embedded() -> None:
    payload = _try_parse_json_object('text {"action":"chat","arguments":{},"reply":"ok"} end')
    assert payload is not None
    assert payload["action"] == "chat"


def test_validate_decision_success() -> None:
    decision = _validate_decision(
        {
            "action": "web_search",
            "arguments": {"query": "weather"},
            "reply": "Сейчас посмотрю.",
            "confidence": 0.8,
            "risky": False,
        }
    )
    assert decision is not None
    assert decision.action == "web_search"
    assert decision.confidence == 0.8


def test_validate_decision_fail_on_unknown_action() -> None:
    decision = _validate_decision(
        {"action": "delete_all", "arguments": {}, "reply": "nope"}
    )
    assert decision is None

