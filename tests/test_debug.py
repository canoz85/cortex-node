"""Shared raw LLM exchange logging contract."""

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.debug import _message_value, _response_value, log_llm_exchange, sanitize_raw_value


def test_plain_messages_keep_only_role_and_content():
    assert _message_value(HumanMessage(content="hello")) == {
        "role": "human",
        "content": "hello",
    }
    assert _message_value(SystemMessage(content="instructions")) == {
        "role": "system",
        "content": "instructions",
    }


def test_ai_message_preserves_structured_tool_calls():
    tool_calls = [{"name": "inspect", "args": {"path": "status"}, "id": "call-1"}]
    message = AIMessage(content="", tool_calls=tool_calls)

    value = _message_value(message)

    assert value["tool_calls"] == message.tool_calls
    assert isinstance(value["tool_calls"], list)
    assert isinstance(value["tool_calls"][0]["args"], dict)


def test_ai_message_preserves_structured_additional_kwargs():
    additional_kwargs = {
        "function_call": {"name": "inspect", "arguments": '{"path":"status"}'},
    }

    value = _message_value(
        AIMessage(content="", additional_kwargs=additional_kwargs)
    )

    assert value["additional_kwargs"] == additional_kwargs


def test_mapping_preserves_provider_fields_without_mutation():
    message = {
        "type": "assistant",
        "content": [{"type": "text", "text": "hello"}],
        "provider_field": {"cache_control": {"type": "ephemeral"}},
    }
    original = dict(message)

    value = _message_value(message)

    assert value == {**message, "role": "assistant"}
    assert message == original
    assert "role" not in message


def test_json_looking_message_content_remains_a_string():
    content = '{"tool":"inspect","args":{"path":"status"}}'

    value = _message_value(HumanMessage(content=content))

    assert value["content"] == content
    assert isinstance(value["content"], str)


def test_message_extras_are_recursively_sanitized():
    message = AIMessage(
        content="ok",
        tool_calls=[{
            "name": "inspect",
            "args": {"api_key": "hidden-key"},
            "id": "call-1",
        }],
        additional_kwargs={"provider": {"authorization": "Bearer hidden-token"}},
    )

    value = sanitize_raw_value(_message_value(message))

    assert value["tool_calls"][0]["args"]["api_key"] == "[REDACTED]"
    assert value["additional_kwargs"]["provider"]["authorization"] == "[REDACTED]"


def test_exchange_is_one_structured_sanitized_record(monkeypatch, capsys):
    path = Path(".tmp/raw-exchange-test.jsonl")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        path.unlink()
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    messages = [
        {"role": "system", "content": {"credentials": "hidden", "nested": ["safe"]}},
        HumanMessage(content="Bearer hidden-token https://user:pass@example.com"),
    ]
    response = AIMessage(
        content="ok",
        tool_calls=[{"name": "inspect", "args": {"api_key": "hidden-key"}, "id": "1"}],
        response_metadata={"model": "demo", "done_reason": "stop"},
        usage_metadata={"input_tokens": 7, "output_tokens": 2, "total_tokens": 9},
    )

    log_llm_exchange(
        worker="brain", operation="step", messages=messages,
        response=response, execution_id="exec-1", enabled=True,
    )

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert set(record) == {"execution_id", "worker", "operation", "messages", "response", "usage"}
    assert record["messages"][0]["content"] == {
        "credentials": "[REDACTED]", "nested": ["safe"],
    }
    assert record["response"]["tool_calls"][0]["args"]["api_key"] == "[REDACTED]"
    assert "timing" not in record["response"]
    serialized = json.dumps(record)
    for secret in ("hidden", "hidden-token", "hidden-key", "user:pass"):
        assert secret not in serialized
    output = capsys.readouterr().out
    assert "[raw-llm:brain:step]" in output
    assert json.loads(output.split("\n", 1)[1]) == record


def test_structured_raw_response_preserves_only_ollama_timings(tmp_path, monkeypatch, capsys):
    path = tmp_path / "raw_llm.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    timing = {
        "total_duration": 8_750_000_001,
        "load_duration": 0,
        "prompt_eval_count": 5329,
        "prompt_eval_duration": 2_250_000_003,
        "eval_count": 132,
        "eval_duration": 3_250_000_007,
    }
    usage = {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9}
    exchange = {"raw": AIMessage(
        content='{"result":"ok"}',
        response_metadata={**timing, "model": "demo", "other_duration": 123},
        usage_metadata=usage,
    )}
    log_llm_exchange(
        worker="planner", operation="plan", messages=[], response=exchange["raw"],
        enabled=False,
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["response"]["timing"] == timing
    assert "other_duration" not in record["response"]
    assert record["usage"] == usage
    assert capsys.readouterr().out == ""


def test_partial_timing_preserves_zero_and_usage_fallback():
    response, usage = _response_value({"response_metadata": {
        "prompt_eval_count": 0, "eval_count": 12, "load_duration": None,
    }})
    assert response["timing"] == {"prompt_eval_count": 0, "eval_count": 12}
    assert usage == {"input_tokens": 0, "output_tokens": 12, "total_tokens": 12}


def test_malformed_timing_is_omitted_without_losing_response():
    response, usage = _response_value({"content": "ok", "response_metadata": {
        "total_duration": -1, "load_duration": True, "prompt_eval_count": "5",
        "prompt_eval_duration": 1.5, "eval_count": [], "eval_duration": {},
    }})
    assert response["content"] == "ok"
    assert "timing" not in response
    assert usage == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def test_file_logging_is_independent_from_console_flag(monkeypatch, capsys):
    path = Path(".tmp/raw-exchange-no-console.jsonl")
    if path.exists():
        path.unlink()
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))

    log_llm_exchange(
        worker="finalizer", operation="render",
        messages=[HumanMessage(content="hello")],
        response=AIMessage(content="hi"), enabled=False,
    )

    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    assert capsys.readouterr().out == ""
