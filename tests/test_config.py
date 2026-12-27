"""Offline application configuration and transport selection."""

import json
import sys
from types import SimpleNamespace

import pytest

import main
from core.config import DEFAULT_SETTINGS, _build_settings


@pytest.fixture
def resolve(monkeypatch, tmp_path):
    for key in DEFAULT_SETTINGS:
        monkeypatch.delenv("CORTEX_" + key.upper(), raising=False)

    def settings(*args, config=None):
        if config is not None:
            path = tmp_path / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            args = ("--config", str(path), *args)
        monkeypatch.setattr(sys, "argv", ["main.py", *args])
        return _build_settings(main.parse_args())

    return settings


def test_cli_defaults(resolve):
    settings = resolve()
    assert settings["model"] == settings["model_planner"] == settings["model_verifier"] == "gemma4:26b"
    assert settings["embedding_model"] == "qwen3-embedding:4b"
    assert settings["planner_catalog_format"] == "v1"
    assert settings["gpu_handoff"] and settings["gpu_telemetry"]
    assert not settings["enable_compute_python"] and not settings["raw_llm_history"]
    assert (settings["mqtt_host"], settings["mqtt_port"]) == ("localhost", 1883)


def test_mqtt_resolution_and_validation(resolve, monkeypatch):
    monkeypatch.setenv("CORTEX_MQTT_HOST", "env")
    monkeypatch.setenv("CORTEX_MQTT_PORT", "1884")
    settings = resolve("--mqtt")
    assert (settings["mqtt_host"], settings["mqtt_port"]) == ("env", 1884)
    monkeypatch.setenv("CORTEX_MQTT_PORT", "bad")
    resolve("--prompt", "hello")
    with pytest.raises(ValueError, match="mqtt_port"):
        resolve("--mqtt")
    assert resolve("--mqtt", "--mqtt-port", "1887")["mqtt_port"] == 1887
    config = {"mqtt_host": "file", "mqtt_port": 1885}
    settings = resolve("--mqtt", config=config)
    assert (settings["mqtt_host"], settings["mqtt_port"]) == ("file", 1885)
    settings = resolve("--mqtt", "--mqtt-host", "cli", "--mqtt-port", "1886", config=config)
    assert (settings["mqtt_host"], settings["mqtt_port"]) == ("cli", 1886)


def test_mqtt_uses_resolved_settings(resolve, monkeypatch, tmp_path):
    import transports.mqtt

    calls = []
    transport = SimpleNamespace(command_topic="commands", response_topic="answers",
                                run=lambda *args: calls.append(args))
    monkeypatch.setattr(transports.mqtt, "create_transport", lambda callback: transport)
    monkeypatch.setattr(main, "build_app", lambda **kwargs: object())
    monkeypatch.setattr(main, "configure_logging", lambda **kwargs: None)
    resolve("--mqtt", "--no-memory-llm", config={"mqtt_host": "file", "mqtt_port": 1885,
                                                "session_file": str(tmp_path / "session.json")})
    main.main()
    assert calls == [("file", 1885)]


def test_boolean_overrides_and_rag_count(resolve, monkeypatch):
    monkeypatch.setenv("CORTEX_RAG_TOP_K", "7")
    monkeypatch.setenv("CORTEX_VERBOSE", "yes")
    assert resolve()["rag_top_k"] == 7
    assert resolve()["verbose"] is True
    assert resolve(config={"rag_top_k": 6})["rag_top_k"] == 6
    settings = resolve("--no-verbose", "--no-raw-llm", "--rag-top-k", "5",
                       config={"verbose": True, "raw_llm": True, "rag_top_k": 6})
    assert not settings["verbose"] and not settings["raw_llm"]
    assert settings["rag_top_k"] == 5


@pytest.mark.parametrize("key,value", [
    ("enable_compute_python", "true"), ("raw_llm_history", 1), ("gpu_handoff", "false"),
    ("mqtt_port", 65536), ("rag_top_k", 0), ("log_level", "typo"),
    ("rag_init", "later"), ("planner_catalog_format", "v2"),
    ("memory_minimum_verbatim_turns", 13),
])
def test_invalid_configuration_is_rejected_before_startup(resolve, key, value):
    with pytest.raises(ValueError):
        resolve(config={key: value})


def test_invalid_environment_and_unknown_keys_are_visible(resolve, monkeypatch):
    monkeypatch.setenv("CORTEX_RAW_LLM_HISTORY", "invalid")
    with pytest.raises(ValueError, match="CORTEX_RAW_LLM_HISTORY"):
        resolve()
    with pytest.warns(UserWarning, match="unknown configuration key"):
        settings = resolve("--no-raw-llm-history", config={"typo": 1})
    assert settings["raw_llm_history"] is False and "typo" not in settings


def test_summary_option_remains_accepted_with_deprecation(resolve):
    with pytest.warns(FutureWarning, match="show_summary"):
        assert resolve("--show-summary")["show_summary"] is True


def test_invalid_mqtt_environment_cannot_block_help(monkeypatch, capsys):
    monkeypatch.setenv("CORTEX_MQTT_PORT", "invalid")
    monkeypatch.setattr(sys, "argv", ["main.py", "--help"])
    with pytest.raises(SystemExit) as caught:
        main.parse_args()
    assert caught.value.code == 0
    assert "--resume" in capsys.readouterr().out


def test_file_only_and_security_settings(resolve, monkeypatch):
    monkeypatch.setenv("CORTEX_MODEL_VERIFIER", "ignored")
    monkeypatch.setenv("CORTEX_ENABLE_COMPUTE_PYTHON", "on")
    settings = resolve("--model", "brain", "--model-planner", "planner",
                       config={"enable_compute_python": False})
    assert settings["model_verifier"] == "gemma4:26b"
    assert settings["enable_compute_python"] is False
    assert resolve(config={"model_verifier": "custom"})["model_verifier"] == "custom"
