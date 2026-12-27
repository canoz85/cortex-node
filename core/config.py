"""Resolve application settings without changing standalone graph defaults."""

import argparse
import json
import logging
import os
from pathlib import Path
import warnings

from core.conversation_compaction import CompactionLimits
from core.planner import PLANNER_CATALOG_FORMATS
from core.rag import DEFAULT_TOP_K, RAG_INIT_MODES


DEFAULT_SETTINGS = {
    "mqtt_host": "localhost",
    "mqtt_port": 1883,
    "workspace": "workspace",
    "knowledge_dir": "knowledge",
    "model": "gemma4:26b",
    "model_planner": "gemma4:26b",
    "model_verifier": "gemma4:26b",
    "embedding_model": "qwen3-embedding:4b",
    "rag_top_k": DEFAULT_TOP_K,
    "rag_init": "lazy",
    "planner_catalog_format": "v1",
    "enable_compute_python": False,
    "raw_llm": False,
    "raw_llm_history": False,
    "show_summary": False,
    "verbose": False,
    "tui": True,
    "vim_mode": False,
    "log_level": "WARNING",
    "json_logs": False,
    "gpu_telemetry": True,
    "gpu_handoff": True,
    "session_file": ".cortex_session.json",
    "memory_llm_enabled": True,
    "memory_compaction_target_turns": CompactionLimits.target_turns,
    "memory_minimum_verbatim_turns": CompactionLimits.minimum_verbatim_turns,
}


def _load_config_file(path: str) -> dict:
    config_path = Path(path).resolve()
    if not config_path.exists() or not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    suffix = config_path.suffix.lower()
    if suffix != ".json":
        raise ValueError("Only JSON config files are supported (use .json)")
    parsed = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Config root must be an object")
    return parsed


_FILE_ONLY = {
    "model_verifier", "session_file", "memory_compaction_target_turns",
    "memory_minimum_verbatim_turns",
}


def _build_settings(args: argparse.Namespace) -> dict:
    """Validate the winning value in CLI > JSON > environment > default order."""
    supplied = _load_config_file(args.config) if args.config else {}
    for key in sorted(supplied.keys() - DEFAULT_SETTINGS.keys()):
        warnings.warn(f"Ignoring unknown configuration key {key!r}", stacklevel=2)

    settings = dict(DEFAULT_SETTINGS)
    for key, default in DEFAULT_SETTINGS.items():
        value = getattr(args, key, None)
        if value is None and key in supplied:
            value = supplied[key]
        elif value is None:
            if key in _FILE_ONLY:
                continue
            if key.startswith("mqtt_") and not getattr(args, "mqtt", False):
                continue
            name = "CORTEX_" + key.upper()
            value = os.getenv(name)
            if value is None:
                continue
            if isinstance(default, bool):
                normalized = value.strip().lower()
                if normalized not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
                    raise ValueError(f"Invalid boolean for {name}")
                value = normalized in {"1", "true", "yes", "on"}

        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif isinstance(default, int):
            if type(value) not in (int, str):
                raise ValueError(f"{key} must be an integer")
            try:
                value = int(value)
            except ValueError:
                raise ValueError(f"{key} must be an integer") from None
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
        settings[key] = value

    if not 1 <= settings["mqtt_port"] <= 65535:
        raise ValueError("mqtt_port must be between 1 and 65535")
    if settings["rag_top_k"] < 1:
        raise ValueError("rag_top_k must be positive")
    if settings["rag_init"] not in RAG_INIT_MODES:
        raise ValueError(f"Invalid rag_init. Expected one of {RAG_INIT_MODES}")
    if settings["planner_catalog_format"] not in PLANNER_CATALOG_FORMATS:
        raise ValueError(f"Invalid planner_catalog_format. Expected one of {PLANNER_CATALOG_FORMATS}")
    if type(getattr(logging, settings["log_level"].upper(), None)) is not int:
        raise ValueError("Invalid log_level")
    CompactionLimits(settings["memory_compaction_target_turns"], settings["memory_minimum_verbatim_turns"])
    if settings["show_summary"]:
        warnings.warn("show_summary is deprecated and has no effect", FutureWarning, stacklevel=2)
    return settings
