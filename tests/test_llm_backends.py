"""Tests for LLM backends module."""
from __future__ import annotations

import pytest


def test_extract_json_object_finds_valid_json():
    """Test that JSON extraction finds valid JSON in mixed output."""
    from v2.src.llm_backends import _extract_json_object

    output = 'Some text {"claims": [{"text": "test"}]} more text'
    result = _extract_json_object(output)
    assert "claims" in result
    assert len(result["claims"]) == 1


def test_extract_json_object_handles_ansi_codes():
    """Test that ANSI escape codes are stripped before JSON extraction."""
    from v2.src.llm_backends import _extract_json_object

    output = '\x1b[32m{"claims": []}\x1b[0m'
    result = _extract_json_object(output)
    assert "claims" in result


def test_extract_json_object_raises_on_no_json():
    """Test that extraction raises ValueError when no JSON found."""
    from v2.src.llm_backends import _extract_json_object

    with pytest.raises(ValueError, match="Could not locate"):
        _extract_json_object("no json here")


def test_looks_like_template_detects_placeholders():
    """Test that template detection identifies placeholder values."""
    from v2.src.llm_backends import _looks_like_template

    template = {"claims": [{"text": "..."}]}
    assert _looks_like_template(template) is True

    real = {"claims": [{"text": "Intel will break even in 2028"}]}
    assert _looks_like_template(real) is False


def test_looks_like_template_nested():
    """Test template detection with nested structures."""
    from v2.src.llm_backends import _looks_like_template

    template = {"assumptions": [{"description": "...", "value": "..."}]}
    assert _looks_like_template(template) is True

    real = {"assumptions": [{"description": "Revenue growth", "value": "15%"}]}
    assert _looks_like_template(real) is False


def test_backend_candidates_includes_opencode_if_available(monkeypatch):
    """Test that OpenCode is included in candidates if available."""
    from v2.src.llm_backends import _build_backend_candidates

    # Mock shutil.which to say opencode is available
    def mock_which(cmd):
        return "/usr/local/bin/opencode" if cmd == "opencode" else None

    monkeypatch.setattr("shutil.which", mock_which)

    candidates = _build_backend_candidates()
    backends = [b for b, _ in candidates]

    assert "opencode" in backends
    assert backends[0] == "opencode"  # Should be first


def test_backend_candidates_priority_order(monkeypatch):
    """Test that backend priority is opencode -> codex -> gemini -> openai."""
    from v2.src.llm_backends import _build_backend_candidates

    # Mock all backends as available
    def mock_which(cmd):
        return f"/usr/local/bin/{cmd}"

    import os
    monkeypatch.setattr("shutil.which", mock_which)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    candidates = _build_backend_candidates()
    backends = [b for b, _ in candidates]

    # Check priority order
    if len(backends) >= 4:
        assert backends[0] == "opencode"
        assert backends[1] == "codex"
        assert backends[2] == "gemini"
        assert backends[3] == "openai"


def test_prefer_backend_moves_preferred_to_front(monkeypatch):
    """Test that prefer_backend parameter moves that backend to front."""
    from v2.src.llm_backends import _build_backend_candidates

    def mock_which(cmd):
        return f"/usr/local/bin/{cmd}"

    monkeypatch.setattr("shutil.which", mock_which)

    candidates = _build_backend_candidates(prefer="gemini")
    backends = [b for b, _ in candidates]

    assert backends[0] == "gemini"


def test_call_llm_json_returns_parsed_json(monkeypatch):
    """Test that call_llm_json returns parsed JSON on success."""
    from v2.src.llm_backends import call_llm_json

    # Mock the backend runner to return valid JSON
    def mock_run_backend(backend, command, workspace, timeout):
        return '{"claims": [{"text": "test"}]}'

    monkeypatch.setattr("v2.src.llm_backends._run_backend", mock_run_backend)
    monkeypatch.setattr("shutil.which", lambda x: "/usr/local/bin/opencode")

    result = call_llm_json("test prompt")
    assert "claims" in result
    assert len(result["claims"]) == 1


def test_call_llm_json_fails_on_all_backends(monkeypatch):
    """Test that call_llm_json raises RuntimeError when all backends fail."""
    from v2.src.llm_backends import call_llm_json

    def mock_run_backend(backend, command, workspace, timeout):
        raise Exception("Backend failed")

    monkeypatch.setattr("v2.src.llm_backends._run_backend", mock_run_backend)
    monkeypatch.setattr("shutil.which", lambda x: "/usr/local/bin/opencode")

    with pytest.raises(RuntimeError, match="All LLM backends failed"):
        call_llm_json("test prompt")
