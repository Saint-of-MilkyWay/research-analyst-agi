"""
LLM Backends — unified LLM calling with OpenCode as primary.

Priority: opencode → codex → gemini → openai

All backends return JSON parsed from the response.
"""

from __future__ import annotations

import json
import logging
import os
import pty
import re
import select
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default timeout for LLM calls (seconds)
DEFAULT_TIMEOUT = 180


def call_llm_json(
    prompt: str,
    workspace: Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    prefer_backend: str | None = None,
) -> dict[str, Any]:
    """
    Call an LLM and parse its JSON response.

    Backend priority: opencode → codex → gemini → openai

    Args:
        prompt: The prompt to send
        workspace: Working directory (optional)
        timeout: Timeout in seconds
        prefer_backend: Force a specific backend (optional)

    Returns:
        Parsed JSON dictionary

    Raises:
        RuntimeError: If all backends fail
    """
    candidates = _build_backend_candidates(prefer_backend)

    last_error: Exception | None = None
    for backend, command in candidates:
        try:
            logger.info("Calling LLM backend=%s", backend)
            stdout = _run_backend(backend, command, workspace, timeout, prompt=prompt)
            return _extract_json_object(stdout)
        except Exception as exc:
            logger.warning("LLM backend %s failed: %s", backend, exc)
            last_error = exc

    raise RuntimeError(
        "No usable LLM backend available"
        if last_error is None
        else f"All LLM backends failed: {last_error}"
    )


def _build_backend_candidates(prefer: str | None = None) -> list[tuple[str, list[str]]]:
    """Build the list of backend candidates in priority order."""
    candidates: list[tuple[str, list[str]]] = []

    # OpenCode - PRIMARY (most reliable, already configured)
    if shutil.which("opencode"):
        candidates.append(
            (
                "opencode",
                [
                    "opencode",
                    "run",
                    "--format",
                    "json",
                    # Prompt will be appended
                ],
            )
        )

    # Codex - SECONDARY
    if shutil.which("codex"):
        candidates.append(
            (
                "codex",
                [
                    "codex",
                    "exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                ],
            )
        )

    # Gemini - TERTIARY (may have auth issues)
    if shutil.which("gemini"):
        candidates.append(
            (
                "gemini",
                [
                    "gemini",
                    "--output-format",
                    "json",
                ],
            )
        )

    # OpenAI - FALLBACK (requires API key)
    if shutil.which("openai") and os.environ.get("OPENAI_API_KEY"):
        model = os.environ.get("LLM_BACKEND_OPENAI_MODEL", "gpt-4.1-mini")
        candidates.append(
            (
                "openai",
                [
                    "openai",
                    "api",
                    "chat.completions.create",
                    "-m",
                    model,
                    "-g",
                    "user",
                ],
            )
        )

    # If prefer_backend is specified, move it to front
    if prefer:
        for i, (backend, _) in enumerate(candidates):
            if backend == prefer:
                candidates.insert(0, candidates.pop(i))
                break

    return candidates


def _run_backend(
    backend: str,
    command: list[str],
    workspace: Path | None,
    timeout: int,
    prompt: str | None = None,
) -> str:
    """Run a backend command and return stdout."""
    cwd = str(workspace) if workspace else None

    # Build full command with prompt appended
    if prompt:
        full_command = command + [prompt]
    else:
        full_command = command

    # For opencode and codex, use PTY (they're interactive)
    if backend in ("opencode", "codex"):
        return _run_with_pty(full_command, cwd, timeout)
    else:
        completed = subprocess.run(
            full_command,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return completed.stdout


def _run_with_pty(command: list[str], cwd: str | None, timeout: int) -> str:
    """Run an interactive CLI under a pseudo-terminal and capture output."""
    master_fd, slave_fd = pty.openpty()
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            text=False,
            close_fds=True,
        )
        os.close(slave_fd)
        chunks: list[bytes] = []
        remaining = float(timeout)

        while True:
            ready, _, _ = select.select([master_fd], [], [], 0.5)
            if master_fd in ready:
                try:
                    data = os.read(master_fd, 4096)
                except OSError:
                    data = b""
                if data:
                    chunks.append(data)

            if process.poll() is not None:
                # Drain remaining output
                try:
                    while True:
                        data = os.read(master_fd, 4096)
                        if not data:
                            break
                        chunks.append(data)
                except OSError:
                    pass
                break

            remaining -= 0.5
            if remaining <= 0:
                process.kill()
                raise TimeoutError(f"Timed out waiting for {command[0]}")

        if process.returncode != 0:
            output = b"".join(chunks).decode("utf-8", errors="replace")
            raise subprocess.CalledProcessError(
                process.returncode, command, output=output
            )

        return b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        try:
            os.close(master_fd)
        except OSError:
            pass


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the largest valid JSON dictionary from the model output."""
    # Strip ANSI escape codes
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_text)

    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []

    for index in range(len(text)):
        if text[index] != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
            if isinstance(parsed, dict):
                candidates.append(parsed)
        except (json.JSONDecodeError, ValueError):
            continue

    if not candidates:
        raise ValueError("Could not locate any JSON objects in LLM output")

    # Prioritize candidates with expected keys
    expected_keys = {"claims", "entries", "questions", "assumptions", "rows", "steps", "rankings"}
    weighted_candidates: list[tuple[int, dict[str, Any]]] = []

    for c in candidates:
        weight = len(c.keys())
        if any(k in c for k in expected_keys):
            # Penalize template-like responses
            if _looks_like_template(c):
                weight -= 5000
            else:
                weight += 1000
        weighted_candidates.append((weight, c))

    return max(weighted_candidates, key=lambda x: x[0])[1]


def _looks_like_template(obj: dict[str, Any]) -> bool:
    """Check if a JSON object looks like a template/placeholder."""
    if "claims" in obj and isinstance(obj["claims"], list):
        if any(isinstance(c, dict) and c.get("text") == "..." for c in obj["claims"]):
            return True
    if "entries" in obj and isinstance(obj["entries"], list):
        if any(isinstance(e, dict) and e.get("claim_id") == "..." for e in obj["entries"]):
            return True
    if "questions" in obj and isinstance(obj["questions"], list):
        if "..." in obj["questions"]:
            return True
    if "assumptions" in obj and isinstance(obj["assumptions"], list):
        if any(isinstance(a, dict) and a.get("description") == "..." for a in obj["assumptions"]):
            return True
    if "rows" in obj and isinstance(obj["rows"], list):
        if any(isinstance(r, dict) and r.get("metric") == "Revenue" and r.get("base") == 10.5 for r in obj["rows"]):
            return True
    return False
