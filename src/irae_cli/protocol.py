"""Machine-readable input, output, event, and error contracts for the CLI."""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import date, datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, TextIO

PROTOCOL_VERSION = "1.0"


class ExitCode(IntEnum):
    """Stable process exit codes used by automation clients."""

    SUCCESS = 0
    USAGE = 2
    INPUT = 3
    COMPATIBILITY = 4
    EXECUTION = 5
    PARTIAL = 6
    INTERNAL = 10
    INTERRUPTED = 130


class CliError(RuntimeError):
    """Represent an expected CLI failure with a stable machine code.

    Parameters
    ----------
    exit_code:
        Process exit code returned to the caller.
    code:
        Stable error identifier for programmatic branching.
    message:
        Human-readable English diagnostic message.
    details:
        Optional JSON-compatible diagnostic data.
    """

    def __init__(
        self,
        exit_code: ExitCode,
        code: str,
        message: str,
        *,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.code = code
        self.details = details


class EventWriter:
    """Write progress and diagnostic events as JSON Lines to stderr.

    Parameters
    ----------
    stream:
        Destination text stream. ``sys.stderr`` is used by default.
    enabled:
        Whether events should be emitted.
    """

    def __init__(self, stream: TextIO | None = None, *, enabled: bool = True) -> None:
        self._stream = stream or sys.stderr
        self.enabled = enabled

    def emit(self, event: str, **fields: Any) -> None:
        """Emit one JSONL event.

        Parameters
        ----------
        event:
            Stable event name.
        **fields:
            Event-specific JSON-compatible fields.
        """
        if not self.enabled:
            return
        payload = {
            "schema_version": PROTOCOL_VERSION,
            "event": event,
            "timestamp": datetime.now().astimezone().isoformat(),
            **fields,
        }
        self._stream.write(json.dumps(to_jsonable(payload), ensure_ascii=False, separators=(",", ":")) + "\n")
        self._stream.flush()


def load_request(source: str, *, stdin: TextIO | None = None) -> dict[str, Any]:
    """Load a command request from a JSON file or standard input.

    Parameters
    ----------
    source:
        JSON path or ``"-"`` to read standard input.
    stdin:
        Alternate input stream used by tests and embedded callers.

    Returns
    -------
    dict[str, Any]
        Parsed request mapping.

    Raises
    ------
    CliError
        If the source is unreadable, invalid JSON, or not an object.
    """
    try:
        text = (stdin or sys.stdin).read() if source == "-" else Path(source).read_text(encoding="utf-8")
    except OSError as exc:
        raise CliError(ExitCode.INPUT, "request_unreadable", f"Could not read request: {source}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliError(
            ExitCode.USAGE,
            "invalid_request_json",
            f"Request is not valid JSON: {exc.msg}",
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(payload, dict):
        raise CliError(ExitCode.USAGE, "invalid_request", "The request root must be a JSON object.")
    return payload


def request_parameters(payload: dict[str, Any], command: str) -> dict[str, Any]:
    """Extract and validate parameters from a request envelope.

    Parameters
    ----------
    payload:
        Raw JSON request object.
    command:
        Command selected on the process command line.

    Returns
    -------
    dict[str, Any]
        Command parameter mapping.
    """
    envelope_command = payload.get("command")
    if envelope_command is not None and envelope_command != command:
        raise CliError(
            ExitCode.USAGE,
            "command_mismatch",
            f"Request command '{envelope_command}' does not match '{command}'.",
        )
    parameters = payload.get("parameters", payload)
    if not isinstance(parameters, dict):
        raise CliError(ExitCode.USAGE, "invalid_parameters", "Request parameters must be a JSON object.")
    if parameters is payload:
        parameters = {key: value for key, value in payload.items() if key not in {"command", "schema_version"}}
    return dict(parameters)


def success_envelope(
    command: str,
    result: Any,
    *,
    warnings: list[str] | None = None,
    partial: bool = False,
) -> dict[str, Any]:
    """Create a successful result envelope.

    Parameters
    ----------
    command:
        Executed command name.
    result:
        Command-specific result.
    warnings:
        Non-fatal warning messages.
    partial:
        Whether some requested items failed while others completed.

    Returns
    -------
    dict[str, Any]
        JSON-compatible response envelope.
    """
    return {
        "schema_version": PROTOCOL_VERSION,
        "command": command,
        "status": "partial" if partial else "ok",
        "warnings": warnings or [],
        "result": to_jsonable(result),
    }


def error_envelope(command: str | None, error: CliError) -> dict[str, Any]:
    """Create a failed result envelope.

    Parameters
    ----------
    command:
        Selected command, when parsing reached that point.
    error:
        Expected CLI error.

    Returns
    -------
    dict[str, Any]
        JSON-compatible error envelope.
    """
    return {
        "schema_version": PROTOCOL_VERSION,
        "command": command,
        "status": "error",
        "error": {
            "code": error.code,
            "message": str(error),
            "details": to_jsonable(error.details),
        },
    }


def to_jsonable(value: Any) -> Any:
    """Recursively convert common scientific Python values to JSON values.

    Parameters
    ----------
    value:
        Value to normalize.

    Returns
    -------
    Any
        JSON-compatible representation.
    """
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, IntEnum):
        return int(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list | set):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    raise TypeError(f"Value is not JSON serializable: {type(value).__name__}")
