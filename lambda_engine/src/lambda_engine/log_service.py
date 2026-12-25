# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Application-scoped logging for LambdaEngine diagnostics."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import sys
import threading
import traceback
from pathlib import Path
from types import TracebackType


class LogLevel(str, Enum):
    """Severity levels exposed by the LambdaEngine log service."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class LogRecord:
    """One immutable diagnostic record."""

    timestamp: datetime
    level: LogLevel
    logger_name: str
    message: str
    operation: str | None
    context: tuple[tuple[str, str], ...]
    traceback_text: str | None

    def format_text(self) -> str:
        """Return the stable text representation used by every sink."""

        timestamp = self.timestamp.isoformat(timespec="milliseconds")
        header = f"[{timestamp}] {self.level.value} {self.logger_name}"
        lines = [header]
        if self.operation is not None:
            lines.append(f"operation={self.operation}")
        if self.context:
            lines.append(
                "context="
                + " ".join(
                    f"{key}={value}" for key, value in self.context
                ),
            )
        lines.append(self.message)
        if self.traceback_text:
            lines.append(self.traceback_text.rstrip("\n"))
        return "\n".join(lines)


LogSubscriber = Callable[[LogRecord], None]


def _require_non_empty_string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")
    return value


class LogService:
    """Bounded in-memory application log with an optional file sink."""

    def __init__(
        self,
        *,
        logger_name: str = "lambda_engine",
        file_path: Path | None = None,
        max_records: int = 1000,
    ) -> None:
        self._logger_name = _require_non_empty_string(
            logger_name,
            "logger_name",
        )
        if file_path is not None and not isinstance(file_path, Path):
            raise TypeError("file_path must be a Path or None")
        if type(max_records) is not int or max_records <= 0:
            raise ValueError("max_records must be a positive int")
        self._lock = threading.RLock()
        self._file_path = None if file_path is None else file_path.expanduser()
        self._records: deque[LogRecord] = deque(maxlen=max_records)
        self._subscribers: list[LogSubscriber] = []
        self._file = None
        self._closed = False

    def info(
        self,
        message: str,
        *,
        operation: str | None = None,
        context: Mapping[str, object] | None = None,
    ) -> LogRecord:
        return self._record(
            LogLevel.INFO,
            message,
            operation=operation,
            context=context,
        )

    def warning(
        self,
        message: str,
        *,
        operation: str | None = None,
        context: Mapping[str, object] | None = None,
    ) -> LogRecord:
        return self._record(
            LogLevel.WARNING,
            message,
            operation=operation,
            context=context,
        )

    def error(
        self,
        message: str,
        *,
        operation: str | None = None,
        context: Mapping[str, object] | None = None,
        exception: BaseException | None = None,
        traceback_object: TracebackType | None = None,
    ) -> LogRecord:
        traceback_text = None
        if exception is not None:
            traceback_text = "".join(
                traceback.format_exception(
                    type(exception),
                    exception,
                    traceback_object or exception.__traceback__,
                ),
            )
        return self._record(
            LogLevel.ERROR,
            message,
            operation=operation,
            context=context,
            traceback_text=traceback_text,
        )

    def records(self) -> tuple[LogRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def subscribe(self, callback: LogSubscriber) -> None:
        with self._lock:
            if not callable(callback):
                raise TypeError("callback must be callable")
            if callback in self._subscribers:
                raise ValueError("callback is already subscribed")
            self._subscribers.append(callback)

    def unsubscribe(self, callback: LogSubscriber) -> None:
        with self._lock:
            try:
                self._subscribers.remove(callback)
            except ValueError as exc:
                raise ValueError("callback is not subscribed") from exc

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._file is None:
                return
            try:
                self._file.close()
            except OSError as exc:
                self._write_sink_error(exc)
            finally:
                self._file = None

    def _record(
        self,
        level: LogLevel,
        message: str,
        *,
        operation: str | None,
        context: Mapping[str, object] | None,
        traceback_text: str | None = None,
    ) -> LogRecord:
        with self._lock:
            if self._closed:
                raise RuntimeError("LogService has been closed")
            message = _require_non_empty_string(message, "message")
            if operation is not None:
                operation = _require_non_empty_string(operation, "operation")
            frozen_context = self._freeze_context(context)
            record = LogRecord(
                timestamp=datetime.now().astimezone(),
                level=level,
                logger_name=self._logger_name,
                message=message,
                operation=operation,
                context=frozen_context,
                traceback_text=traceback_text,
            )
            self._records.append(record)
            self._write_file(record)
            subscribers = tuple(self._subscribers)
        for callback in subscribers:
            try:
                callback(record)
            except Exception as exc:
                self._write_sink_error(exc)
        return record

    @staticmethod
    def _freeze_context(
        context: Mapping[str, object] | None,
    ) -> tuple[tuple[str, str], ...]:
        if context is None:
            return ()
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping or None")
        frozen: list[tuple[str, str]] = []
        for key, value in context.items():
            frozen.append(
                (
                    _require_non_empty_string(key, "context key"),
                    str(value),
                ),
            )
        return tuple(frozen)

    def _write_file(self, record: LogRecord) -> None:
        with self._lock:
            if self._file_path is None:
                return
            try:
                if self._file is None:
                    self._file_path.parent.mkdir(parents=True, exist_ok=True)
                    self._file = self._file_path.open(
                        "a",
                        encoding="utf-8",
                    )
                self._file.write(record.format_text() + "\n\n")
                self._file.flush()
            except OSError as exc:
                self._write_sink_error(exc)

    @staticmethod
    def _write_sink_error(exception: BaseException) -> None:
        print(
            f"LambdaEngine LogService sink failure: {exception}",
            file=sys.stderr,
        )


__all__ = ["LogLevel", "LogRecord", "LogService", "LogSubscriber"]
