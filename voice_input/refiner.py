"""Двухпроходное уточнение текста моделью GigaAM-v4 в отдельном процессе.

Основной потоковый распознаватель (Zipformer small ru) даёт быстрый черновик во время
речи. После остановки запись целиком отправляется в GigaAM-v4: она работает
только с полным контекстом (без потокового режима), зато точнее, особенно на
шумной речи. GigaAM запускается в отдельном окружении (.venv-refiner на Python
3.14, т.к. onnxruntime пока не поддерживает Python 3.15), чтобы не смешивать
зависимости и не блокировать основной процесс.
"""

from __future__ import annotations

import json
import logging
import queue
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .config import BASE_DIR

log = logging.getLogger("voice_input")

REFINER_VENV_DIR = ".venv-refiner"
DEFAULT_WORKER_PYTHON = BASE_DIR / REFINER_VENV_DIR / "Scripts" / "python.exe"
WORKER_SCRIPT = Path(__file__).resolve().with_name("refiner_worker.py")
START_TIMEOUT_SEC = 120.0
REQUEST_TIMEOUT_SEC = 60.0


class RefinerError(RuntimeError):
    """Рефайнер не запущен или не смог обработать запись."""


class GigaAMRefiner:
    """Клиент фонового процесса GigaAM-v4: PCM float32 16 кГц -> текст."""

    def __init__(
        self,
        model_dir: Path | str,
        worker_python: Path | str | None = None,
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.worker_python = (
            Path(worker_python).expanduser().resolve()
            if worker_python
            else DEFAULT_WORKER_PYTHON
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._responses: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=8)
        self._lock = threading.Lock()
        self._close_requested = threading.Event()

    # --- потоки чтения stdout/stderr -----------------------------------------

    @staticmethod
    def _read_stdout(proc: subprocess.Popen[bytes], responses: queue.Queue[bytes | None]) -> None:
        try:
            if proc.stdout is not None:
                for raw in iter(proc.stdout.readline, b""):
                    responses.put(raw)
        except (OSError, ValueError):
            pass
        finally:
            responses.put(None)

    def _read_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.stderr is not None:
                for raw in iter(proc.stderr.readline, b""):
                    line = raw.decode("utf-8", "replace").strip()
                    if line:
                        self._stderr_tail.append(line)
        except (OSError, ValueError):
            pass

    # --- запуск / остановка (вызывать под self._lock) ------------------------

    def _start_locked(self, timeout: float = START_TIMEOUT_SEC) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._proc is not None:
            self._stop_locked(graceful=False)

        if not self.worker_python.is_file():
            raise RefinerError(
                f"Не найден Python рефайнера: {self.worker_python}. "
                "Создайте окружение .venv-refiner (см. README)."
            )
        if not WORKER_SCRIPT.is_file():
            raise RefinerError(f"Не найден скрипт рефайнера: {WORKER_SCRIPT}")
        if not self.model_dir.is_dir():
            raise RefinerError(f"Не найдена папка модели GigaAM-v4: {self.model_dir}")

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [
                    str(self.worker_python),
                    str(WORKER_SCRIPT),
                    "--model-dir",
                    str(self.model_dir),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise RefinerError(f"Не удалось запустить процесс рефайнера: {exc}") from exc

        responses: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_tail.clear()
        self._proc = proc
        self._responses = responses
        threading.Thread(
            target=self._read_stdout,
            args=(proc, responses),
            daemon=True,
            name="refiner-stdout",
        ).start()
        threading.Thread(
            target=self._read_stderr,
            args=(proc,),
            daemon=True,
            name="refiner-stderr",
        ).start()

        try:
            response = self._read_response_locked(timeout)
            if not response.get("ready"):
                raise RefinerError(
                    "Рефайнер не смог загрузить модель: "
                    + str(response.get("error", "неизвестная ошибка"))
                )
        except Exception:
            self._stop_locked(graceful=False)
            raise

    def _stop_locked(self, graceful: bool = True) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            if graceful and proc.stdin is not None:
                try:
                    proc.stdin.write(struct.pack("<I", 0))
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
                # Даём воркеру шанс завершиться штатно, но не ждём вечно.
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    def _exit_detail(self, prefix: str) -> str:
        parts = [prefix]
        proc = self._proc
        if proc is not None and proc.poll() is not None:
            parts[0] += f" (код {proc.poll()})"
        if self._stderr_tail:
            parts.append("stderr: " + " | ".join(list(self._stderr_tail)[-3:]))
        return "; ".join(parts)

    def _read_response_locked(
        self,
        timeout: float,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RefinerError("Уточнение отменено")
            if self._close_requested.is_set():
                raise RefinerError("Рефайнер закрывается")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RefinerError(
                    f"Таймаут ожидания ответа рефайнера ({timeout:.0f} с)"
                )
            try:
                # Короткие ожидания: так отмена/выход не ждут до конца таймаута.
                raw = self._responses.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            if raw is None:
                raise RefinerError(self._exit_detail("Процесс рефайнера завершился"))
            raw = raw.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RefinerError(f"Некорректный ответ рефайнера: {raw[:200]!r}") from exc
            if not isinstance(payload, dict):
                raise RefinerError(f"Некорректный ответ рефайнера: {raw[:200]!r}")
            return payload

    # --- публичный API --------------------------------------------------------

    def start(self, timeout: float = START_TIMEOUT_SEC) -> None:
        with self._lock:
            self._start_locked(timeout)

    def refine(
        self,
        samples: np.ndarray,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Распознаёт весь фрагмент PCM (float32, 16 кГц, моно) и возвращает текст."""
        data = np.ascontiguousarray(samples, dtype=np.float32)
        if data.ndim != 1:
            raise RefinerError("Ожидался одномерный массив PCM")
        if data.size == 0:
            return ""
        if cancel_event is not None and cancel_event.is_set():
            raise RefinerError("Уточнение отменено")
        payload = struct.pack("<I", int(data.size)) + data.astype("<f4", copy=False).tobytes()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RefinerError("Уточнение отменено")
            if self._close_requested.is_set():
                raise RefinerError("Рефайнер закрывается")
            if self._proc is None or self._proc.poll() is not None:
                self._start_locked()
            proc = self._proc
            assert proc is not None and proc.stdin is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self._stop_locked(graceful=False)
                raise RefinerError(f"Не удалось отправить аудио рефайнеру: {exc}") from exc
            try:
                response = self._read_response_locked(
                    REQUEST_TIMEOUT_SEC, cancel_event=cancel_event
                )
            except RefinerError:
                self._stop_locked(graceful=False)
                raise
        if not response.get("ok"):
            raise RefinerError(
                "Рефайнер вернул ошибку: " + str(response.get("error", "неизвестная ошибка"))
            )
        return str(response.get("text", "")).strip()

    def close(self) -> None:
        # Сообщаем активному refine/start, что пора прерваться: иначе close
        # ждал бы освобождения self._lock до конца таймаута запроса.
        self._close_requested.set()
        try:
            with self._lock:
                self._stop_locked(graceful=True)
        finally:
            self._close_requested.clear()
