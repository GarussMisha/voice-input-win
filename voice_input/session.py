"""Одна сессия диктовки: микрофон -> потоковое распознавание -> события приложению."""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from typing import TYPE_CHECKING, Callable

import numpy as np

from .audio import TARGET_RATE, MicCapture
from .commands import apply_voice_commands
from .config import Config
from .recognizer import SAMPLE_RATE, StreamingRecognizer

if TYPE_CHECKING:
    from .refiner import GigaAMRefiner

log = logging.getLogger("voice_input")

Emit = Callable[[str, int, str], None]
_session_ids = itertools.count(1)


class DecodeSession:
    """Фоновая сессия.

    События (kind, session_id, text):
      partial  — новая частичная гипотеза
      final    — итоговый текст, сессия завершена
      canceled — сессия отменена, текст не нужен
      error    — ошибка (текст = сообщение)
    """

    def __init__(
        self,
        recognizer: StreamingRecognizer,
        config: Config,
        emit: Emit,
        capture_factory: Callable[[], MicCapture] | None = None,
        refiner: "GigaAMRefiner | None" = None,
    ):
        self.id = next(_session_ids)
        self._recognizer = recognizer
        self._config = config
        self._emit = emit
        self._refiner = refiner
        self._capture_factory = capture_factory or (
            lambda: MicCapture(
                device=config.input_device,
                samplerate=TARGET_RATE,
                block_ms=100,
                gain=config.input_gain,
            )
        )
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"decode-session-{self.id}", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def request_stop(self) -> None:
        self._stop.set()

    def request_cancel(self) -> None:
        self._cancel.set()

    def join(self, timeout: float = 1.0) -> None:
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _format_text(self, text: str) -> str:
        """Голосовые команды пунктуации (если включены в config.json)."""
        if not self._config.voice_commands_enabled:
            return text
        return apply_voice_commands(text)

    def _run(self) -> None:
        mic: MicCapture | None = None
        try:
            mic = self._capture_factory()
            mic.start()
            if self._cancel.is_set():
                mic.stop()
                self._emit("canceled", self.id, "")
                return

            stream = self._recognizer.create_stream(self._config.language)
            audio_queue = mic.queue
            total_samples = 0
            max_samples = int(self._config.max_duration_sec * TARGET_RATE)
            started_at = time.monotonic()
            last_text = ""
            pcm_chunks: list[np.ndarray] = []

            def consume(block: np.ndarray, *, record: bool = True) -> str:
                nonlocal last_text
                if len(block):
                    if record and self._refiner is not None:
                        pcm_chunks.append(np.asarray(block, dtype=np.float32).copy())
                    self._recognizer.accept(stream, block)
                    self._recognizer.decode_ready(stream)
                text = self._format_text(self._recognizer.text(stream))
                if text != last_text:
                    last_text = text
                    self._emit("partial", self.id, text)
                return text

            stopping = False
            while not self._cancel.is_set():
                if self._stop.is_set():
                    stopping = True
                    break
                try:
                    block = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    # Подстраховка: если очередь почему-то пуста, а лимит времени вышел.
                    if (time.monotonic() - started_at) >= self._config.max_duration_sec:
                        log.warning("Достигнут лимит длительности (%s с), останавливаю запись.", self._config.max_duration_sec)
                        stopping = True
                        break
                    continue
                consume(block)
                total_samples += len(block)
                if total_samples >= max_samples:
                    log.warning("Достигнут лимит длительности (%s с), останавливаю запись.", self._config.max_duration_sec)
                    stopping = True
                    break

            if self._cancel.is_set():
                if mic is not None:
                    mic.stop()
                self._emit("canceled", self.id, "")
                return

            # Кнопка остановки нажата (или сработал лимит): закрываем микрофон и
            # дочитываем всё, что уже успело попасть в очередь.
            mic.stop()
            while True:
                try:
                    block = audio_queue.get_nowait()
                except queue.Empty:
                    break
                consume(block)

            # Хвост тишины, чтобы модель успела дописать последние слова.
            # В рефайнер этот искусственный хвост не отправляем.
            tail_samples = int(self._config.tail_padding_sec * SAMPLE_RATE)
            if tail_samples > 0:
                consume(np.zeros(tail_samples, dtype=np.float32), record=False)

            self._recognizer.finish(stream)

            if self._cancel.is_set():
                self._emit("canceled", self.id, "")
                return

            final_text = self._format_text(self._recognizer.text(stream))
            if final_text != last_text:
                self._emit("partial", self.id, final_text)
            final_text = self._refine(pcm_chunks, final_text)
            final_text = self._format_text(final_text)
            if self._cancel.is_set():
                self._emit("canceled", self.id, "")
                return
            self._emit("final", self.id, final_text)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка в сессии распознавания")
            if mic is not None:
                mic.stop()
            self._emit("error", self.id, str(exc))

    def _refine(self, chunks: list[np.ndarray], fallback: str) -> str:
        """Второй проход GigaAM-v4 по всей записи; при любой проблеме — черновик Zipformer."""
        if self._refiner is None or not chunks:
            return fallback
        if self._cancel.is_set():
            return fallback
        audio = np.concatenate(chunks)
        if len(audio) < int(SAMPLE_RATE * 0.2):
            return fallback
        started_at = time.monotonic()
        try:
            refined = self._refiner.refine(audio, cancel_event=self._cancel).strip()
        except Exception as exc:  # noqa: BLE001
            if self._cancel.is_set():
                log.info("Уточнение GigaAM-v4 отменено — оставляю черновик Zipformer.")
                return fallback
            log.warning(
                "Рефайнер GigaAM-v4 не смог уточнить текст (%s) — оставляю черновик Zipformer.",
                exc,
            )
            return fallback
        if not refined:
            log.info("Рефайнер GigaAM-v4 вернул пустой текст — оставляю черновик Zipformer.")
            return fallback
        log.info(
            "GigaAM-v4 уточнил текст за %.2f с (аудио %.1f с, %d → %d симв.).",
            time.monotonic() - started_at,
            len(audio) / SAMPLE_RATE,
            len(fallback),
            len(refined),
        )
        return refined
