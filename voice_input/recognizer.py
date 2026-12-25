"""Обёртка над sherpa-onnx OnlineRecognizer для потокового черновика Zipformer small ru."""

from __future__ import annotations

import logging
from pathlib import Path

import sherpa_onnx

log = logging.getLogger("voice_input")

SAMPLE_RATE = 16000
REQUIRED_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")


def resolve_model_dir(model_dir: Path | str) -> Path:
    path = Path(model_dir).expanduser().resolve()
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Модель не найдена или неполная: {path}\n"
            f"Отсутствуют файлы: {', '.join(missing)}\n"
            "Скачайте её командой:  .venv\\Scripts\\python.exe download_model.py"
        )
    return path


class StreamingRecognizer:
    """Потоковый распознаватель. Декодировать можно только один поток за раз."""

    def __init__(
        self,
        model_dir: Path | str,
        num_threads: int = 6,
        language: str = "ru",
        provider: str = "cpu",
    ):
        self.language = language or "ru"
        self.model_dir = resolve_model_dir(model_dir)
        log.info("Загружаю модель из %s ...", self.model_dir)

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(self.model_dir / "tokens.txt"),
            encoder=str(self.model_dir / "encoder.int8.onnx"),
            decoder=str(self.model_dir / "decoder.onnx"),
            joiner=str(self.model_dir / "joiner.int8.onnx"),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=False,
            provider=provider,
        )
        log.info("Модель загружена.")

    def create_stream(self, language: str | None = None):
        """Новый поток с языком ('' / 'auto' — автоопределение)."""
        stream = self._recognizer.create_stream()
        stream.set_option("language", (language or self.language).strip() or "auto")
        return stream

    def accept(self, stream, samples) -> None:
        stream.accept_waveform(SAMPLE_RATE, samples)

    def decode_ready(self, stream) -> None:
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)

    def finish(self, stream) -> None:
        stream.input_finished()
        self.decode_ready(stream)

    def text(self, stream) -> str:
        result = self._recognizer.get_result(stream)
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return str(text).strip()
