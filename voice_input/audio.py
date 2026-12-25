"""Захват микрофона и приведение звука к 16 кГц моно float32."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable

import numpy as np
import sounddevice as sd

log = logging.getLogger("voice_input")

TARGET_RATE = 16000

# PortAudio замораживает список устройств и устройство по умолчанию на момент
# инициализации. В авто-режиме перед открытием потока захвата PortAudio
# перезапускается, чтобы подхватить смену системного устройства по умолчанию
# (например, подключение наушников). Лок сериализует обращения к PortAudio.
_pa_lock = threading.RLock()

# Строковые значения input_device, означающие «системное устройство по умолчанию».
_AUTO_DEVICE_VALUES = frozenset({"default", "auto"})


class AudioError(RuntimeError):
    pass


class StreamingLinearResampler:
    """Потоковый ресемплер (линейная интерполяция) — запасной путь,
    если устройство не открывается на 16 кГц. Переносит дробную позицию
    между блоками, поэтому стыки блоков не дают щелчков."""

    def __init__(self, in_rate: float, out_rate: float = TARGET_RATE):
        self.in_rate = float(in_rate)
        self.out_rate = float(out_rate)
        self._step = self.in_rate / self.out_rate
        self._buf = np.empty(0, dtype=np.float32)
        self._pos = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.in_rate == self.out_rate or len(x) == 0:
            return x.astype(np.float32, copy=False)
        self._buf = np.concatenate([self._buf, x.astype(np.float32, copy=False)])
        if len(self._buf) < 2:
            return np.empty(0, dtype=np.float32)
        last_index = len(self._buf) - 1
        if self._pos > last_index:
            return np.empty(0, dtype=np.float32)
        n_out = int((last_index - self._pos) / self._step) + 1
        positions = self._pos + np.arange(n_out, dtype=np.float64) * self._step
        i0 = np.minimum(np.floor(positions).astype(np.int64), last_index - 1)
        frac = (positions - i0).astype(np.float32)
        out = self._buf[i0] * (1.0 - frac) + self._buf[i0 + 1] * frac

        new_pos = self._pos + n_out * self._step
        keep = int(np.floor(new_pos))
        if keep >= len(self._buf):
            keep = len(self._buf) - 1
        self._buf = self._buf[keep:].copy()
        self._pos = new_pos - keep
        return out.astype(np.float32, copy=False)


def _clean_device_name(name: Any) -> str:
    """Убирает переводы строк и лишние пробелы из имени устройства."""
    return " ".join(str(name).split())


def is_auto_device(value: Any) -> bool:
    """True, если value означает «системное устройство по умолчанию»:
    None, пустая строка или строка 'default'/'auto' (без учёта регистра)."""
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip().lower()
        return not text or text in _AUTO_DEVICE_VALUES
    return False


def refresh_portaudio() -> None:
    """Пересоздаёт список устройств PortAudio, чтобы подхватить изменения,
    произошедшие на лету (например, подключение наушников, ставших
    системным устройством по умолчанию). Занимает несколько десятков мс.

    Вызывается только в авто-режиме перед открытием потока захвата. Ошибки
    глотает: лучше записать со старым устройством, чем упасть.
    """
    with _pa_lock:
        try:
            sd._terminate()
            sd._initialize()
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось обновить список устройств PortAudio: %s", exc)


def list_input_devices() -> list[tuple[int, str, int]]:
    """(индекс, имя, частота по умолчанию) для всех устройств ввода."""
    result: list[tuple[int, str, int]] = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            result.append(
                (idx, _clean_device_name(dev["name"]), int(round(dev["default_samplerate"])))
            )
    return result


def resolve_input_device(value: Any) -> int | None:
    """None/''/'default' — устройство по умолчанию; число — индекс; строка — часть имени."""
    if is_auto_device(value):
        return None
    if isinstance(value, bool):
        raise ValueError("input_device: неожиданное значение bool")
    if isinstance(value, int):
        device = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.isdigit():
            device = int(text)
        else:
            matches = [
                (idx, name)
                for idx, name, _rate in list_input_devices()
                if text.lower() in name.lower()
            ]
            if not matches:
                raise ValueError(
                    f"Микрофон по запросу {text!r} не найден. Доступные устройства:\n"
                    + "\n".join(f"  {idx}: {name}" for idx, name, _ in list_input_devices())
                )
            device = matches[0][0]
    try:
        info = sd.query_devices(device)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Устройство ввода {device!r} недоступно: {exc}") from exc
    if info["max_input_channels"] <= 0:
        raise ValueError(f"Устройство {device!r} ({info['name']}) не является устройством ввода")
    return device


def describe_input_device(value: Any) -> tuple[int, str, int]:
    """Индекс, имя и частота по умолчанию выбранного устройства ввода
    (для None — системного устройства ввода по умолчанию)."""
    device = resolve_input_device(value)
    info = sd.query_devices(device, kind="input")
    index = int(info.get("index", device if device is not None else sd.default.device[0]))
    return index, _clean_device_name(info["name"]), int(round(float(info["default_samplerate"])))


def choose_input_device(
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int | str | None:
    """Показывает нумерованный список микрофонов и просит выбрать номер.

    Возвращает индекс выбранного устройства, строку 'default' (автовыбор —
    следить за системным устройством по умолчанию) или None, если устройств
    нет либо ввод прерван (EOF, Ctrl+C, нет консоли)."""
    devices = list_input_devices()
    if not devices:
        print_fn("Устройства ввода не найдены — подключите микрофон.")
        return None

    print_fn("Доступные микрофоны:")
    print_fn("  0) Системное устройство по умолчанию (авто — переключается при смене)")
    for pos, (_index, name, rate) in enumerate(devices, 1):
        print_fn(f"  {pos}) {name} ({rate} Гц)")

    while True:
        try:
            answer = input_fn(f"Введите номер микрофона (0-{len(devices)}): ")
        except (EOFError, KeyboardInterrupt, OSError, RuntimeError):
            print_fn("")
            print_fn("Выбор микрофона прерван — использую устройство по умолчанию.")
            return None
        text = answer.strip()
        if text.isdigit():
            pos = int(text)
            if pos == 0:
                return "default"
            if 1 <= pos <= len(devices):
                return devices[pos - 1][0]
        print_fn(f"Некорректный номер. Введите число от 0 до {len(devices)}.")


class MicCapture:
    """Пишет звук с микрофона в очередь блоков float32 mono (16 кГц).

    start() открывает поток; stop() закрывает; очередь можно дочитать после stop().
    """

    def __init__(
        self,
        device: Any = None,
        samplerate: int = TARGET_RATE,
        block_ms: int = 100,
        gain: float = 1.0,
    ):
        self.requested_device = device
        self.requested_rate = int(samplerate)
        self.gain = float(gain)
        self.blocksize_sec = block_ms / 1000.0
        self.queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._resampler: StreamingLinearResampler | None = None
        self._status_warned = False
        self.capture_rate = self.requested_rate

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status and not self._status_warned:
            self._status_warned = True
            log.warning("Статус аудиопотока: %s", status)
        block = np.array(indata[:, 0], dtype=np.float32, copy=True)
        if self._resampler is not None:
            block = self._resampler.process(block)
            if len(block) == 0:
                return
        if self.gain != 1.0:
            # Усиление = чувствительность микрофона: 1.0 — 100 %, 2.0 — 200 %.
            # Громкие места ограничиваем диапазоном float32 PCM [-1, 1].
            block = np.clip(block * self.gain, -1.0, 1.0).astype(np.float32, copy=False)
        self.queue.put(block)

    def _open(self, rate: int) -> sd.InputStream:
        device = resolve_input_device(self.requested_device)
        blocksize = max(256, int(round(rate * self.blocksize_sec)))
        stream = sd.InputStream(
            device=device,
            samplerate=rate,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=self._callback,
        )
        try:
            stream.start()
        except Exception:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        return stream

    def _prepare_resampler(self, rate: int) -> None:
        if rate == TARGET_RATE:
            self._resampler = None
        else:
            self._resampler = StreamingLinearResampler(rate, TARGET_RATE)

    def start(self) -> None:
        self._resampler = None
        self._stream = None
        self.capture_rate = self.requested_rate
        # В авто-режиме перед открытием потока обновляем список устройств
        # PortAudio: системное устройство по умолчанию могло смениться с момента
        # запуска (например, подключили наушники). Только для явного маркера
        # 'default'/'auto', а не для None — иначе тесты с device=None дёргали бы
        # настоящий PortAudio.
        device_value = self.requested_device
        if isinstance(device_value, str) and device_value.strip().lower() in _AUTO_DEVICE_VALUES:
            refresh_portaudio()
        first_error: Exception | None = None
        try:
            # Ресемплер ставим до открытия потока: callback может начать получать
            # блоки сразу после stream.start(), ещё внутри _open().
            self._prepare_resampler(self.requested_rate)
            self._stream = self._open(self.requested_rate)
            self.capture_rate = self.requested_rate
            return
        except Exception as exc:  # noqa: BLE001
            # Нельзя ссылаться на exc после except-блока: Python удаляет имя
            # переменной исключения, поэтому сохраняем ошибку отдельно.
            first_error = exc
            self._stream = None
            self._resampler = None

        # Часто микрофон не поддерживает 16 кГц в общем режиме (например, 48 кГц).
        # Пробуем открыть на его родной частоте и ресемплировать в Python.
        try:
            device = resolve_input_device(self.requested_device)
            info = sd.query_devices(device, kind="input")
            native = int(round(float(info["default_samplerate"])))
            if native == self.requested_rate:
                raise AudioError(
                    "Не удалось открыть микрофон. "
                    f"Попытка на {self.requested_rate} Гц: {first_error}. "
                    "Проверьте, что микрофон подключён и не занят другим приложением, "
                    "или укажите input_device в config.json."
                ) from first_error
            self._prepare_resampler(native)
            self._stream = self._open(native)
            self.capture_rate = native
            log.warning(
                "Микрофон не открылся на %d Гц (%s); использую %d Гц с ресемплированием.",
                self.requested_rate,
                first_error,
                native,
            )
        except Exception as second_exc:  # noqa: BLE001
            self._stream = None
            self._resampler = None
            if isinstance(second_exc, AudioError) and second_exc.__cause__ is first_error:
                raise
            raise AudioError(
                "Не удалось открыть микрофон. "
                f"Попытка на {self.requested_rate} Гц: {first_error}. "
                f"Запасная попытка: {second_exc}. "
                "Проверьте, что микрофон подключён и не занят другим приложением, "
                "или укажите input_device в config.json."
            ) from second_exc

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        self._resampler = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
