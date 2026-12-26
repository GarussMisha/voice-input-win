"""Загрузка и проверка настроек из config.json."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

log = logging.getLogger("voice_input")

DEFAULTS: dict[str, Any] = {
    "model_dir": "models/sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16",
    "hotkey": "ctrl+alt+space",
    "language": "ru",
    "insert_mode": "live",
    "num_threads": 2,
    "input_device": None,
    "input_gain": 1.0,
    "tail_padding_sec": 0.8,
    "max_duration_sec": 120,
    "tray": True,
    "show_partials": True,
    "refiner_enabled": True,
    "refiner_model_dir": "models/gigaam-v4-e2e-rnnt-int8",
    "voice_commands_enabled": True,
    "newline_mode": "enter",
    "log_text": False,
}

REFINER_LANGUAGES = ("ru", "en")

INSERT_MODES = ("live", "on_stop", "clipboard")
NEWLINE_MODES = ("enter", "shift_enter")


@dataclass(frozen=True)
class Config:
    model_dir: Path
    hotkey: str = "ctrl+alt+space"
    language: str = "ru"
    insert_mode: str = "live"
    num_threads: int = 2
    input_device: str | int | None = None
    input_device_configured: bool = True
    input_gain: float = 1.0
    tail_padding_sec: float = 0.8
    max_duration_sec: float = 120.0
    tray: bool = True
    show_partials: bool = True
    refiner_enabled: bool = True
    refiner_model_dir: Path = BASE_DIR / "models" / "gigaam-v4-e2e-rnnt-int8"
    voice_commands_enabled: bool = True
    newline_mode: str = "enter"
    log_text: bool = False


_TRUE_STRINGS = frozenset({"true", "1", "yes", "on", "да"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off", "нет"})


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    raise ValueError(f"{name}: ожидалось true или false, получено {value!r}")


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name}: ожидалось целое число, получено {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text and text.lstrip("+-").isdigit():
            return int(text)
    raise ValueError(f"{name}: ожидалось целое число, получено {value!r}")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}: ожидалось число, получено {value!r}")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(value.strip())
        except ValueError:
            raise ValueError(f"{name}: ожидалось число, получено {value!r}") from None
    else:
        raise ValueError(f"{name}: ожидалось число, получено {value!r}")
    if not math.isfinite(result):
        raise ValueError(f"{name}: число должно быть конечным, получено {value!r}")
    return result


def _as_path_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: ожидалась непустая строка с путём, получено {value!r}")
    return value


def _as_input_device(value: Any) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"input_device: ожидался индекс или имя микрофона, получено {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("input_device: индекс микрофона не может быть отрицательным")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.isdigit():
            return int(text)
        if text.lower() in ("default", "auto"):
            return "default"
        return text
    raise ValueError(f"input_device: ожидался индекс или имя микрофона, получено {value!r}")


def load_config(path: Path | str | None = None) -> Config:
    """Читает JSON-конфиг (необязательный) поверх значений по умолчанию."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ошибка в {cfg_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: ожидался JSON-объект")

    data = {**DEFAULTS, **raw}
    base = cfg_path.resolve().parent

    model_dir = Path(_as_path_string(data["model_dir"], "model_dir")).expanduser()
    if not model_dir.is_absolute():
        model_dir = base / model_dir
    model_dir = model_dir.resolve()

    refiner_model_dir = Path(
        _as_path_string(data["refiner_model_dir"], "refiner_model_dir")
    ).expanduser()
    if not refiner_model_dir.is_absolute():
        refiner_model_dir = base / refiner_model_dir
    refiner_model_dir = refiner_model_dir.resolve()

    insert_mode = str(data["insert_mode"]).strip().lower()
    if insert_mode not in INSERT_MODES:
        raise ValueError(f"insert_mode={insert_mode!r}; допустимо: {', '.join(INSERT_MODES)}")
    newline_mode = str(data["newline_mode"]).strip().lower()
    if newline_mode not in NEWLINE_MODES:
        raise ValueError(
            f"newline_mode={newline_mode!r}; допустимо: {', '.join(NEWLINE_MODES)}"
        )

    hotkey = str(data["hotkey"]).strip()
    language = str(data["language"]).strip() or "auto"
    num_threads = _as_int(data["num_threads"], "num_threads")
    input_gain = _as_float(data["input_gain"], "input_gain")
    tail_padding = _as_float(data["tail_padding_sec"], "tail_padding_sec")
    max_duration = _as_float(data["max_duration_sec"], "max_duration_sec")

    if num_threads < 1:
        raise ValueError("num_threads должно быть >= 1")
    if input_gain < 0 or input_gain > 10:
        raise ValueError("input_gain должно быть в диапазоне 0..10 (1.0 = 100%, 2.0 = 200%)")
    if tail_padding < 0 or tail_padding > 3:
        raise ValueError("tail_padding_sec должно быть в диапазоне 0..3")
    if max_duration < 3:
        raise ValueError("max_duration_sec должно быть >= 3")

    raw_device = raw.get("input_device")
    input_device_configured = raw_device is not None and not (
        isinstance(raw_device, str) and not raw_device.strip()
    )

    device = _as_input_device(data["input_device"])

    return Config(
        model_dir=model_dir,
        hotkey=hotkey,
        language=language,
        insert_mode=insert_mode,
        num_threads=num_threads,
        input_device=device,
        input_device_configured=input_device_configured,
        input_gain=input_gain,
        tail_padding_sec=tail_padding,
        max_duration_sec=max_duration,
        tray=_as_bool(data["tray"], "tray"),
        show_partials=_as_bool(data["show_partials"], "show_partials"),
        refiner_enabled=_as_bool(data["refiner_enabled"], "refiner_enabled"),
        refiner_model_dir=refiner_model_dir,
        voice_commands_enabled=_as_bool(data["voice_commands_enabled"], "voice_commands_enabled"),
        newline_mode=newline_mode,
        log_text=_as_bool(data["log_text"], "log_text"),
    )


def _write_json_atomic(cfg_path: Path, raw: dict[str, Any]) -> Path:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_name(cfg_path.name + ".tmp")
    tmp.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(cfg_path)
    return cfg_path


def create_default_config(path: Path | str | None = None) -> Path:
    """Создаёт config.json со всеми настройками по умолчанию."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    return _write_json_atomic(cfg_path, dict(DEFAULTS))


def _move_invalid_config(cfg_path: Path) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    backup = cfg_path.with_name(
        f"{cfg_path.stem}.invalid-{timestamp}{cfg_path.suffix}"
    )
    counter = 1
    while backup.exists():
        backup = cfg_path.with_name(
            f"{cfg_path.stem}.invalid-{timestamp}-{counter}{cfg_path.suffix}"
        )
        counter += 1
    cfg_path.replace(backup)
    return backup


@dataclass(frozen=True)
class ConfigLoadResult:
    config: Config
    backup_path: Path | None = None
    error: str | None = None

    @property
    def recovered(self) -> bool:
        return self.backup_path is not None


def load_config_or_reset(path: Path | str | None = None) -> ConfigLoadResult:
    """Загружает config.json; если он не подходит, откладывает его и создаёт дефолтный.

    Непригодный файл (битый JSON, неверные типы/значения) переносится рядом в
    ``*.invalid-YYYYMMDD-HHMMSS.json``, после чего на его месте создаётся новый
    config.json с настройками по умолчанию. Возвращает результат загрузки с путём
    к резервной копии и текстом исходной ошибки.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        return ConfigLoadResult(load_config(cfg_path))
    except ValueError as exc:
        if not cfg_path.exists():
            raise
        backup = _move_invalid_config(cfg_path)
        create_default_config(cfg_path)
        log.warning(
            "Файл настроек %s не подошёл (%s) — перенесён в %s; "
            "создан новый config.json с настройками по умолчанию.",
            cfg_path,
            exc,
            backup,
        )
        return ConfigLoadResult(
            load_config(cfg_path),
            backup_path=backup,
            error=str(exc),
        )


def save_config_value(path: Path | str | None, key: str, value: Any) -> Path:
    """Атомарно записывает одно поле в config.json, сохраняя остальные поля."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ошибка в {cfg_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"{cfg_path}: ожидался JSON-объект")
        raw = loaded
    raw[key] = value
    return _write_json_atomic(cfg_path, raw)


def save_input_device(path: Path | str | None, index: int | str) -> Path:
    """Записывает выбранный индекс микрофона (или 'default' для автовыбора)
    в config.json, сохраняя остальные поля."""
    value = index.strip() if isinstance(index, str) else int(index)
    return save_config_value(path, "input_device", value)
