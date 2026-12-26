"""Точка входа голосового ввода: Zipformer small ru (черновик) + GigaAM-v4 (финал).

Использование:
    .venv\\Scripts\\python.exe main.py            # с консолью и треем
    .venv\\Scripts\\pythonw.exe main.py           # скрыто, только трей и горячая клавиша
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import sys
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path

from voice_input.app import VoiceInputApp
from voice_input.config import (
    BASE_DIR,
    DEFAULT_CONFIG_PATH,
    load_config_or_reset,
    save_input_device,
)

log = logging.getLogger("voice_input")

# Имя мьютекса для защиты от запуска второго экземпляра приложения.
MUTEX_NAME = "Local\\VoiceInput"
ERROR_ALREADY_EXISTS = 183

LOG_FILENAME = "voice_input.log"
LOG_MAX_BYTES = 10_000_000  # 10 МБ: при старте лог больше этого размера обрезается пополам

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
_kernel32.CreateMutexW.restype = ctypes.c_void_p
_kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
_kernel32.CloseHandle.restype = wintypes.BOOL

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.MessageBoxW.argtypes = (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT)
_user32.MessageBoxW.restype = ctypes.c_int


def _show_message(text: str, title: str, error: bool = False) -> None:
    flags = 0x10 if error else 0x40  # MB_ICONERROR / MB_ICONINFORMATION
    try:
        _user32.MessageBoxW(None, text, title, flags)
    except Exception:  # noqa: BLE001
        pass


def _trim_log_file(log_path: Path, max_bytes: int = LOG_MAX_BYTES) -> None:
    """Обрезает лог при старте: если файл дорос до max_bytes и больше,
    удаляет самую старую половину и оставляет самую свежую (целыми строками)."""
    try:
        if not log_path.is_file() or log_path.stat().st_size < max_bytes:
            return
        data = log_path.read_bytes()
        # Режем посередине: свежую половину оставляем с начала следующей строки,
        # чтобы в начале лога не осталось обрывка строки без времени/уровня.
        cut = data.find(b"\n", len(data) // 2)
        if cut < 0:
            return
        tmp = log_path.with_name(log_path.name + ".trim.tmp")
        tmp.write_bytes(data[cut + 1:])
        tmp.replace(log_path)
    except OSError:
        pass


def _setup_logging() -> None:
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")

    log_path = BASE_DIR / LOG_FILENAME
    _trim_log_file(log_path)

    if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        log.addHandler(file_handler)

    if sys.stderr is not None and not any(
        type(h) is logging.StreamHandler for h in log.handlers
    ):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(fmt)
        log.addHandler(console)


def _acquire_single_instance() -> int | None:
    # CreateMutexW может вернуть уже существующий мьютекс без ошибки, а признак
    # «уже был» читается через GetLastError. Сбрасываем прошлое значение явно.
    ctypes.set_last_error(0)
    handle = _kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        raise OSError(ctypes.get_last_error(), "CreateMutexW завершился ошибкой")
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        _kernel32.CloseHandle(handle)
        return None
    return int(handle)


def _print_devices() -> int:
    from voice_input.audio import list_input_devices

    print("Устройства ввода (индекс: имя, частота по умолчанию):")
    for index, name, rate in list_input_devices():
        print(f"  {index}: {name} ({rate} Гц)")
    print(
        '\nВпишите в config.json нужный индекс, часть имени или "default" для автовыбора\n'
        '(системное устройство по умолчанию — переключается автоматически), например:\n'
        '  "input_device": 12\n  "input_device": "Microphone Array"\n  "input_device": "default"'
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Голосовой ввод в активное поле (Windows)")
    parser.add_argument("--config", help="путь к config.json (по умолчанию рядом с main.py)")
    parser.add_argument("--no-tray", action="store_true", help="запустить без иконки в трее")
    parser.add_argument("--list-devices", action="store_true", help="показать устройства ввода и выйти")
    args = parser.parse_args(argv)

    _setup_logging()

    if args.list_devices:
        return _print_devices()

    mutex = _acquire_single_instance()
    if mutex is None:
        log.info("Голосовой ввод уже запущен — второй экземпляр не запускаю.")
        _show_message("Голосовой ввод уже запущен.", "Голосовой ввод")
        return 0

    try:
        try:
            loaded = load_config_or_reset(args.config)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка чтения config.json")
            _show_message(
                f"Не удалось прочитать или заменить config.json:\n\n{exc}",
                "Голосовой ввод — ошибка настроек",
                error=True,
            )
            return 2

        config = loaded.config
        if loaded.recovered:
            _show_message(
                "Файл настроек не подошёл, поэтому перенесён как неактуальный:\n"
                f"{loaded.backup_path}\n\n"
                "Причина:\n"
                f"{loaded.error}\n\n"
                "На его месте создан новый config.json с настройками по умолчанию.",
                "Голосовой ввод — настройки сброшены",
                error=False,
            )

        if not config.input_device_configured:
            if sys.stdin is None or sys.stdout is None:
                log.warning(
                    "Микрофон не выбран в config.json, а консоли нет — "
                    "использую устройство по умолчанию. Один раз запустите start.bat, "
                    "чтобы выбрать микрофон."
                )
            else:
                from voice_input.audio import choose_input_device

                print("Микрофон ещё не выбран в config.json.")
                chosen = choose_input_device()
                if chosen is not None:
                    try:
                        cfg_path = save_input_device(args.config, chosen)
                        if isinstance(chosen, str):
                            log.info(
                                "Выбран автовыбор микрофона (системное устройство по "
                                "умолчанию), сохранён в %s.",
                                cfg_path,
                            )
                        else:
                            log.info(
                                "Выбран микрофон (индекс %d), сохранён в %s.", chosen, cfg_path
                            )
                    except Exception as exc:  # noqa: BLE001
                        log.warning("Не удалось сохранить input_device в config.json: %s", exc)
                    config = replace(
                        config, input_device=chosen, input_device_configured=True
                    )

        app = VoiceInputApp(
            config,
            tray_enabled=False if args.no_tray else None,
            config_path=args.config or DEFAULT_CONFIG_PATH,
        )
        try:
            app.run()
            return 0
        except KeyboardInterrupt:
            log.info("Остановлено пользователем (Ctrl+C).")
            return 0
        except Exception as exc:  # noqa: BLE001
            log.exception("Критическая ошибка")
            message = str(exc) or exc.__class__.__name__
            if isinstance(exc, FileNotFoundError):
                message += "\n\nСкачайте модель командой:\n  .venv\\Scripts\\python.exe download_model.py"
            _show_message(message, "Голосовой ввод — ошибка", error=True)
            return 1
    finally:
        _kernel32.CloseHandle(ctypes.c_void_p(mutex))


if __name__ == "__main__":
    sys.exit(main())
