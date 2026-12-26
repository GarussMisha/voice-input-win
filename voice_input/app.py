"""Главный цикл приложения: горячая клавиша -> запись -> распознавание -> вставка текста."""

from __future__ import annotations

import logging
import math
import os
import queue
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .audio import describe_input_device, is_auto_device, list_input_devices
from .config import (
    BASE_DIR,
    DEFAULT_CONFIG_PATH,
    INSERT_MODES,
    NEWLINE_MODES,
    REFINER_LANGUAGES,
    REPLACE_METHODS,
    Config,
    load_config,
    save_config_value,
    save_input_device,
)
from .hotkeys import HotkeyListener
from .recognizer import StreamingRecognizer
from .refiner import GigaAMRefiner
from .session import DecodeSession
from .text_ops import TextInjector
from .tray import (
    INSERT_MODE_LABELS,
    REPLACE_METHOD_LABELS,
    Tray,
    format_duration,
    format_gain_percent,
    format_seconds,
)

log = logging.getLogger("voice_input")

# Как часто проверять изменения config.json, секунды.
CONFIG_POLL_INTERVAL_SEC = 1.0

# Путь к логу, который открывает пункт меню «Открыть лог».
LOG_PATH = BASE_DIR / "voice_input.log"

# Поля настроек, которые применяются на лету, без перезапуска приложения.
HOT_RELOAD_FIELDS = (
    "input_device",
    "input_device_configured",
    "input_gain",
    "tail_padding_sec",
    "max_duration_sec",
    "show_partials",
    "insert_mode",
    "voice_commands_enabled",
    "newline_mode",
    "replace_method",
    "log_text",
)

# Поля, требующие перезапуска (модель, горячая клавиша, рефайнер, трей, потоки).
RESTART_REQUIRED_FIELDS = (
    "model_dir",
    "hotkey",
    "language",
    "num_threads",
    "tray",
    "refiner_enabled",
    "refiner_model_dir",
)


class VoiceInputApp:
    """Управляет состояниями idle -> recording -> finishing -> idle.

    Все события (от горячей клавиши, трея и фоновой сессии) попадают в одну
    очередь и обрабатываются в главном потоке, поэтому состояние не гоняется.
    """

    def __init__(
        self,
        config: Config | None = None,
        tray_enabled: bool | None = None,
        config_path: str | Path | None = None,
    ):
        self.config = config or load_config()
        if config_path is not None:
            self._config_path: Path | None = Path(config_path)
        elif config is None:
            self._config_path = DEFAULT_CONFIG_PATH
        else:
            # Готовый Config без пути (например, в тестах) — файл не отслеживаем.
            self._config_path = None
        self._config_signature = self._config_file_signature()
        self._next_config_check = 0.0
        self._tray_enabled = tray_enabled
        self._events: queue.Queue[tuple[str, int | None, str]] = queue.Queue()
        self._recognizer: StreamingRecognizer | None = None
        self._refiner: GigaAMRefiner | None = None
        self._injector: TextInjector | None = None
        self._hotkeys: HotkeyListener | None = None
        self._tray: Tray | None = None
        self._session: DecodeSession | None = None
        self._state = "idle"
        self._quit = False
        self._injection_error_notified = False

    # --- события из других потоков (не должны блокироваться) ---------------

    def _post(self, kind: str, session_id: int | None = None, text: str = "") -> None:
        self._events.put((kind, session_id, text))

    def _on_hotkey(self, action: str) -> None:
        self._post("toggle" if action == "toggle" else "cancel")

    def _on_tray_event(self, event: str) -> None:
        self._post(event)

    # --- запуск / остановка ---------------------------------------------------

    def run(self) -> None:
        cfg = self.config
        try:
            log.info("Загрузка модели Zipformer small ru (черновик) из %s", cfg.model_dir)
            self._recognizer = StreamingRecognizer(
                cfg.model_dir,
                num_threads=cfg.num_threads,
                language=cfg.language,
            )
            log.info(
                "Модель загружена (язык=%s, потоков=%d, режим вставки=%s).",
                cfg.language,
                cfg.num_threads,
                cfg.insert_mode,
            )
            self._load_refiner(cfg)

            selected_index: int | None = None
            try:
                index, name, rate = describe_input_device(cfg.input_device)
                selected_index = index
                if cfg.input_device is None:
                    source = "по умолчанию"
                elif is_auto_device(cfg.input_device):
                    source = "авто — системное устройство по умолчанию"
                else:
                    source = f"из config.json: {cfg.input_device!r}"
                log.info(
                    "Микрофон (%s): %s (индекс %d, %d Гц).",
                    source,
                    name,
                    index,
                    rate,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("Не удалось определить микрофон: %s", exc)

            devices: list[tuple[int, str, int]] = []
            try:
                devices = list_input_devices()
                log.info("Доступные устройства ввода (%d):", len(devices))
                for index, name, rate in devices:
                    marker = "  <- используется" if index == selected_index else ""
                    log.info("  %d: %s (%d Гц)%s", index, name, rate, marker)
            except Exception as exc:  # noqa: BLE001
                log.warning("Не удалось получить список устройств ввода: %s", exc)

            self._injector = TextInjector(
                cfg.insert_mode,
                newline_mode=cfg.newline_mode,
                replace_method=cfg.replace_method,
            )

            self._hotkeys = HotkeyListener(cfg.hotkey, self._on_hotkey)
            self._hotkeys.start()
            log.info("Горячая клавиша: %s", cfg.hotkey)

            tray_wanted = cfg.tray if self._tray_enabled is None else self._tray_enabled
            tray = Tray(
                self._on_tray_event,
                enabled=tray_wanted,
                input_gain=self.config.input_gain,
                settings=self._tray_settings(self.config),
                input_devices=devices,
            )
            if tray.start():
                self._tray = tray
                tray.set_state("idle")
                tray.notify(
                    f"Готово. {cfg.hotkey} — начать/остановить ввод, Esc — отменить."
                )
            else:
                log.info("Работаю без иконки в трее (управление только горячей клавишей).")

            log.info("Готов к работе. Нажмите %s, чтобы начать ввод.", cfg.hotkey)
            self._event_loop()
        finally:
            self._shutdown()

    @staticmethod
    def _tray_settings(cfg: Config) -> dict[str, Any]:
        """Настройки для меню трея (горячие — редактируемые, остальные — просмотр)."""
        return {
            "input_gain": cfg.input_gain,
            "input_device": cfg.input_device,
            "insert_mode": cfg.insert_mode,
            "show_partials": cfg.show_partials,
            "voice_commands_enabled": cfg.voice_commands_enabled,
            "newline_mode": cfg.newline_mode,
            "replace_method": cfg.replace_method,
            "log_text": cfg.log_text,
            "max_duration_sec": cfg.max_duration_sec,
            "tail_padding_sec": cfg.tail_padding_sec,
            "hotkey": cfg.hotkey,
            "language": cfg.language,
            "num_threads": cfg.num_threads,
            "refiner_enabled": cfg.refiner_enabled,
            "model_dir": cfg.model_dir,
            "refiner_model_dir": cfg.refiner_model_dir,
        }

    def _sync_tray_settings(self) -> None:
        if self._tray is not None:
            self._tray.set_settings(self._tray_settings(self.config))

    def _load_refiner(self, cfg: Config) -> None:
        if not cfg.refiner_enabled:
            log.info("Уточнение текста GigaAM-v4 отключено (refiner_enabled=false).")
            return
        if cfg.language not in REFINER_LANGUAGES:
            log.info(
                "GigaAM-v4 поддерживает только %s (язык=%s) — уточнение отключено.",
                "/".join(REFINER_LANGUAGES),
                cfg.language,
            )
            return
        if not cfg.refiner_model_dir.is_dir():
            log.warning(
                "Модель GigaAM-v4 не найдена: %s — работаю без уточнения (только Zipformer). "
                "Запустите download_model.py или отключите refiner_enabled в config.json.",
                cfg.refiner_model_dir,
            )
            return
        refiner = GigaAMRefiner(cfg.refiner_model_dir)
        started_at = time.monotonic()
        try:
            refiner.start()
        except Exception as exc:  # noqa: BLE001
            refiner.close()
            log.warning(
                "Рефайнер GigaAM-v4 недоступен (%s). Работаю в базовом режиме Zipformer.",
                exc,
            )
            return
        self._refiner = refiner
        log.info(
            "Рефайнер GigaAM-v4 загружен за %.2f с (%s).",
            time.monotonic() - started_at,
            cfg.refiner_model_dir,
        )

    def _event_loop(self) -> None:
        while not self._quit:
            self._maybe_reload_config()
            try:
                kind, sid, text = self._events.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._dispatch(kind, sid, text)
            except Exception:  # noqa: BLE001
                log.exception("Необработанная ошибка при событии %s", kind)
                self._recover_after_error()

    def _config_file_signature(self) -> tuple[int, int] | None:
        path = self._config_path
        if path is None:
            return None
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _maybe_reload_config(self, force: bool = False) -> str:
        """Перечитывает config.json, если файл изменился, и применяет горячие поля.

        Возвращает ``"applied"`` (файл перечитан), ``"unchanged"`` (меняться нечему)
        или ``"error"`` (файл не найден/не читается — остаются прежние настройки).
        """
        path = self._config_path
        if path is None:
            return "unchanged"
        now = time.monotonic()
        if not force and now < self._next_config_check:
            return "unchanged"
        self._next_config_check = now + CONFIG_POLL_INTERVAL_SEC
        signature = self._config_file_signature()
        if signature == self._config_signature:
            return "unchanged"
        self._config_signature = signature
        if signature is None:
            return "error"
        try:
            new_cfg = load_config(path)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Не удалось перечитать %s: %s — оставляю прежние настройки.",
                path,
                exc,
            )
            return "error"
        self._apply_reloaded_config(new_cfg)
        return "applied"

    def _apply_reloaded_config(self, new_cfg: Config) -> None:
        old = self.config
        updates: dict[str, object] = {}
        changes: list[str] = []
        for name in HOT_RELOAD_FIELDS:
            old_value = getattr(old, name)
            new_value = getattr(new_cfg, name)
            if old_value != new_value:
                updates[name] = new_value
                if name == "input_gain":
                    changes.append(
                        f"input_gain: {format_gain_percent(old_value)} → "
                        f"{format_gain_percent(new_value)}"
                    )
                else:
                    changes.append(f"{name}: {old_value!r} → {new_value!r}")

        restart_changes = [
            name
            for name in RESTART_REQUIRED_FIELDS
            if getattr(old, name) != getattr(new_cfg, name)
        ]

        if changes:
            self.config = replace(old, **updates)
            if self._injector is not None:
                if "insert_mode" in updates:
                    self._injector.mode = self.config.insert_mode
                if "newline_mode" in updates:
                    self._injector.newline_mode = self.config.newline_mode
                if "replace_method" in updates:
                    self._injector.replace_method = self.config.replace_method
            self._sync_tray_settings()
            if self._tray is not None and "input_gain" in updates:
                self._tray.set_input_gain(self.config.input_gain)
            log.info(
                "Настройки перечитаны из %s: %s.",
                self._config_path,
                "; ".join(changes),
            )
            if "input_gain" in updates:
                self._notify(
                    f"Чувствительность микрофона: "
                    f"{format_gain_percent(self.config.input_gain)}."
                )
        if restart_changes:
            log.info(
                "Настройки %s вступят в силу только после перезапуска приложения.",
                ", ".join(restart_changes),
            )

    def _dispatch(self, kind: str, sid: int | None, text: str) -> None:
        if kind == "toggle":
            self._handle_toggle()
        elif kind.startswith("gain:"):
            self._handle_gain_change(kind.split(":", 1)[1])
        elif kind.startswith("setting:"):
            self._handle_setting_change(kind)
        elif kind == "open_config":
            self._open_path(self._config_path or DEFAULT_CONFIG_PATH, "config.json")
        elif kind == "open_log":
            self._open_path(LOG_PATH, "лог")
        elif kind == "open_folder":
            self._open_path(BASE_DIR, "папку проекта")
        elif kind == "reload_config":
            self._handle_manual_reload()
        elif kind == "cancel":
            self._handle_cancel()
        elif kind == "quit":
            self._handle_quit()
        elif kind == "partial":
            self._handle_partial(sid, text)
        elif kind == "final":
            self._handle_final(sid, text)
        elif kind == "canceled":
            self._handle_canceled(sid)
        elif kind == "error":
            self._handle_error(sid, text)
        elif kind == "flash_done":
            if self._tray is not None:
                self._tray.restore_icon()
        else:
            log.debug("Неизвестное событие: %r", kind)

    # --- управление состоянием ------------------------------------------------

    def _set_state(self, state: str, tray_state: str | None = None, status: str = "") -> None:
        self._state = state
        if self._tray is not None:
            self._tray.set_state(tray_state or state, status)

    def _notify(self, message: str, title: str = "Голосовой ввод") -> None:
        if self._tray is not None:
            self._tray.notify(message, title)

    def _handle_toggle(self) -> None:
        if self._state == "idle":
            self._maybe_reload_config(force=True)
            self._start_recording()
        elif self._state == "recording":
            self._stop_recording()
        else:
            log.debug("Переключение во время обработки проигнорировано.")

    def _handle_gain_change(self, raw_value: str) -> None:
        try:
            gain = float(raw_value)
        except ValueError:
            log.warning("Некорректная чувствительность микрофона: %r", raw_value)
            return
        if not math.isfinite(gain) or not (0.0 <= gain <= 10.0):
            log.warning(
                "Чувствительность %s вне диапазона 0..10 — не применяю.", raw_value
            )
            return
        self._set_input_gain(gain)

    def _set_input_gain(self, gain: float) -> None:
        gain = float(gain)
        self.config = replace(self.config, input_gain=gain)
        if self._tray is not None:
            self._tray.set_input_gain(gain)
        self._persist_config_value("input_gain", gain)
        log.info(
            "Чувствительность микрофона установлена: %s.",
            format_gain_percent(gain),
        )
        self._notify(f"Чувствительность микрофона: {format_gain_percent(gain)}.")

    def _persist_config_value(self, key: str, value: Any) -> None:
        """Сохраняет одно поле в config.json и запоминает сигнатуру файла."""
        path = self._config_path
        if path is None:
            return
        try:
            if key == "input_device":
                save_input_device(path, value if value is not None else "default")
            else:
                save_config_value(path, key, value)
            self._config_signature = self._config_file_signature()
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось сохранить %s в %s: %s", key, path, exc)

    @staticmethod
    def _parse_bool_setting(raw: str) -> bool | None:
        text = raw.strip().lower()
        if text in ("1", "true", "yes", "on", "да"):
            return True
        if text in ("0", "false", "no", "off", "нет"):
            return False
        return None

    @staticmethod
    def _parse_number_setting(raw: str, name: str) -> float | None:
        try:
            value = float(raw.strip())
        except ValueError:
            log.warning("Некорректное значение %s из трея: %r", name, raw)
            return None
        if not math.isfinite(value):
            log.warning("Некорректное значение %s из трея: %r", name, raw)
            return None
        return value

    def _handle_setting_change(self, kind: str) -> None:
        parts = kind.split(":", 2)
        if len(parts) != 3:
            log.warning("Некорректное событие настройки из трея: %r", kind)
            return
        _, name, raw = parts

        if name == "input_device":
            text = raw.strip().lower()
            if text in ("", "auto", "default"):
                device: str | int = "default"
                display = "авто (системное устройство)"
            else:
                try:
                    device = int(text)
                except ValueError:
                    log.warning("Некорректный input_device из трея: %r", raw)
                    return
                if device < 0:
                    log.warning("Некорректный input_device из трея: %r", raw)
                    return
                display = f"устройство {device}"
            self.config = replace(
                self.config, input_device=device, input_device_configured=True
            )
            self._persist_config_value("input_device", device)
            self._sync_tray_settings()
            log.info("Микрофон выбран из трея: %s.", display)
            self._notify(f"Микрофон: {display}.")
            return

        if name == "insert_mode":
            mode = raw.strip().lower()
            if mode not in INSERT_MODES:
                log.warning("Некорректный режим вставки из трея: %r", raw)
                return
            self.config = replace(self.config, insert_mode=mode)
            if self._injector is not None:
                self._injector.mode = mode
            self._persist_config_value("insert_mode", mode)
            self._sync_tray_settings()
            log.info("Режим вставки выбран из трея: %s.", mode)
            self._notify(f"Режим вставки: {INSERT_MODE_LABELS[mode].lower()}.")
            return

        if name == "newline_mode":
            mode = raw.strip().lower()
            if mode not in NEWLINE_MODES:
                log.warning("Некорректный режим переноса строки из трея: %r", raw)
                return
            self.config = replace(self.config, newline_mode=mode)
            if self._injector is not None:
                self._injector.newline_mode = mode
            self._persist_config_value("newline_mode", mode)
            self._sync_tray_settings()
            label = "Shift+Enter" if mode == "shift_enter" else "Enter"
            log.info("Режим переноса строки выбран из трея: %s.", mode)
            self._notify(f"Перенос строки: {label}.")
            return

        if name == "replace_method":
            method = raw.strip().lower()
            if method not in REPLACE_METHODS:
                log.warning("Некорректный способ замены черновика из трея: %r", raw)
                return
            self.config = replace(self.config, replace_method=method)
            if self._injector is not None:
                self._injector.replace_method = method
            self._persist_config_value("replace_method", method)
            self._sync_tray_settings()
            log.info("Способ замены черновика выбран из трея: %s.", method)
            self._notify(
                f"Замена черновика: {REPLACE_METHOD_LABELS[method].lower()}."
            )
            return

        if name in ("show_partials", "voice_commands_enabled", "log_text"):
            value = self._parse_bool_setting(raw)
            if value is None:
                log.warning("Некорректное значение %s из трея: %r", name, raw)
                return
            self.config = replace(self.config, **{name: value})
            self._persist_config_value(name, value)
            self._sync_tray_settings()
            titles = {
                "show_partials": "Показывать черновик",
                "voice_commands_enabled": "Голосовые команды",
                "log_text": "Запись распознанного текста в лог",
            }
            log.info("%s: %s.", titles[name], "вкл" if value else "выкл")
            self._notify(f"{titles[name]}: {'вкл' if value else 'выкл'}.")
            return

        if name == "max_duration_sec":
            seconds = self._parse_number_setting(raw, name)
            if seconds is None:
                return
            if seconds < 3:
                log.warning("max_duration_sec=%s меньше 3 с — не применяю.", raw)
                return
            stored: Any = int(seconds) if seconds.is_integer() else seconds
            self.config = replace(self.config, max_duration_sec=seconds)
            self._persist_config_value(name, stored)
            self._sync_tray_settings()
            log.info("Максимальная длительность: %s.", format_duration(seconds))
            self._notify(f"Максимальная длительность: {format_duration(seconds)}.")
            return

        if name == "tail_padding_sec":
            seconds = self._parse_number_setting(raw, name)
            if seconds is None:
                return
            if not (0.0 <= seconds <= 3.0):
                log.warning("tail_padding_sec=%s вне диапазона 0..3 — не применяю.", raw)
                return
            self.config = replace(self.config, tail_padding_sec=seconds)
            self._persist_config_value(name, seconds)
            self._sync_tray_settings()
            log.info("Хвост после остановки: %s.", format_seconds(seconds))
            self._notify(f"Хвост после остановки: {format_seconds(seconds)}.")
            return

        log.warning("Неизвестная настройка из трея: %r", name)

    def _handle_manual_reload(self) -> None:
        path = self._config_path
        if path is None or not path.exists():
            log.info("Перечитывание настроек из трея: config.json не найден.")
            self._notify("config.json не найден.")
            return
        status = self._maybe_reload_config(force=True)
        if status == "applied":
            self._notify("Настройки перечитаны из config.json.")
        elif status == "error":
            self._notify("Не удалось перечитать config.json — подробности в логе.")
        else:
            self._notify("В config.json нет изменений.")

    def _open_path(self, path: Path, what: str) -> None:
        if not path.exists():
            log.warning("Не удалось открыть %s: путь не найден: %s", what, path)
            self._notify(f"Не найдено: {path}")
            return
        try:
            startfile = getattr(os, "startfile", None)
            if startfile is not None:
                startfile(str(path))
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось открыть %s (%s): %s", what, path, exc)
            self._notify(f"Не удалось открыть {what}: {exc}", "Ошибка")

    def _start_recording(self) -> None:
        if self._recognizer is None:
            log.error("Распознаватель не загружен.")
            return
        assert self._injector is not None
        self._injector.reset()
        self._injection_error_notified = False
        session = DecodeSession(
            self._recognizer,
            self.config,
            emit=self._post,
            refiner=self._refiner,
        )
        self._session = session
        self._set_state("recording")
        if self._tray is not None:
            # Жёлтая вспышка иконки на 100 мс — отклик на нажатие кнопки ввода.
            self._tray.flash()
        if self._hotkeys is not None:
            self._hotkeys.set_cancel_enabled(True)
        session.start()
        log.info("● Запись начата (сессия #%d).", session.id)

    def _stop_recording(self) -> None:
        session = self._session
        if session is None:
            self._finish_state()
            return
        session.request_stop()
        self._set_state("finishing")
        log.info("■ Запись остановлена — распознаю остаток…")

    def _finish_state(self) -> None:
        self._session = None
        self._set_state("idle")
        if self._hotkeys is not None:
            self._hotkeys.set_cancel_enabled(False)

    def _undo_injection(self) -> None:
        if self._injector is None:
            return
        try:
            self._injector.undo()
        except OSError as exc:
            log.error("Не удалось удалить вставленный текст: %s", exc)

    def _handle_partial(self, sid: int | None, text: str) -> None:
        session = self._session
        if session is None or sid != session.id:
            return
        if self._state != "recording":
            # Пока идёт финальная обработка, частичные гипотезы не вставляем:
            # итоговый текст придёт в событии final.
            return
        if self.config.insert_mode != "live" or not self.config.show_partials:
            return
        assert self._injector is not None
        try:
            self._injector.update(text, final=False)
        except OSError as exc:
            # SendInput заблокирован (например, активное окно запущено от админа).
            log.error("Не удалось вставить промежуточный текст: %s", exc)
            if not self._injection_error_notified:
                self._injection_error_notified = True
                self._notify(
                    "Не удалось вставить текст в активное окно. "
                    "Если окно запущено от имени администратора, запустите голосовой ввод так же.",
                    "Ошибка вставки",
                )
            session.request_cancel()
            self._set_state("finishing", tray_state="finishing", status="отмена…")

    @staticmethod
    def _with_trailing_space(text: str) -> str:
        """Добавляет пробел в конец диктовки, чтобы следующая не прилипала к ней."""
        if not text or text.endswith((" ", "\t", "\n", "\r")):
            return text
        return text + " "

    def _log_text_result(self, message: str, text: str) -> None:
        # По умолчанию текст диктовки в лог не пишем (приватность).
        if self.config.log_text:
            log.info("%s (%d симв.): %s", message, len(text), text)
        else:
            log.info("%s (%d симв.).", message, len(text))

    def _handle_final(self, sid: int | None, text: str) -> None:
        session = self._session
        if session is None or sid != session.id:
            return
        assert self._injector is not None
        mode = self.config.insert_mode
        insert_text = text if mode == "clipboard" else self._with_trailing_space(text)
        failed = False
        try:
            self._injector.update(insert_text, final=True)
        except OSError as exc:
            failed = True
            log.error("Не удалось вставить итоговый текст: %s", exc)
            # Могло вставиться частично (например, Backspace прошёл, а type_text нет) —
            # откатываем то, что TextInjector считает вставленным.
            self._undo_injection()
            self._notify(
                "Не удалось вставить текст в активное окно: " + str(exc),
                "Ошибка вставки",
            )
        finally:
            # Итог зафиксирован или откачен: последующая отмена не должна его удалять.
            self._injector.reset()

        if not failed:
            if text.strip():
                if mode == "clipboard":
                    self._log_text_result("Текст скопирован в буфер обмена", text)
                    self._notify("Текст скопирован в буфер обмена.")
                else:
                    self._log_text_result("Текст вставлен", insert_text)
            else:
                log.info("Речь не распознана — пустой результат.")
        self._finish_state()

    def _handle_cancel(self) -> None:
        if self._state == "idle" or self._session is None:
            return
        self._session.request_cancel()
        if self._state != "finishing":
            self._set_state("finishing", tray_state="finishing", status="отмена…")
        log.info("Запрошена отмена ввода (Esc / меню трея).")

    def _handle_canceled(self, sid: int | None) -> None:
        session = self._session
        if session is None or sid != session.id:
            return
        self._undo_injection()
        if self._injector is not None:
            self._injector.reset()
        log.info("Ввод отменён (сессия #%d).", sid)
        self._finish_state()

    def _handle_error(self, sid: int | None, message: str) -> None:
        session = self._session
        if session is None or sid != session.id:
            log.error("Ошибка фоновой сессии: %s", message)
            return
        self._undo_injection()
        if self._injector is not None:
            self._injector.reset()
        log.error("Ошибка сессии #%d: %s", sid, message)
        self._notify(message, "Ошибка голосового ввода")
        self._finish_state()

    def _recover_after_error(self) -> None:
        session = self._session
        if session is not None:
            session.request_cancel()
            session.join(timeout=1.0)
        self._undo_injection()
        if self._injector is not None:
            self._injector.reset()
        self._finish_state()

    def _handle_quit(self) -> None:
        log.info("Выход по запросу.")
        self._quit = True
        session = self._session
        if session is not None:
            session.request_cancel()
            session.join(timeout=3.0)
            self._undo_injection()
            if self._injector is not None:
                self._injector.reset()
            self._session = None

    def _shutdown(self) -> None:
        session = self._session
        if session is not None:
            session.request_cancel()
            session.join(timeout=1.0)
            self._session = None
        if self._hotkeys is not None:
            try:
                self._hotkeys.set_cancel_enabled(False)
                self._hotkeys.stop()
            except Exception:  # noqa: BLE001
                log.exception("Ошибка остановки обработчика горячей клавиши")
            self._hotkeys = None
        if self._tray is not None:
            self._tray.stop()
            self._tray = None
        if self._refiner is not None:
            self._refiner.close()
            self._refiner = None
        log.info("Голосовой ввод остановлен.")


def create_app(config_path: str | Path | None = None) -> VoiceInputApp:
    cfg = load_config(config_path)
    return VoiceInputApp(cfg, config_path=config_path or DEFAULT_CONFIG_PATH)
