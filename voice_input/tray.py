"""Иконка в системном трее и всплывающие уведомления (pystray + Pillow)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from PIL import Image, ImageDraw

log = logging.getLogger("voice_input")

STATE_TITLES = {
    "idle": "Голосовой ввод: готов",
    "recording": "Голосовой ввод: идёт запись…",
    "finishing": "Голосовой ввод: обрабатываю…",
    "error": "Голосовой ввод: ошибка",
}

_STATE_COLORS = {
    "idle": (47, 111, 237),
    "recording": (229, 72, 77),
    "finishing": (245, 165, 36),
    "error": (139, 92, 246),
    "flash": (250, 204, 21),
}

# Длительность жёлтой вспышки иконки после нажатия кнопки ввода, секунды.
FLASH_DURATION_SEC = 0.1

# Быстрые варианты чувствительности микрофона в меню трея (множитель input_gain).
GAIN_OPTIONS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

# Подписи режимов вставки в меню трея.
INSERT_MODE_LABELS = {
    "live": "По мере речи",
    "on_stop": "После остановки",
    "clipboard": "В буфер обмена",
}

# Подписи вариантов переноса строки в меню трея.
NEWLINE_MODE_LABELS = {
    "enter": "Enter",
    "shift_enter": "Shift+Enter",
}

# Подписи способов замены черновика в меню трея.
REPLACE_METHOD_LABELS = {
    "backspace": "Backspace",
    "clipboard": "Через буфер обмена",
}

# Готовые варианты «редких» настроек в меню трея.
DURATION_OPTIONS = (30.0, 60.0, 120.0, 300.0, 600.0)
TAIL_PADDING_OPTIONS = (0.3, 0.5, 0.8, 1.2)


def format_gain_percent(gain: float) -> str:
    return f"{gain * 100:g}%"


def format_seconds(seconds: float) -> str:
    return f"{seconds:g} с"


def format_duration(seconds: float) -> str:
    if seconds >= 60 and abs(seconds % 60) < 1e-9:
        return f"{seconds / 60:g} мин"
    return format_seconds(seconds)


def _is_auto_device(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("", "default", "auto")
    return False


def make_icon_image(state: str = "idle", size: int = 64) -> Image.Image:
    """Рисует простой значок микрофона цветом состояния."""
    color = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((2, 2, size - 3, size - 3), fill=color + (255,))

    white = (255, 255, 255, 255)
    cx = size / 2
    scale = size / 64.0
    # Капсула микрофона.
    draw.rounded_rectangle(
        (
            cx - 7 * scale,
            12 * scale,
            cx + 7 * scale,
            35 * scale,
        ),
        radius=int(7 * scale),
        fill=white,
    )
    # Дуга-держатель.
    draw.arc(
        (
            cx - 13 * scale,
            21 * scale,
            cx + 13 * scale,
            43 * scale,
        ),
        start=0,
        end=180,
        fill=white,
        width=max(2, int(3 * scale)),
    )
    # Ножка и основание.
    draw.line(
        (cx, 43 * scale, cx, 51 * scale),
        fill=white,
        width=max(2, int(3 * scale)),
    )
    draw.line(
        (cx - 8 * scale, 51 * scale, cx + 8 * scale, 51 * scale),
        fill=white,
        width=max(2, int(3 * scale)),
    )
    return img


class Tray:
    """Иконка в трее. События: 'toggle', 'cancel', 'quit', 'flash_done'."""

    def __init__(
        self,
        on_event: Callable[[str], None],
        enabled: bool = True,
        input_gain: float = 1.0,
        settings: Mapping[str, Any] | None = None,
        input_devices: Iterable[tuple[int, str, int]] = (),
    ):
        self._on_event = on_event
        self.enabled = enabled
        self._input_gain = float(input_gain)
        self._input_device: Any = None
        self._insert_mode = "live"
        self._newline_mode = "enter"
        self._replace_method = "backspace"
        self._show_partials = True
        self._voice_commands_enabled = True
        self._log_text = False
        self._max_duration_sec = 120.0
        self._tail_padding_sec = 0.8
        self._hotkey = "ctrl+alt+space"
        self._language = "ru"
        self._num_threads = 2
        self._refiner_enabled = True
        self._model_dir = ""
        self._refiner_model_dir = ""
        self._input_devices: list[tuple[int, str, int]] = [
            (int(index), str(name), int(rate)) for index, name, rate in input_devices
        ]
        if settings:
            self._store_settings(settings)
        self._icon = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._state = "idle"
        self._status = ""
        self._start_error: BaseException | None = None
        self._flash_timer: threading.Timer | None = None

    def _store_settings(self, values: Mapping[str, Any]) -> None:
        """Обновляет значения, отображаемые в меню (без обращения к иконке)."""
        if "input_gain" in values:
            self._input_gain = float(values["input_gain"])
        if "input_device" in values:
            self._input_device = values["input_device"]
        if "insert_mode" in values:
            self._insert_mode = str(values["insert_mode"])
        if "newline_mode" in values:
            self._newline_mode = str(values["newline_mode"]).strip().lower()
        if "replace_method" in values:
            self._replace_method = str(values["replace_method"]).strip().lower()
        if "show_partials" in values:
            self._show_partials = bool(values["show_partials"])
        if "voice_commands_enabled" in values:
            self._voice_commands_enabled = bool(values["voice_commands_enabled"])
        if "log_text" in values:
            self._log_text = bool(values["log_text"])
        if "max_duration_sec" in values:
            self._max_duration_sec = float(values["max_duration_sec"])
        if "tail_padding_sec" in values:
            self._tail_padding_sec = float(values["tail_padding_sec"])
        if "hotkey" in values:
            self._hotkey = str(values["hotkey"])
        if "language" in values:
            self._language = str(values["language"])
        if "num_threads" in values:
            self._num_threads = int(values["num_threads"])
        if "refiner_enabled" in values:
            self._refiner_enabled = bool(values["refiner_enabled"])
        if "model_dir" in values:
            self._model_dir = str(values["model_dir"])
        if "refiner_model_dir" in values:
            self._refiner_model_dir = str(values["refiner_model_dir"])

    def set_settings(self, values: Mapping[str, Any]) -> None:
        """Синхронизирует меню с текущими настройками приложения."""
        self._store_settings(values)
        self._refresh_menu()

    def _refresh_menu(self) -> None:
        if self._icon is None:
            return
        try:
            self._icon.update_menu()
        except Exception:  # noqa: BLE001
            log.debug("Не удалось обновить меню трея", exc_info=True)

    def _selected_device_index(self) -> int | None:
        value = self._input_device
        if _is_auto_device(value):
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        text = str(value).strip()
        if text.isdigit():
            return int(text)
        needle = text.lower()
        for index, name, _rate in self._input_devices:
            if needle == name.lower() or needle in name.lower():
                return index
        return -1

    def _input_device_label(self) -> str:
        if _is_auto_device(self._input_device):
            return "Авто (системное устройство)"
        index = self._selected_device_index()
        for dev_index, name, _rate in self._input_devices:
            if dev_index == index:
                return name if len(name) <= 44 else name[:43] + "…"
        if index is not None and index >= 0:
            return f"Устройство {index}"
        return str(self._input_device)

    @property
    def state(self) -> str:
        return self._state

    def _build_menu(self, pystray):
        """Собирает меню иконки (вынесено отдельно, чтобы проверять в тестах)."""
        def gain_action(value: float):
            def action(icon, item) -> None:
                self._emit(f"gain:{value:g}")

            return action

        def setting_action(name: str, value: object):
            def action(icon, item) -> None:
                self._emit(f"setting:{name}:{value}")

            return action

        def event_action(event: str):
            def action(icon, item) -> None:
                self._emit(event)

            return action

        gain_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    format_gain_percent(gain),
                    gain_action(gain),
                    checked=lambda item, value=gain: abs(self._input_gain - value) < 1e-9,
                )
                for gain in GAIN_OPTIONS
            ]
        )

        insert_mode_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    f"{label} ({mode})",
                    setting_action("insert_mode", mode),
                    radio=True,
                    checked=lambda item, value=mode: self._insert_mode == value,
                )
                for mode, label in INSERT_MODE_LABELS.items()
            ]
        )

        newline_mode_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    label,
                    setting_action("newline_mode", mode),
                    radio=True,
                    checked=lambda item, value=mode: self._newline_mode == value,
                )
                for mode, label in NEWLINE_MODE_LABELS.items()
            ]
        )

        replace_method_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    label,
                    setting_action("replace_method", method),
                    radio=True,
                    checked=lambda item, value=method: self._replace_method == value,
                )
                for method, label in REPLACE_METHOD_LABELS.items()
            ]
        )

        device_items = [
            pystray.MenuItem(
                "Авто (системное устройство)",
                setting_action("input_device", "auto"),
                radio=True,
                checked=lambda item: _is_auto_device(self._input_device),
            )
        ]
        if self._input_devices:
            for index, name, _rate in self._input_devices:
                device_items.append(
                    pystray.MenuItem(
                        f"{index}: {name}",
                        setting_action("input_device", index),
                        radio=True,
                        checked=lambda item, idx=index: (
                            not _is_auto_device(self._input_device)
                            and self._selected_device_index() == idx
                        ),
                    )
                )
        else:
            device_items.append(
                pystray.MenuItem("Устройства не найдены", None, enabled=False)
            )
        device_menu = pystray.Menu(*device_items)

        duration_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    format_duration(seconds),
                    setting_action("max_duration_sec", f"{seconds:g}"),
                    radio=True,
                    checked=lambda item, value=seconds: (
                        abs(self._max_duration_sec - value) < 1e-9
                    ),
                )
                for seconds in DURATION_OPTIONS
            ]
        )

        tail_padding_menu = pystray.Menu(
            *[
                pystray.MenuItem(
                    format_seconds(seconds),
                    setting_action("tail_padding_sec", f"{seconds:g}"),
                    radio=True,
                    checked=lambda item, value=seconds: (
                        abs(self._tail_padding_sec - value) < 1e-9
                    ),
                )
                for seconds in TAIL_PADDING_OPTIONS
            ]
        )

        restart_menu = pystray.Menu(
            pystray.MenuItem(
                lambda item: f"Горячая клавиша: {self._hotkey}",
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda item: f"Язык: {self._language}",
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda item: f"Потоки: {self._num_threads}",
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda item: (
                    f"Рефайнер GigaAM: {'вкл' if self._refiner_enabled else 'выкл'}"
                ),
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda item: (
                    "Модель: "
                    + (Path(self._model_dir).name if self._model_dir else "—")
                ),
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda item: (
                    "Модель рефайнера: "
                    + (
                        Path(self._refiner_model_dir).name
                        if self._refiner_model_dir
                        else "—"
                    )
                ),
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                "Меняются в config.json (нужен перезапуск)",
                None,
                enabled=False,
            ),
        )

        return pystray.Menu(
            pystray.MenuItem(
                self._toggle_label,
                lambda icon, item: self._emit("toggle"),
                default=True,
                enabled=lambda item: self._state in ("idle", "recording"),
            ),
            pystray.MenuItem(
                "Отменить ввод (Esc)",
                lambda icon, item: self._emit("cancel"),
                enabled=lambda item: self._state in ("recording", "finishing"),
            ),
            pystray.MenuItem(
                lambda item: (
                    f"Чувствительность микрофона: {format_gain_percent(self._input_gain)}"
                ),
                gain_menu,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda item: (
                    f"Режим вставки: "
                    f"{INSERT_MODE_LABELS.get(self._insert_mode, self._insert_mode)}"
                ),
                insert_mode_menu,
            ),
            pystray.MenuItem(
                lambda item: (
                    f"Перенос строки: "
                    f"{NEWLINE_MODE_LABELS.get(self._newline_mode, self._newline_mode)}"
                ),
                newline_mode_menu,
            ),
            pystray.MenuItem(
                lambda item: (
                    f"Замена черновика: "
                    f"{REPLACE_METHOD_LABELS.get(self._replace_method, self._replace_method)}"
                ),
                replace_method_menu,
            ),
            pystray.MenuItem(
                lambda item: f"Микрофон: {self._input_device_label()}",
                device_menu,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda item: (
                    f"Максимальная длительность: {format_duration(self._max_duration_sec)}"
                ),
                duration_menu,
            ),
            pystray.MenuItem(
                lambda item: (
                    f"Хвост после остановки: {format_seconds(self._tail_padding_sec)}"
                ),
                tail_padding_menu,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Показывать черновик по мере речи",
                lambda icon, item: self._emit(
                    f"setting:show_partials:{0 if self._show_partials else 1}"
                ),
                checked=lambda item: self._show_partials,
            ),
            pystray.MenuItem(
                "Голосовые команды",
                lambda icon, item: self._emit(
                    "setting:voice_commands_enabled:"
                    f"{0 if self._voice_commands_enabled else 1}"
                ),
                checked=lambda item: self._voice_commands_enabled,
            ),
            pystray.MenuItem(
                "Записывать распознанный текст в лог",
                lambda icon, item: self._emit(
                    f"setting:log_text:{0 if self._log_text else 1}"
                ),
                checked=lambda item: self._log_text,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Открыть config.json",
                event_action("open_config"),
            ),
            pystray.MenuItem(
                "Открыть лог",
                event_action("open_log"),
            ),
            pystray.MenuItem(
                "Открыть папку проекта",
                event_action("open_folder"),
            ),
            pystray.MenuItem(
                "Перечитать config.json",
                event_action("reload_config"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "После перезапуска (только просмотр)",
                restart_menu,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Выход",
                lambda icon, item: self._emit("quit"),
            ),
        )

    def start(self) -> bool:
        if not self.enabled:
            return False
        try:
            import pystray
        except Exception as exc:  # noqa: BLE001
            log.warning("pystray недоступен, работаю без иконки в трее: %s", exc)
            self.enabled = False
            return False

        try:
            menu = self._build_menu(pystray)
            self._icon = pystray.Icon(
                "voice_input",
                make_icon_image("idle"),
                self._tooltip(),
                menu,
            )
            self._thread = threading.Thread(
                target=self._run, name="tray-icon", daemon=True
            )
            self._thread.start()
            if not self._ready.wait(timeout=6.0):
                log.warning("Иконка в трее не запустилась за 6 секунд — работаю без неё")
                self.enabled = False
                return False
            if self._start_error is not None:
                log.warning("Иконка в трее не запустилась: %s", self._start_error)
                self.enabled = False
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось создать иконку в трее: %s", exc)
            self.enabled = False
            return False

    def _run(self) -> None:
        try:
            assert self._icon is not None
            # pystray на Windows сам вызывает setup после готовности цикла.
            self._icon.run(setup=self._setup)
        except BaseException as exc:  # noqa: BLE001
            self._start_error = exc
            self._ready.set()

    def _setup(self, icon) -> None:
        try:
            icon.visible = True
            self._ready.set()
        except BaseException as exc:  # noqa: BLE001
            self._start_error = exc
            self._ready.set()

    def _emit(self, event: str) -> None:
        try:
            self._on_event(event)
        except Exception:  # noqa: BLE001
            log.exception("Ошибка обработки события трея %s", event)

    def _toggle_label(self, item) -> str:
        if self._state == "recording":
            return "Остановить ввод и вставить"
        if self._state == "finishing":
            return "Идёт обработка…"
        return "Начать голосовой ввод"

    def _tooltip(self) -> str:
        base = STATE_TITLES.get(self._state, STATE_TITLES["idle"])
        if self._status:
            return f"{base} — {self._status}"
        return base

    def set_state(self, state: str, status: str = "") -> None:
        self._state = state
        self._status = status
        self._cancel_flash_timer()
        if self._icon is None:
            return
        try:
            self._icon.icon = make_icon_image(state)
            self._icon.title = self._tooltip()
            self._icon.update_menu()
        except Exception:  # noqa: BLE001
            log.debug("Не удалось обновить иконку трея", exc_info=True)

    def set_input_gain(self, gain: float) -> None:
        """Обновляет текущую чувствительность для галочки в меню трея."""
        self.set_settings({"input_gain": gain})

    def flash(self, duration: float = FLASH_DURATION_SEC) -> None:
        """Жёлтая вспышка иконки на ``duration`` секунд — отклик на нажатие
        кнопки ввода. По истечении времени отправляет событие 'flash_done';
        иконка возвращается в основном потоке через :meth:`restore_icon`.

        Состояние трея при этом не меняется: меню и подсказка остаются
        от состояния записи.
        """
        if self._icon is None:
            return
        self._cancel_flash_timer()
        try:
            self._icon.icon = make_icon_image("flash")
        except Exception:  # noqa: BLE001
            log.debug("Не удалось показать жёлтую иконку трея", exc_info=True)
            return
        timer = threading.Timer(duration, self._emit, ("flash_done",))
        timer.daemon = True
        self._flash_timer = timer
        timer.start()

    def restore_icon(self) -> None:
        """Возвращает иконку цвета текущего состояния после жёлтой вспышки."""
        if self._icon is None:
            return
        try:
            self._icon.icon = make_icon_image(self._state)
        except Exception:  # noqa: BLE001
            log.debug("Не удалось вернуть иконку трея", exc_info=True)

    def _cancel_flash_timer(self) -> None:
        timer = self._flash_timer
        self._flash_timer = None
        if timer is not None:
            timer.cancel()

    def notify(self, message: str, title: str = "Голосовой ввод") -> None:
        icon = self._icon
        if icon is None:
            return
        try:
            icon.notify(message, title)
        except Exception:  # noqa: BLE001
            log.debug("Уведомление трея не показано", exc_info=True)

    def stop(self) -> None:
        self._cancel_flash_timer()
        icon, thread = self._icon, self._thread
        self._icon = None
        self._thread = None
        if icon is not None:
            try:
                icon.visible = False
            except Exception:  # noqa: BLE001
                pass
            try:
                icon.stop()
            except Exception:  # noqa: BLE001
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
