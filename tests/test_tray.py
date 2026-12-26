"""Тесты иконки и меню системного трея."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_input.tray import make_icon_image


class TrayIconTests(unittest.TestCase):
    def test_icon_images(self) -> None:
        for state in ("idle", "recording", "finishing", "error", "flash", "unknown"):
            img = make_icon_image(state, 64)
            self.assertEqual(img.size, (64, 64))
            self.assertEqual(img.mode, "RGBA")
        idle_pixel = make_icon_image("idle", 64).getpixel((3, 32))
        rec_pixel = make_icon_image("recording", 64).getpixel((3, 32))
        self.assertNotEqual(idle_pixel, rec_pixel)



class TrayMenuTests(unittest.TestCase):
    def test_menu_builds_with_gain_submenu_and_actions(self) -> None:
        import pystray

        from voice_input.tray import GAIN_OPTIONS, Tray, format_gain_percent

        events: list[str] = []
        tray = Tray(on_event=events.append, enabled=False, input_gain=1.5)
        menu = tray._build_menu(pystray)
        items = list(menu)

        toggle = next(item for item in items if item.default)
        self.assertEqual(toggle.text, "Начать голосовой ввод")
        toggle(object())
        self.assertEqual(events, ["toggle"])

        gain_item = next(item for item in items if item.submenu is not None)
        self.assertEqual(gain_item.text, "Чувствительность микрофона: 150%")
        subitems = list(gain_item.submenu)
        self.assertEqual(
            [item.text for item in subitems],
            [format_gain_percent(gain) for gain in GAIN_OPTIONS],
        )
        checked = [item.text for item in subitems if item.checked]
        self.assertEqual(checked, ["150%"])

        next(item for item in subitems if item.text == "200%")(object())
        self.assertEqual(events[-1], "gain:2")

        tray.set_input_gain(2.0)
        self.assertEqual(gain_item.text, "Чувствительность микрофона: 200%")
        checked = [item.text for item in subitems if item.checked]
        self.assertEqual(checked, ["200%"])

    def test_menu_exposes_all_settings_utilities_and_restart_info(self) -> None:
        import pystray

        from voice_input.tray import Tray

        events: list[str] = []
        devices = [(1, "Микрофон A", 48000), (2, "USB Mic", 44100)]
        tray = Tray(
            on_event=events.append,
            enabled=False,
            input_gain=1.25,
            settings={
                "input_device": 2,
                "insert_mode": "on_stop",
                "newline_mode": "enter",
                "replace_method": "backspace",
                "show_partials": False,
                "voice_commands_enabled": True,
                "log_text": False,
                "max_duration_sec": 60,
                "tail_padding_sec": 0.5,
                "hotkey": "ctrl+alt+space",
                "language": "ru",
                "num_threads": 2,
                "refiner_enabled": True,
                "model_dir": "/tmp/models/zipformer",
                "refiner_model_dir": "/tmp/models/gigaam",
            },
            input_devices=devices,
        )
        menu = tray._build_menu(pystray)
        items = list(menu)

        def by_prefix(prefix: str):
            return next(
                item for item in items if str(item.text).startswith(prefix)
            )

        insert = by_prefix("Режим вставки")
        self.assertEqual(insert.text, "Режим вставки: После остановки")
        insert_items = list(insert.submenu)
        self.assertEqual(
            [item.text for item in insert_items if item.checked],
            ["После остановки (on_stop)"],
        )
        next(
            item for item in insert_items if item.text.startswith("По мере речи")
        )(object())
        self.assertEqual(events[-1], "setting:insert_mode:live")

        newline = by_prefix("Перенос строки")
        self.assertEqual(newline.text, "Перенос строки: Enter")
        newline_items = list(newline.submenu)
        self.assertEqual([item.text for item in newline_items], ["Enter", "Shift+Enter"])
        self.assertEqual(
            [item.text for item in newline_items if item.checked], ["Enter"]
        )
        next(item for item in newline_items if item.text == "Shift+Enter")(object())
        self.assertEqual(events[-1], "setting:newline_mode:shift_enter")

        replace = by_prefix("Замена черновика")
        self.assertEqual(replace.text, "Замена черновика: Backspace")
        replace_items = list(replace.submenu)
        self.assertEqual(
            [item.text for item in replace_items], ["Backspace", "Через буфер обмена"]
        )
        self.assertEqual(
            [item.text for item in replace_items if item.checked], ["Backspace"]
        )
        next(item for item in replace_items if item.text == "Через буфер обмена")(object())
        self.assertEqual(events[-1], "setting:replace_method:clipboard")

        mic = by_prefix("Микрофон")
        self.assertEqual(mic.text, "Микрофон: USB Mic")
        mic_items = list(mic.submenu)
        self.assertEqual(
            [item.text for item in mic_items if item.checked], ["2: USB Mic"]
        )
        next(item for item in mic_items if item.text == "1: Микрофон A")(object())
        self.assertEqual(events[-1], "setting:input_device:1")
        next(
            item
            for item in mic_items
            if item.text == "Авто (системное устройство)"
        )(object())
        self.assertEqual(events[-1], "setting:input_device:auto")

        duration = by_prefix("Максимальная длительность")
        self.assertEqual(duration.text, "Максимальная длительность: 1 мин")
        duration_items = list(duration.submenu)
        self.assertEqual(
            [item.text for item in duration_items],
            ["30 с", "1 мин", "2 мин", "5 мин", "10 мин"],
        )
        self.assertEqual(
            [item.text for item in duration_items if item.checked], ["1 мин"]
        )
        next(item for item in duration_items if item.text == "2 мин")(object())
        self.assertEqual(events[-1], "setting:max_duration_sec:120")

        tail = by_prefix("Хвост после остановки")
        self.assertEqual(tail.text, "Хвост после остановки: 0.5 с")
        tail_items = list(tail.submenu)
        self.assertEqual(
            [item.text for item in tail_items if item.checked], ["0.5 с"]
        )
        next(item for item in tail_items if item.text == "1.2 с")(object())
        self.assertEqual(events[-1], "setting:tail_padding_sec:1.2")

        self.assertFalse(
            any(str(item.text).startswith("Частота захвата") for item in items)
        )

        show = next(
            item
            for item in items
            if item.text == "Показывать черновик по мере речи"
        )
        self.assertFalse(show.checked)
        show(object())
        self.assertEqual(events[-1], "setting:show_partials:1")

        voice = next(item for item in items if item.text == "Голосовые команды")
        self.assertTrue(voice.checked)
        voice(object())
        self.assertEqual(events[-1], "setting:voice_commands_enabled:0")

        log_text = next(
            item
            for item in items
            if item.text == "Записывать распознанный текст в лог"
        )
        self.assertFalse(log_text.checked)
        log_text(object())
        self.assertEqual(events[-1], "setting:log_text:1")

        for label, event in (
            ("Открыть config.json", "open_config"),
            ("Открыть лог", "open_log"),
            ("Открыть папку проекта", "open_folder"),
            ("Перечитать config.json", "reload_config"),
        ):
            next(item for item in items if item.text == label)(object())
            self.assertEqual(events[-1], event)

        restart = by_prefix("После перезапуска")
        restart_items = list(restart.submenu)
        self.assertTrue(all(not item.enabled for item in restart_items))
        restart_texts = [item.text for item in restart_items]
        self.assertIn("Горячая клавиша: ctrl+alt+space", restart_texts)
        self.assertIn("Язык: ru", restart_texts)
        self.assertIn("Потоки: 2", restart_texts)
        self.assertIn("Рефайнер GigaAM: вкл", restart_texts)
        self.assertIn("Модель: zipformer", restart_texts)
        self.assertIn("Модель рефайнера: gigaam", restart_texts)

        tray.set_settings(
            {
                "input_device": None,
                "insert_mode": "clipboard",
                "newline_mode": "shift_enter",
                "replace_method": "clipboard",
                "show_partials": True,
                "voice_commands_enabled": False,
                "log_text": True,
                "max_duration_sec": 300,
                "tail_padding_sec": 1.2,
            }
        )
        self.assertEqual(insert.text, "Режим вставки: В буфер обмена")
        self.assertEqual(newline.text, "Перенос строки: Shift+Enter")
        self.assertEqual(
            [item.text for item in newline_items if item.checked], ["Shift+Enter"]
        )
        self.assertEqual(replace.text, "Замена черновика: Через буфер обмена")
        self.assertEqual(
            [item.text for item in replace_items if item.checked],
            ["Через буфер обмена"],
        )
        self.assertEqual(
            mic.text, "Микрофон: Авто (системное устройство)"
        )
        self.assertTrue(
            next(
                item
                for item in mic_items
                if item.text == "Авто (системное устройство)"
            ).checked
        )
        self.assertEqual(
            [item.text for item in insert_items if item.checked],
            ["В буфер обмена (clipboard)"],
        )
        self.assertEqual(duration.text, "Максимальная длительность: 5 мин")
        self.assertTrue(show.checked)
        self.assertTrue(log_text.checked)
        self.assertFalse(voice.checked)



class TrayFlashTests(unittest.TestCase):
    class _FakeIcon:
        def __init__(self) -> None:
            self.icon = None
            self.title = ""

        def update_menu(self) -> None:
            pass

    def test_flash_icon_is_yellow(self) -> None:
        pixel = make_icon_image("flash", 64).getpixel((3, 32))
        self.assertEqual(pixel, (250, 204, 21, 255))

    def test_flash_shows_yellow_then_emits_flash_done(self) -> None:
        from voice_input.tray import Tray

        events: list[str] = []
        tray = Tray(on_event=events.append, enabled=False)
        icon = self._FakeIcon()
        tray._icon = icon
        tray.set_state("recording")
        self.assertEqual(icon.icon.tobytes(), make_icon_image("recording").tobytes())

        tray.flash(0.05)
        self.assertEqual(icon.icon.tobytes(), make_icon_image("flash").tobytes())
        self.assertEqual(events, [])

        time.sleep(0.25)
        self.assertEqual(events, ["flash_done"])

        tray.restore_icon()
        self.assertEqual(icon.icon.tobytes(), make_icon_image("recording").tobytes())

    def test_set_state_cancels_pending_flash(self) -> None:
        from voice_input.tray import Tray

        events: list[str] = []
        tray = Tray(on_event=events.append, enabled=False)
        icon = self._FakeIcon()
        tray._icon = icon
        tray.set_state("recording")
        tray.flash(0.05)
        tray.set_state("finishing")
        time.sleep(0.15)
        self.assertEqual(events, [])
        self.assertEqual(icon.icon.tobytes(), make_icon_image("finishing").tobytes())

    def test_flash_without_icon_is_noop(self) -> None:
        from voice_input.tray import Tray

        events: list[str] = []
        tray = Tray(on_event=events.append, enabled=False)
        tray.flash(0.01)
        tray.restore_icon()
        time.sleep(0.05)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
