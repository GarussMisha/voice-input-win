"""Тесты приложения: вставка текста, перезагрузка конфига, события трея."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import FakeBackend
from voice_input.audio import is_auto_device
from voice_input.config import load_config
from voice_input.text_ops import TextInjector


class AppTests(unittest.TestCase):
    def test_log_text_hides_text_by_default(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        app = VoiceInputApp(Config(model_dir=Path("."), log_text=False))
        with self.assertLogs("voice_input", level="INFO") as captured:
            app._log_text_result("Текст вставлен", "привет")
        output = "\n".join(captured.output)
        self.assertIn("Текст вставлен (6 симв.)", output)
        self.assertNotIn("привет", output)

    def test_log_text_can_print_text(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        app = VoiceInputApp(Config(model_dir=Path("."), log_text=True))
        with self.assertLogs("voice_input", level="INFO") as captured:
            app._log_text_result("Текст вставлен", "привет")
        output = "\n".join(captured.output)
        self.assertIn("Текст вставлен (6 симв.): привет", output)

    def test_final_failure_undoes_partial_and_resets(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        class PartialFailBackend(FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.fail_after: int | None = None

            def type_text(self, text: str) -> None:
                if self.fail_after is not None:
                    partial = text[: self.fail_after]
                    self.fail_after = None
                    super().type_text(partial)
                    exc = OSError("blocked")
                    exc.typed_chars = len(partial)  # type: ignore[attr-defined]
                    raise exc
                super().type_text(text)

        class DummySession:
            id = 77

        backend = PartialFailBackend()
        app = VoiceInputApp(Config(model_dir=Path("."), insert_mode="live"))
        app._injector = TextInjector("live", backend=backend)
        app._notify = mock.Mock()  # type: ignore[method-assign]
        app._session = DummySession()  # type: ignore[assignment]
        assert app._injector is not None
        app._injector.update("черновик", final=False)
        backend.fail_after = 2
        app._handle_final(77, "итог")
        self.assertEqual(backend.text, "")
        self.assertEqual(app._injector.inserted, "")
        self.assertEqual(app._state, "idle")
        self.assertIsNone(app._session)
        app._notify.assert_called_once()
        self.assertEqual(app._notify.call_args.args[1], "Ошибка вставки")

    def test_final_insert_adds_trailing_space(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        class DummySession:
            id = 78

        backend = FakeBackend()
        app = VoiceInputApp(Config(model_dir=Path("."), insert_mode="live"))
        app._injector = TextInjector("live", backend=backend)
        app._session = DummySession()  # type: ignore[assignment]
        app._handle_final(78, "привет мир")
        self.assertEqual(backend.text, "привет мир ")

        backend2 = FakeBackend()
        app._injector = TextInjector("on_stop", backend=backend2)
        app._session = DummySession()  # type: ignore[assignment]
        app._handle_final(78, "перенос строки\n")
        self.assertEqual(backend2.text, "перенос строки\n")
        app._session = DummySession()  # type: ignore[assignment]
        app._handle_final(78, "")
        self.assertEqual(backend2.text, "перенос строки\n")

    def test_clipboard_final_has_no_extra_space(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        class DummySession:
            id = 79

        app = VoiceInputApp(Config(model_dir=Path("."), insert_mode="clipboard"))
        app._injector = TextInjector("clipboard", backend=FakeBackend())
        app._session = DummySession()  # type: ignore[assignment]
        with mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip:
            app._handle_final(79, "привет")
        set_clip.assert_called_once_with("привет")

    def test_start_recording_flashes_tray(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        app = VoiceInputApp(Config(model_dir=Path(".")))
        app._recognizer = mock.Mock()
        app._injector = mock.Mock()
        app._tray = mock.Mock()
        with mock.patch("voice_input.app.DecodeSession") as session_cls:
            session_cls.return_value.id = 1
            app._start_recording()
        app._tray.flash.assert_called_once()

    def test_config_hot_reload_applies_microphone_gain_and_keeps_restart_fields(self) -> None:
        from voice_input.app import VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps({"hotkey": "f9", "language": "ru", "input_gain": 1.0}),
                encoding="utf-8",
            )
            app = VoiceInputApp(load_config(path), config_path=path)
            path.write_text(
                json.dumps(
                    {
                        "hotkey": "f10",
                        "language": "en",
                        "input_gain": 2.0,
                        "insert_mode": "on_stop",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertLogs("voice_input", level="INFO") as captured:
                app._maybe_reload_config(force=True)
            self.assertEqual(app.config.input_gain, 2.0)
            self.assertEqual(app.config.insert_mode, "on_stop")
            # Настройки, требующие перезапуска, остаются прежними до рестарта.
            self.assertEqual(app.config.hotkey, "f9")
            self.assertEqual(app.config.language, "ru")
            output = "\n".join(captured.output)
            self.assertIn("input_gain", output)
            self.assertIn("перезапуска", output)

    def test_config_hot_reload_keeps_old_config_on_invalid_json(self) -> None:
        from voice_input.app import VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"input_gain": 1.5}), encoding="utf-8")
            app = VoiceInputApp(load_config(path), config_path=path)
            path.write_text("{сломано", encoding="utf-8")
            with self.assertLogs("voice_input", level="WARNING") as captured:
                app._maybe_reload_config(force=True)
            self.assertEqual(app.config.input_gain, 1.5)
            self.assertIn("Не удалось перечитать", "\n".join(captured.output))

    def test_tray_gain_event_updates_config_and_saves_to_file(self) -> None:
        from voice_input.app import VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps({"hotkey": "f9", "input_gain": 1.0}), encoding="utf-8"
            )
            app = VoiceInputApp(load_config(path), config_path=path)
            app._dispatch("gain:1.5", None, "")
            self.assertEqual(app.config.input_gain, 1.5)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["input_gain"], 1.5)
            self.assertEqual(raw["hotkey"], "f9")
            # Недопустимое значение игнорируется.
            app._dispatch("gain:20", None, "")
            self.assertEqual(app.config.input_gain, 1.5)

    def test_flash_done_event_restores_tray_icon(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        app = VoiceInputApp(Config(model_dir=Path(".")))
        app._tray = mock.Mock()
        app._dispatch("flash_done", None, "")
        app._tray.restore_icon.assert_called_once()

    def test_tray_setting_events_update_config_and_save(self) -> None:
        from voice_input.app import VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps({"hotkey": "f9", "input_gain": 1.0}), encoding="utf-8"
            )
            app = VoiceInputApp(load_config(path), config_path=path)
            app._injector = TextInjector("live", backend=FakeBackend())
            app._tray = mock.Mock()

            app._dispatch("setting:insert_mode:clipboard", None, "")
            self.assertEqual(app.config.insert_mode, "clipboard")
            self.assertEqual(app._injector.mode, "clipboard")
            app._dispatch("setting:newline_mode:shift_enter", None, "")
            self.assertEqual(app.config.newline_mode, "shift_enter")
            self.assertEqual(app._injector.newline_mode, "shift_enter")
            app._dispatch("setting:replace_method:clipboard", None, "")
            self.assertEqual(app.config.replace_method, "clipboard")
            self.assertEqual(app._injector.replace_method, "clipboard")

            app._dispatch("setting:show_partials:0", None, "")
            self.assertFalse(app.config.show_partials)
            app._dispatch("setting:voice_commands_enabled:0", None, "")
            self.assertFalse(app.config.voice_commands_enabled)
            app._dispatch("setting:log_text:1", None, "")
            self.assertTrue(app.config.log_text)
            app._dispatch("setting:max_duration_sec:60", None, "")
            self.assertEqual(app.config.max_duration_sec, 60.0)
            app._dispatch("setting:tail_padding_sec:1.2", None, "")
            self.assertAlmostEqual(app.config.tail_padding_sec, 1.2)
            app._dispatch("setting:input_device:2", None, "")
            self.assertEqual(app.config.input_device, 2)
            self.assertTrue(app.config.input_device_configured)

            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["insert_mode"], "clipboard")
            self.assertEqual(raw["newline_mode"], "shift_enter")
            self.assertEqual(raw["replace_method"], "clipboard")
            self.assertFalse(raw["show_partials"])
            self.assertFalse(raw["voice_commands_enabled"])
            self.assertTrue(raw["log_text"])
            self.assertEqual(raw["max_duration_sec"], 60)
            self.assertAlmostEqual(raw["tail_padding_sec"], 1.2)
            self.assertEqual(raw["input_device"], 2)
            self.assertEqual(raw["hotkey"], "f9")
            self.assertTrue(app._tray.set_settings.called)

            app._dispatch("setting:input_device:auto", None, "")
            self.assertEqual(app.config.input_device, "default")
            self.assertTrue(is_auto_device(app.config.input_device))
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["input_device"], "default")

            # Некорректные значения игнорируются и не меняют настройки.
            with self.assertLogs("voice_input", level="WARNING"):
                app._dispatch("setting:insert_mode:bogus", None, "")
                app._dispatch("setting:newline_mode:bogus", None, "")
                app._dispatch("setting:replace_method:bogus", None, "")
                app._dispatch("setting:show_partials:maybe", None, "")
                app._dispatch("setting:max_duration_sec:1", None, "")
                app._dispatch("setting:tail_padding_sec:9", None, "")
                app._dispatch("setting:capture_samplerate:48000", None, "")
                app._dispatch("setting:input_device:-1", None, "")
            self.assertEqual(app.config.insert_mode, "clipboard")
            self.assertEqual(app.config.newline_mode, "shift_enter")
            self.assertEqual(app.config.replace_method, "clipboard")
            self.assertFalse(app.config.show_partials)
            self.assertEqual(app.config.max_duration_sec, 60.0)
            self.assertAlmostEqual(app.config.tail_padding_sec, 1.2)
            self.assertEqual(app.config.input_device, "default")
            self.assertNotIn(
                "capture_samplerate", json.loads(path.read_text(encoding="utf-8"))
            )

    def test_hot_reload_syncs_all_tray_settings(self) -> None:
        from voice_input.app import VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"input_gain": 1.0}), encoding="utf-8")
            app = VoiceInputApp(load_config(path), config_path=path)
            app._tray = mock.Mock()
            app._injector = TextInjector("live", backend=FakeBackend())
            path.write_text(
                json.dumps(
                    {
                        "input_gain": 1.0,
                        "insert_mode": "clipboard",
                        "replace_method": "clipboard",
                        "show_partials": False,
                        "voice_commands_enabled": False,
                        "log_text": True,
                        "max_duration_sec": 30,
                        "tail_padding_sec": 0.3,
                        "input_device": 3,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertLogs("voice_input", level="INFO"):
                status = app._maybe_reload_config(force=True)
            self.assertEqual(status, "applied")
            self.assertEqual(app.config.insert_mode, "clipboard")
            self.assertEqual(app.config.replace_method, "clipboard")
            self.assertEqual(app._injector.replace_method, "clipboard")
            self.assertFalse(app.config.show_partials)
            self.assertFalse(app.config.voice_commands_enabled)
            self.assertTrue(app.config.log_text)
            self.assertEqual(app.config.max_duration_sec, 30.0)
            self.assertAlmostEqual(app.config.tail_padding_sec, 0.3)
            self.assertEqual(app.config.input_device, 3)
            app._tray.set_settings.assert_called()
            synced = app._tray.set_settings.call_args.args[0]
            self.assertEqual(synced["insert_mode"], "clipboard")
            self.assertEqual(synced["replace_method"], "clipboard")
            self.assertFalse(synced["show_partials"])
            self.assertTrue(synced["log_text"])
            self.assertEqual(synced["max_duration_sec"], 30.0)
            self.assertEqual(synced["input_device"], 3)
            self.assertNotIn("capture_samplerate", synced)

    def test_tray_utility_actions_open_paths_and_reload(self) -> None:
        from voice_input.app import BASE_DIR, LOG_PATH, VoiceInputApp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"input_gain": 1.0}), encoding="utf-8")
            app = VoiceInputApp(load_config(path), config_path=path)
            app._tray = mock.Mock()
            with mock.patch.object(app, "_open_path") as open_path:
                app._dispatch("open_config", None, "")
                open_path.assert_called_with(path, "config.json")
                app._dispatch("open_log", None, "")
                open_path.assert_called_with(LOG_PATH, "лог")
                app._dispatch("open_folder", None, "")
                open_path.assert_called_with(BASE_DIR, "папку проекта")

            path.write_text(json.dumps({"input_gain": 2.0}), encoding="utf-8")
            app._dispatch("reload_config", None, "")
            self.assertEqual(app.config.input_gain, 2.0)
            self.assertIn("перечитаны", app._tray.notify.call_args.args[0])

            app._dispatch("reload_config", None, "")
            self.assertIn("нет изменений", app._tray.notify.call_args.args[0])

    def test_open_path_launches_existing_file_or_notifies_missing(self) -> None:
        from voice_input.app import VoiceInputApp
        from voice_input.config import Config

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "config.json"
            target.write_text("{}", encoding="utf-8")
            app = VoiceInputApp(Config(model_dir=Path(".")))
            app._tray = mock.Mock()
            with mock.patch("voice_input.app.os.startfile", create=True) as startfile:
                app._open_path(target, "config.json")
            startfile.assert_called_once_with(str(target))

            missing = Path(tmp) / "nope.log"
            app._open_path(missing, "лог")
            self.assertIn("Не найдено", app._tray.notify.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
