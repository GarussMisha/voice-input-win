"""Тесты загрузки и сохранения конфигурации."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_input.config import (
    DEFAULTS,
    load_config,
    load_config_or_reset,
    save_input_device,
)
from voice_input.hotkeys import MOD_ALT, parse_hotkey


class ConfigTests(unittest.TestCase):
    def _write(self, directory: Path, payload: object) -> Path:
        path = directory / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_defaults_when_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(Path(tmp) / "nope.json")
        self.assertEqual(cfg.hotkey, "ctrl+alt+space")
        self.assertEqual(cfg.language, "ru")
        self.assertEqual(cfg.insert_mode, "live")
        self.assertEqual(cfg.input_gain, 1.0)
        self.assertEqual(cfg.num_threads, 2)
        self.assertTrue(cfg.tray)
        self.assertFalse(cfg.input_device_configured)
        self.assertTrue(cfg.refiner_enabled)
        self.assertTrue(cfg.voice_commands_enabled)
        self.assertEqual(cfg.newline_mode, "enter")
        self.assertFalse(cfg.log_text)
        self.assertEqual(
            cfg.model_dir,
            (Path(tmp) / "models" / "sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16").resolve(),
        )
        self.assertEqual(
            cfg.refiner_model_dir,
            (Path(tmp) / "models" / "gigaam-v4-e2e-rnnt-int8").resolve(),
        )

    def test_overrides_and_relative_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                Path(tmp),
                {
                    "model_dir": "mymodel",
                    "hotkey": " alt + f9 ",
                    "language": "",
                    "insert_mode": "ON_STOP",
                    "num_threads": "4",
                    "input_gain": "2.5",
                    "input_device": " 12 ",
                    "show_partials": False,
                    "refiner_enabled": False,
                    "refiner_model_dir": "gigaam",
                    "voice_commands_enabled": False,
                    "newline_mode": "SHIFT_ENTER",
                },
            )
            cfg = load_config(path)
            self.assertEqual(cfg.model_dir, (Path(tmp) / "mymodel").resolve())
            self.assertEqual(cfg.refiner_model_dir, (Path(tmp) / "gigaam").resolve())
        self.assertEqual(cfg.hotkey, "alt + f9")
        parsed = parse_hotkey(cfg.hotkey)
        self.assertEqual(parsed.kind, "keyboard")
        self.assertEqual(parsed.modifiers, MOD_ALT)
        self.assertEqual(parsed.vk, 0x78)
        self.assertEqual(cfg.language, "auto")
        self.assertEqual(cfg.insert_mode, "on_stop")
        self.assertEqual(cfg.num_threads, 4)
        self.assertEqual(cfg.input_gain, 2.5)
        self.assertEqual(cfg.input_device, 12)
        self.assertTrue(cfg.input_device_configured)
        self.assertFalse(cfg.show_partials)
        self.assertFalse(cfg.refiner_enabled)
        self.assertFalse(cfg.voice_commands_enabled)
        self.assertEqual(cfg.newline_mode, "shift_enter")

    def test_device_name_and_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), {"input_device": " Microphone Array "})
            cfg = load_config(path)
            self.assertEqual(cfg.input_device, "Microphone Array")
            self.assertTrue(cfg.input_device_configured)
            path = self._write(Path(tmp), {"input_device": None})
            cfg = load_config(path)
            self.assertIsNone(cfg.input_device)
            self.assertFalse(cfg.input_device_configured)
            path = self._write(Path(tmp), {"hotkey": "f9"})
            cfg = load_config(path)
            self.assertIsNone(cfg.input_device)
            self.assertFalse(cfg.input_device_configured)

    def test_save_input_device_preserves_other_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), {"hotkey": "f9", "input_device": None})
            saved = save_input_device(path, 18)
            self.assertEqual(saved, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["input_device"], 18)
            self.assertEqual(raw["hotkey"], "f9")
            cfg = load_config(path)
            self.assertEqual(cfg.input_device, 18)
            self.assertTrue(cfg.input_device_configured)

    def test_save_input_device_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            save_input_device(path, 3)
            self.assertEqual(load_config(path).input_device, 3)

    def test_save_input_device_default_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), {"hotkey": "f9", "input_device": None})
            saved = save_input_device(path, "default")
            self.assertEqual(saved, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["input_device"], "default")
            self.assertEqual(raw["hotkey"], "f9")
            cfg = load_config(path)
            self.assertEqual(cfg.input_device, "default")
            self.assertTrue(cfg.input_device_configured)

    def test_input_device_auto_markers_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for raw_value in ("default", "Default", "AUTO", " auto "):
                path = self._write(Path(tmp), {"input_device": raw_value})
                cfg = load_config(path)
                with self.subTest(raw_value=raw_value):
                    self.assertEqual(cfg.input_device, "default")
                    self.assertTrue(cfg.input_device_configured)

    def test_legacy_capture_samplerate_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), {"capture_samplerate": 48000})
            cfg = load_config(path)
            self.assertFalse(hasattr(cfg, "capture_samplerate"))

    def test_invalid_config_is_moved_aside_and_default_created(self) -> None:
        cases = [
            ("broken.json", "{не json"),
            ("bad_value.json", json.dumps({"insert_mode": "telepathy"})),
            ("not_object.json", "[]"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in cases:
                with self.subTest(name=name):
                    directory = Path(tmp) / name
                    directory.mkdir()
                    path = directory / "config.json"
                    path.write_text(content, encoding="utf-8")
                    with self.assertLogs("voice_input", level="WARNING") as captured:
                        result = load_config_or_reset(path)
                    self.assertTrue(result.recovered)
                    self.assertEqual(result.error is not None, True)
                    self.assertIsNotNone(result.backup_path)
                    assert result.backup_path is not None
                    self.assertTrue(result.backup_path.exists())
                    self.assertEqual(
                        result.backup_path.read_text(encoding="utf-8"), content
                    )
                    self.assertEqual(
                        result.backup_path.name.startswith("config.invalid-"), True
                    )
                    self.assertTrue(path.exists())
                    self.assertEqual(
                        json.loads(path.read_text(encoding="utf-8")), DEFAULTS
                    )
                    self.assertEqual(result.config.insert_mode, "live")
                    self.assertEqual(result.config.input_gain, 1.0)
                    self.assertIn("перенесён", "\n".join(captured.output))

    def test_invalid_config_backups_do_not_overwrite_each_other(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for index in range(2):
                path.write_text(f"{{broken {index}", encoding="utf-8")
                with self.assertLogs("voice_input", level="WARNING"):
                    result = load_config_or_reset(path)
                self.assertTrue(result.recovered)
            backups = sorted(Path(tmp).glob("config.invalid-*.json"))
            self.assertEqual(len(backups), 2)
            self.assertEqual(
                sorted(p.read_text(encoding="utf-8") for p in backups),
                ["{broken 0", "{broken 1"],
            )

    def test_load_config_or_reset_keeps_valid_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), {"input_gain": 2.5, "hotkey": "f9"})
            original = path.read_text(encoding="utf-8")
            result = load_config_or_reset(path)
            self.assertFalse(result.recovered)
            self.assertIsNone(result.backup_path)
            self.assertIsNone(result.error)
            self.assertEqual(result.config.input_gain, 2.5)
            self.assertEqual(result.config.hotkey, "f9")
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob("config.invalid-*")), [])

    def test_load_config_or_reset_missing_file_returns_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            result = load_config_or_reset(path)
            self.assertFalse(result.recovered)
            self.assertFalse(path.exists())
            self.assertEqual(result.config.insert_mode, "live")

    def test_invalid_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for payload in (
                {"insert_mode": "telepathy"},
                {"num_threads": 0},
                {"input_gain": -0.1},
                {"input_gain": 10.5},
                {"tail_padding_sec": 5},
                {"max_duration_sec": 1},
                {"newline_mode": "tab"},
                {"model_dir": "m"},
            ):
                if payload == {"model_dir": "m"}:
                    path = Path(tmp) / "broken.json"
                    path.write_text("{не json", encoding="utf-8")
                else:
                    path = self._write(Path(tmp), payload)
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_strict_types_accept_supported_forms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                Path(tmp),
                {
                    "model_dir": "zip-model",
                    "tray": "false",
                    "show_partials": " YES ",
                    "refiner_enabled": "off",
                    "voice_commands_enabled": 0,
                    "log_text": "true",
                    "num_threads": " 3 ",
                    "tail_padding_sec": "0.5",
                    "max_duration_sec": " 45 ",
                    "input_device": " 7 ",
                },
            )
            cfg = load_config(path)
        self.assertFalse(cfg.tray)
        self.assertTrue(cfg.show_partials)
        self.assertFalse(cfg.refiner_enabled)
        self.assertFalse(cfg.voice_commands_enabled)
        self.assertTrue(cfg.log_text)
        self.assertEqual(cfg.num_threads, 3)
        self.assertEqual(cfg.tail_padding_sec, 0.5)
        self.assertEqual(cfg.max_duration_sec, 45.0)
        self.assertEqual(cfg.input_device, 7)
        self.assertTrue(cfg.input_device_configured)

    def test_strict_types_reject_bad_values(self) -> None:
        invalid: list[dict[str, object]] = [
            {"tray": 2},
            {"tray": "maybe"},
            {"tray": []},
            {"tray": None},
            {"show_partials": 2},
            {"show_partials": "on-ish"},
            {"refiner_enabled": 1.0},
            {"voice_commands_enabled": "on-ish"},
            {"log_text": 2},
            {"num_threads": True},
            {"num_threads": 1.5},
            {"num_threads": "2.5"},
            {"num_threads": "abc"},
            {"num_threads": ""},
            {"num_threads": float("nan")},
            {"input_gain": True},
            {"input_gain": "nan"},
            {"input_gain": "inf"},
            {"input_gain": "громко"},
            {"input_gain": []},
            {"input_gain": None},
            {"tail_padding_sec": True},
            {"tail_padding_sec": "nan"},
            {"tail_padding_sec": "inf"},
            {"tail_padding_sec": "abc"},
            {"max_duration_sec": "Infinity"},
            {"max_duration_sec": []},
            {"model_dir": ""},
            {"model_dir": "   "},
            {"model_dir": 123},
            {"model_dir": None},
            {"refiner_model_dir": ""},
            {"refiner_model_dir": True},
            {"refiner_model_dir": []},
            {"input_device": True},
            {"input_device": -1},
            {"input_device": 1.5},
            {"input_device": []},
            {"input_device": {}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for payload in invalid:
                # Ключ может отсутствовать в DEFAULTS, но все перечисленные есть.
                path = self._write(Path(tmp), payload)
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_non_object_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
