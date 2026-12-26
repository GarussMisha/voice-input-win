"""Тесты разбора горячих клавиш."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_input.hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    parse_hotkey,
)


class HotkeyParseTests(unittest.TestCase):
    def test_keyboard_combinations(self) -> None:
        spec = parse_hotkey("ctrl+alt+space")
        self.assertEqual(spec.kind, "keyboard")
        self.assertEqual(spec.modifiers, MOD_CONTROL | MOD_ALT)
        self.assertEqual(spec.vk, 0x20)

        spec = parse_hotkey("Ctrl + Shift + Q")
        self.assertEqual(spec.modifiers, MOD_CONTROL | MOD_SHIFT)
        self.assertEqual(spec.vk, ord("Q"))

        spec = parse_hotkey("alt+f9")
        self.assertEqual(spec.modifiers, MOD_ALT)
        self.assertEqual(spec.vk, 0x78)

        spec = parse_hotkey("win+backtick")
        self.assertEqual(spec.modifiers, MOD_WIN)
        self.assertEqual(spec.vk, 0xC0)

        spec = parse_hotkey("ctrl+plus")
        self.assertEqual(spec.vk, 0xBB)

    def test_function_key_without_modifier(self) -> None:
        spec = parse_hotkey("f24")
        self.assertEqual(spec.modifiers, 0)
        self.assertEqual(spec.vk, 0x87)

    def test_mouse_buttons(self) -> None:
        for name in ("mouse3", "mouse4", "mouse5"):
            spec = parse_hotkey(name)
            self.assertEqual(spec.kind, "mouse")
            self.assertEqual(spec.mouse_button, name)
        self.assertEqual(parse_hotkey("Mouse4").mouse_button, "mouse4")

    def test_invalid(self) -> None:
        for bad in ("", "space", "a", "ctrl+unknown", "ctrl+alt+", "ctrl+alt", "mouse9", "ctrl+mouse4"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_hotkey(bad)


if __name__ == "__main__":
    unittest.main()
