"""Быстрые юнит-тесты без модели и без реального ввода в активное окно."""

from __future__ import annotations

import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mic_test
from voice_input.audio import (
    AudioError,
    MicCapture,
    StreamingLinearResampler,
    choose_input_device,
    describe_input_device,
    is_auto_device,
    list_input_devices,
    resolve_input_device,
)
from voice_input.commands import apply_voice_commands
from voice_input.config import load_config, save_input_device
from voice_input.hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    parse_hotkey,
)
from voice_input.text_ops import (
    KEYEVENTF_KEYUP,
    VK_CONTROL,
    VK_LEFT,
    VK_RETURN,
    VK_RIGHT,
    VK_SHIFT,
    VK_V,
    InjectionError,
    SendInputBackend,
    TextInjector,
    diff_edits,
    utf16_units,
)
from voice_input.tray import make_icon_image


class FakeBackend:
    def __init__(self) -> None:
        self.text = ""
        self.calls: list[tuple[str, object]] = []

    def backspace(self, count: int) -> None:
        if count > 0:
            self.calls.append(("bs", count))
            self.text = self.text[:-count] if count <= len(self.text) else ""

    def type_text(self, text: str) -> None:
        if text:
            self.calls.append(("type", text))
            self.text += text


class FastFakeBackend(FakeBackend):
    """Фейковый backend с выделением и вставкой через буфер обмена."""

    def __init__(self) -> None:
        super().__init__()
        self.selected = 0
        self.collapsed = 0
        self.paste_error: BaseException | None = None

    def select_left(self, count: int) -> None:
        self.calls.append(("select", count))
        self.selected += count

    def collapse_selection(self) -> None:
        self.calls.append(("collapse",))
        self.collapsed += 1
        self.selected = 0

    def _replace_selected(self, text: str) -> None:
        if self.selected:
            self.text = self.text[: len(self.text) - self.selected] + text
            self.selected = 0
        else:
            self.text += text

    def paste_text(self, text: str) -> None:
        if self.paste_error is not None:
            error = self.paste_error
            self.paste_error = None
            raise error
        self.calls.append(("paste", text))
        self._replace_selected(text)

    def delete_selection(self) -> None:
        self.calls.append(("delete_sel",))
        if not self.selected:
            raise AssertionError("delete_selection без выделения")
        self._replace_selected("")

    def type_text(self, text: str) -> None:
        if self.selected:
            self.calls.append(("type", text))
            self._replace_selected(text)
        else:
            super().type_text(text)


class DiffEditsTests(unittest.TestCase):
    def test_append_only(self) -> None:
        self.assertEqual(diff_edits("привет", "привет мир"), (0, " мир"))

    def test_remove_tail(self) -> None:
        self.assertEqual(diff_edits("привет", "прив"), (2, ""))

    def test_replace_tail(self) -> None:
        self.assertEqual(diff_edits("abc", "abd"), (1, "d"))

    def test_equal(self) -> None:
        self.assertEqual(diff_edits("abc", "abc"), (0, ""))
        self.assertEqual(diff_edits("", ""), (0, ""))

    def test_empty(self) -> None:
        self.assertEqual(diff_edits("", "abc"), (0, "abc"))
        self.assertEqual(diff_edits("abc", ""), (3, ""))

    def test_utf16_surrogates(self) -> None:
        self.assertEqual(utf16_units("😀"), 2)
        self.assertEqual(utf16_units("привет"), 6)
        self.assertEqual(diff_edits("😀", ""), (2, ""))
        self.assertEqual(diff_edits("а😀", "а"), (2, ""))
        self.assertEqual(diff_edits("😀", "😀!"), (0, "!"))


class TextInjectorTests(unittest.TestCase):
    def test_live_updates_only_changed_tail(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)

        injector.update("привет", final=False)
        self.assertEqual(backend.text, "привет")

        backend.calls.clear()
        injector.update("привет мир", final=False)
        self.assertEqual(backend.calls, [("type", " мир")])
        self.assertEqual(backend.text, "привет мир")

        backend.calls.clear()
        injector.update("привет, мир!", final=False)
        # Общий префикс «привет» не перепечатывается; меняется только хвост.
        self.assertEqual(backend.calls, [("bs", 4), ("type", ", мир!")])
        self.assertEqual(backend.text, "привет, мир!")

        injector.update("привет, мир!", final=False)
        self.assertEqual(backend.text, "привет, мир!")

    def test_live_undo_removes_inserted(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("частичный текст", final=False)
        injector.undo()
        self.assertEqual(backend.text, "")
        self.assertEqual(backend.calls[-1], ("bs", utf16_units("частичный текст")))

    def test_final_empty_clears_partial(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("что-то", final=False)
        injector.update("", final=True)
        self.assertEqual(backend.text, "")

    def test_on_stop_ignores_partials(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("on_stop", backend=backend)
        injector.update("частичный", final=False)
        self.assertEqual(backend.text, "")
        self.assertEqual(backend.calls, [])

        injector.update("Итоговый текст.", final=True)
        self.assertEqual(backend.text, "Итоговый текст.")
        self.assertEqual(backend.calls, [("type", "Итоговый текст.")])

    def test_clipboard_only_on_final(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("clipboard", backend=backend)
        with mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip:
            injector.update("частичный", final=False)
            set_clip.assert_not_called()
            injector.update("   ", final=True)
            set_clip.assert_not_called()
            injector.update("Готовый текст.", final=True)
            set_clip.assert_called_once_with("Готовый текст.")
            injector.update("Готовый текст.", final=True)
            self.assertEqual(set_clip.call_count, 2)
            injector.undo()
        self.assertEqual(backend.text, "")

    def test_live_updates_normalize_newlines_to_one_enter(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("строка1\r\nстрока2\rстрока3")
        self.assertEqual(backend.text, "строка1\nстрока2\nстрока3")
        self.assertEqual(injector.inserted, "строка1\nстрока2\nстрока3")

        injector.update("строка1\r\nстрока2")
        self.assertEqual(backend.text, "строка1\nстрока2")

        raw_backend = SendInputBackend()
        with mock.patch("voice_input.text_ops._send_events") as send:
            raw_backend.type_text("a\r\nb\rc")
        events = send.call_args.args[0]
        returns = [
            event
            for event in events
            if int(event.ki.wVk) == VK_RETURN
            and not (int(event.ki.dwFlags) & KEYEVENTF_KEYUP)
        ]
        self.assertEqual(len(returns), 2)
        self.assertEqual(len(events), 10)

    def test_shift_enter_newline_mode(self) -> None:
        raw_backend = SendInputBackend(newline_mode="shift_enter")
        with mock.patch("voice_input.text_ops._send_events") as send:
            raw_backend.type_text("a\nb")
        events = send.call_args.args[0]
        self.assertEqual(len(events), 8)
        # Shift вниз, Enter вниз/вверх, Shift вверх.
        self.assertEqual((int(events[2].ki.wVk), int(events[2].ki.dwFlags)), (VK_SHIFT, 0))
        self.assertEqual((int(events[3].ki.wVk), int(events[3].ki.dwFlags)), (VK_RETURN, 0))
        self.assertEqual(
            (int(events[4].ki.wVk), int(events[4].ki.dwFlags)),
            (VK_RETURN, KEYEVENTF_KEYUP),
        )
        self.assertEqual(
            (int(events[5].ki.wVk), int(events[5].ki.dwFlags)),
            (VK_SHIFT, KEYEVENTF_KEYUP),
        )

        injector = TextInjector("live", newline_mode="shift_enter")
        self.assertEqual(injector.backend.newline_mode, "shift_enter")
        injector.newline_mode = "enter"
        self.assertEqual(injector.backend.newline_mode, "enter")

    def test_clipboard_replace_selects_draft_tail_and_pastes_final(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        backend.text = "существующий текст: "
        draft = "черновик zipformer который надо заменить"
        injector.update(draft, final=False)
        backend.calls.clear()

        final = "Черновик GigaAM, который надо заменить!"
        injector.update(final, final=True)

        self.assertEqual(backend.text, "существующий текст: " + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(
            backend.calls,
            [
                ("select", utf16_units(draft)),
                ("paste", final),
            ],
        )
        self.assertEqual(backend.selected, 0)
        self.assertEqual(backend.collapsed, 0)

    def test_clipboard_replace_short_or_intermediate_uses_backspace(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        injector.update("привет", final=False)
        backend.calls.clear()

        injector.update("Привет!", final=True)
        self.assertEqual(backend.text, "Привет!")
        self.assertEqual([name for name, _ in backend.calls], ["bs", "type"])

        # Промежуточные обновления длинного черновика тоже идут старым путём.
        backend2 = FastFakeBackend()
        injector2 = TextInjector("live", backend=backend2, replace_method="clipboard")
        injector2.update("а" * 50 + " раз", final=False)
        backend2.calls.clear()
        injector2.update("б" * 50 + " два", final=False)
        self.assertEqual([name for name, _ in backend2.calls], ["bs", "type"])
        self.assertEqual(backend2.text, "б" * 50 + " два")

    def test_clipboard_replace_append_only_pastes_suffix_without_selection(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        existing = "начало: "
        backend.text = existing
        draft = "старый текст"
        injector.update(draft, final=False)

        suffix = " и длинное продолжение, которого ещё не было в поле"
        final = draft + suffix
        injector.update(final, final=True)
        self.assertEqual(backend.text, existing + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(backend.calls, [("type", draft), ("paste", suffix)])
        self.assertEqual(backend.selected, 0)
        self.assertEqual(backend.collapsed, 0)

    def test_clipboard_replace_falls_back_to_typing_when_clipboard_unavailable(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        backend.text = "начало: "
        draft = "длинный черновик zipformer, который нужно заменить целиком"
        injector.update(draft, final=False)
        backend.calls.clear()
        backend.paste_error = OSError("буфер обмена занят")

        final = "Длинный черновик GigaAM, который нужно заменить целиком!"
        injector.update(final, final=True)

        self.assertEqual(backend.text, "начало: " + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(
            backend.calls,
            [("select", utf16_units(draft)), ("type", final)],
        )
        self.assertEqual(backend.selected, 0)
        self.assertEqual(backend.collapsed, 0)

    def test_clipboard_replace_paste_failure_collapses_selection_for_safe_undo(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        backend.text = "начало: "
        draft = "длинный черновик zipformer, который нужно заменить целиком"
        injector.update(draft, final=False)
        backend.calls.clear()
        backend.paste_error = InjectionError(5, "SendInput blocked", completed_events=0)

        final = "Длинный черновик GigaAM, который нужно заменить целиком!"
        with self.assertRaises(InjectionError):
            injector.update(final, final=True)

        self.assertEqual(backend.text, "начало: " + draft)
        self.assertEqual(backend.selected, 0)
        self.assertEqual(backend.collapsed, 1)
        self.assertEqual(injector.inserted, draft)

        # После снятия выделения undo безопасно удаляет только черновик.
        injector.undo()
        self.assertEqual(backend.text, "начало: ")

    def test_clipboard_replace_deletion_only_selects_and_deletes_once(self) -> None:
        backend = FastFakeBackend()
        injector = TextInjector("live", backend=backend, replace_method="clipboard")
        backend.text = "начало: "
        injector.update("x" * 60, final=False)
        backend.calls.clear()

        final = "x" * 10
        injector.update(final, final=True)
        self.assertEqual(backend.text, "начало: " + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(backend.calls, [("select", 50), ("delete_sel",)])
        self.assertEqual(backend.selected, 0)

    def test_send_input_select_and_paste_events(self) -> None:
        raw_backend = SendInputBackend(clipboard_restore_delay=0.01)
        with mock.patch("voice_input.text_ops._send_events") as send:
            raw_backend.select_left(3)
        events = send.call_args.args[0]
        self.assertEqual(len(events), 8)
        self.assertEqual((int(events[0].ki.wVk), int(events[0].ki.dwFlags)), (VK_SHIFT, 0))
        for index in range(3):
            down, up = events[1 + 2 * index], events[2 + 2 * index]
            self.assertEqual((int(down.ki.wVk), int(down.ki.dwFlags)), (VK_LEFT, 0))
            self.assertEqual((int(up.ki.wVk), int(up.ki.dwFlags)), (VK_LEFT, KEYEVENTF_KEYUP))
        self.assertEqual(
            (int(events[-1].ki.wVk), int(events[-1].ki.dwFlags)),
            (VK_SHIFT, KEYEVENTF_KEYUP),
        )

        with mock.patch("voice_input.text_ops.get_clipboard_text", return_value="старое"), \
             mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip, \
             mock.patch("voice_input.text_ops._send_events") as send, \
             mock.patch("voice_input.text_ops.time.sleep") as sleep:
            raw_backend.paste_text("новое")
        self.assertEqual(set_clip.call_args_list, [mock.call("новое"), mock.call("старое")])
        sleep.assert_called_once_with(0.01)
        events = send.call_args.args[0]
        self.assertEqual(
            [(int(e.ki.wVk), int(e.ki.dwFlags)) for e in events],
            [
                (VK_CONTROL, 0),
                (VK_V, 0),
                (VK_V, KEYEVENTF_KEYUP),
                (VK_CONTROL, KEYEVENTF_KEYUP),
            ],
        )

        # Если прежнего текста в буфере не было, возвращать нечего.
        with mock.patch("voice_input.text_ops.get_clipboard_text", return_value=None), \
             mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip, \
             mock.patch("voice_input.text_ops._send_events"), \
             mock.patch("voice_input.text_ops.time.sleep") as sleep:
            raw_backend.paste_text("новое")
        set_clip.assert_called_once_with("новое")
        sleep.assert_not_called()

        # При сбое SendInput буфер возвращается сразу, без ожидания.
        with mock.patch("voice_input.text_ops.get_clipboard_text", return_value="старое"), \
             mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip, \
             mock.patch(
                 "voice_input.text_ops._send_events",
                 side_effect=[InjectionError(5, "blocked"), None],
             ), \
             mock.patch("voice_input.text_ops.time.sleep") as sleep:
            with self.assertRaises(InjectionError):
                raw_backend.paste_text("новое")
        self.assertEqual(set_clip.call_args_list, [mock.call("новое"), mock.call("старое")])
        sleep.assert_not_called()

        # Если Ctrl и V уже успели нажаться, считаем вставку выполненной и ждём перед возвратом буфера.
        with mock.patch("voice_input.text_ops.get_clipboard_text", return_value="старое"), \
             mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip, \
             mock.patch(
                 "voice_input.text_ops._send_events",
                 side_effect=[InjectionError(5, "blocked", completed_events=2), None],
             ), \
             mock.patch("voice_input.text_ops.time.sleep") as sleep:
            raw_backend.paste_text("новое")
        self.assertEqual(set_clip.call_args_list, [mock.call("новое"), mock.call("старое")])
        sleep.assert_called_once_with(0.01)

    def test_send_input_select_failure_releases_shift_and_collapses(self) -> None:
        raw_backend = SendInputBackend()
        with mock.patch(
            "voice_input.text_ops._send_events",
            side_effect=[InjectionError(5, "blocked"), None, None],
        ) as send:
            with self.assertRaises(InjectionError):
                raw_backend.select_left(2)
        self.assertEqual(send.call_count, 3)
        shift_up_events = send.call_args_list[1].args[0]
        self.assertEqual(
            [(int(e.ki.wVk), int(e.ki.dwFlags)) for e in shift_up_events],
            [(VK_SHIFT, KEYEVENTF_KEYUP)],
        )
        collapse_events = send.call_args_list[2].args[0]
        self.assertEqual(
            [(int(e.ki.wVk), int(e.ki.dwFlags)) for e in collapse_events],
            [(VK_RIGHT, 0), (VK_RIGHT, KEYEVENTF_KEYUP)],
        )

    def test_backspace_partial_failure_tracks_removed_units(self) -> None:
        class FailingBackend(FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.fail_after: int | None = None

            def backspace(self, count: int) -> None:
                if self.fail_after is not None:
                    removed = min(count, self.fail_after)
                    self.fail_after = None
                    super().backspace(removed)
                    exc = OSError("SendInput blocked")
                    exc.removed_units = removed  # type: ignore[attr-defined]
                    raise exc
                super().backspace(count)

        backend = FailingBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("привет мир")
        backend.fail_after = 4
        with self.assertRaises(OSError):
            injector.update("привет!")
        # «привет мир» → «привет!»: удалены 4 единицы хвоста « мир», «!» ещё нет.
        self.assertEqual(backend.text, "привет")
        self.assertEqual(injector.inserted, "привет")

        injector.update("привет!")
        self.assertEqual(backend.text, "привет!")
        injector.undo()
        self.assertEqual(backend.text, "")

    def test_type_partial_failure_tracks_typed_chars_and_undo(self) -> None:
        class FailingBackend(FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.fail_after: int | None = None

            def type_text(self, text: str) -> None:
                if self.fail_after is not None:
                    partial = text[: self.fail_after]
                    self.fail_after = None
                    super().type_text(partial)
                    exc = OSError("SendInput blocked")
                    exc.typed_chars = len(partial)  # type: ignore[attr-defined]
                    raise exc
                super().type_text(text)

        backend = FailingBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("привет")
        backend.fail_after = 2
        with self.assertRaises(OSError):
            injector.update("привет, мир!")
        # Общий префикс «привет» не перепечатывался; вставились только «, ».
        self.assertEqual(backend.text, "привет, ")
        self.assertEqual(injector.inserted, "привет, ")
        injector.undo()
        self.assertEqual(backend.text, "")

    def test_existing_field_text_is_preserved_on_replacement(self) -> None:
        backend = FakeBackend()
        backend.text = "Уже существующий текст "
        injector = TextInjector("live", backend=backend)
        injector.update("привет", final=False)
        injector.update("привет мир", final=False)
        backend.calls.clear()
        injector.update("Привет, мир.", final=True)
        # Удаляется ровно черновик диктовки (10 символов), не трогая текст до него.
        self.assertEqual(backend.calls[0], ("bs", utf16_units("привет мир")))
        self.assertEqual(backend.text, "Уже существующий текст Привет, мир.")

    def test_partials_skipped_while_modifiers_pressed(self) -> None:
        backend = FakeBackend()
        held = [True]
        injector = TextInjector(
            "live", backend=backend, modifiers_down=lambda: held[0]
        )
        injector.update("черновик", final=False)
        self.assertEqual(backend.calls, [])
        self.assertEqual(injector.inserted, "")
        held[0] = False
        injector.update("черновик", final=False)
        self.assertEqual(backend.text, "черновик")

    def test_final_waits_for_modifier_release(self) -> None:
        backend = FakeBackend()
        held = [True]
        now = [0.0]

        def sleep(dt: float) -> None:
            now[0] += dt
            if now[0] >= 0.05:
                held[0] = False

        injector = TextInjector(
            "live",
            backend=backend,
            modifiers_down=lambda: held[0],
            sleep_fn=sleep,
            monotonic_fn=lambda: now[0],
        )
        injector.update("черновик", final=False)
        injector.update("Привет, мир.", final=True)
        self.assertTrue(held[0] is False)
        self.assertEqual(backend.text, "Привет, мир.")
        self.assertGreaterEqual(now[0], 0.05)

    def test_stuck_modifiers_released_before_injection(self) -> None:
        backend = FakeBackend()
        with mock.patch(
            "voice_input.text_ops.modifiers_pressed", return_value=True
        ), mock.patch(
            "voice_input.text_ops.pressed_modifier_vks", return_value=[0x11]
        ), mock.patch(
            "voice_input.text_ops.release_pressed_modifiers"
        ) as release:
            injector = TextInjector(
                "live",
                backend=backend,
                sleep_fn=lambda _dt: None,
                monotonic_fn=iter([0.0, 2.0]).__next__,
            )
            injector.update("текст", final=True)
        release.assert_called_once_with([0x11])
        self.assertEqual(backend.text, "текст")

    def test_failed_type_after_successful_backspace_keeps_prefix(self) -> None:
        class FailingBackend(FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.fail_after: int | None = None

            def type_text(self, text: str) -> None:
                if self.fail_after is not None:
                    partial = text[: self.fail_after]
                    self.fail_after = None
                    super().type_text(partial)
                    exc = OSError("SendInput blocked")
                    exc.typed_chars = len(partial)  # type: ignore[attr-defined]
                    raise exc
                super().type_text(text)

        backend = FailingBackend()
        injector = TextInjector("live", backend=backend)
        injector.update("привет мир")
        backend.fail_after = 0
        with self.assertRaises(OSError):
            injector.update("привет!")
        self.assertEqual(backend.text, "привет")
        self.assertEqual(injector.inserted, "привет")
        injector.undo()
        self.assertEqual(backend.text, "")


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
        self.assertEqual(cfg.replace_method, "backspace")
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
                    "replace_method": "CLIPBOARD",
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
        self.assertEqual(cfg.replace_method, "clipboard")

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
                {"replace_method": "magic"},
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


class ResamplerTests(unittest.TestCase):
    def test_48k_to_16k_length_and_signal(self) -> None:
        resampler = StreamingLinearResampler(48000, 16000)
        t = np.arange(4800, dtype=np.float32) / 48000.0
        signal = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        chunks = [signal[i:i + 700] for i in range(0, len(signal), 700)]
        out = np.concatenate([resampler.process(c) for c in chunks])
        self.assertLessEqual(len(out), 1605)
        self.assertGreaterEqual(len(out), 1595)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(float(np.max(np.abs(out))), 0.6)

    def test_identity_rate(self) -> None:
        resampler = StreamingLinearResampler(16000, 16000)
        x = np.linspace(-0.5, 0.5, 320, dtype=np.float32)
        np.testing.assert_allclose(resampler.process(x), x)


class InputDeviceInfoTests(unittest.TestCase):
    def test_default_device_info(self) -> None:
        fake = {"index": 1, "name": "Headset", "default_samplerate": 44100.0}
        with mock.patch("voice_input.audio.sd.query_devices", return_value=fake):
            self.assertEqual(describe_input_device(None), (1, "Headset", 44100))

    def test_list_input_devices_cleans_names(self) -> None:
        fake = [
            {
                "max_input_channels": 1,
                "name": " Mic\nArray ",
                "default_samplerate": 48000.0,
            },
            {
                "max_input_channels": 0,
                "name": "Output",
                "default_samplerate": 44100.0,
            },
        ]
        with mock.patch("voice_input.audio.sd.query_devices", return_value=fake):
            self.assertEqual(list_input_devices(), [(0, "Mic Array", 48000)])

    def test_choose_input_device_by_position(self) -> None:
        devices = [(1, "First", 16000), (9, "Second", 44100)]
        answers = iter(["", "abc", "3", "2"])
        output: list[str] = []
        with mock.patch("voice_input.audio.list_input_devices", return_value=devices):
            chosen = choose_input_device(
                input_fn=lambda _prompt: next(answers),
                print_fn=output.append,
            )
        self.assertEqual(chosen, 9)
        self.assertTrue(any("1) First" in line for line in output))
        self.assertTrue(any("2) Second" in line for line in output))
        self.assertTrue(any("Некорректный номер" in line for line in output))

    def test_choose_input_device_cancel(self) -> None:
        devices = [(1, "First", 16000)]
        output: list[str] = []

        def eof(_prompt: str) -> str:
            raise EOFError

        with mock.patch("voice_input.audio.list_input_devices", return_value=devices):
            chosen = choose_input_device(input_fn=eof, print_fn=output.append)
        self.assertIsNone(chosen)
        self.assertTrue(any("прерван" in line for line in output))

    def test_is_auto_device(self) -> None:
        self.assertTrue(is_auto_device(None))
        self.assertTrue(is_auto_device(""))
        self.assertTrue(is_auto_device("  "))
        self.assertTrue(is_auto_device("default"))
        self.assertTrue(is_auto_device("Default"))
        self.assertTrue(is_auto_device("AUTO"))
        self.assertTrue(is_auto_device(" auto "))
        self.assertFalse(is_auto_device(8))
        self.assertFalse(is_auto_device("Microphone Array"))
        self.assertFalse(is_auto_device("12"))

    def test_resolve_input_device_auto_values(self) -> None:
        # Авто-значения резолвятся в None (системное устройство по умолчанию)
        # без обращения к устройствам.
        for value in (None, "", "  ", "default", "Default", "auto", " AUTO "):
            with self.subTest(value=value):
                self.assertIsNone(resolve_input_device(value))


class MicCaptureTests(unittest.TestCase):
    class FakeStream:
        instances: list["MicCaptureTests.FakeStream"] = []
        fail_rates: set[int] = set()

        def __init__(
            self,
            device=None,
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=0,
            callback=None,
        ) -> None:
            self.device = device
            self.samplerate = samplerate
            self.blocksize = blocksize
            self.callback = callback
            self.started = False
            self.closed = False
            MicCaptureTests.FakeStream.instances.append(self)

        def start(self) -> None:
            if self.samplerate in MicCaptureTests.FakeStream.fail_rates:
                raise RuntimeError(f"unsupported rate {self.samplerate}")
            self.started = True

        def stop(self) -> None:
            self.started = False

        def close(self) -> None:
            self.closed = True

    def setUp(self) -> None:
        self.FakeStream.instances = []
        self.FakeStream.fail_rates = set()

    def test_requested_48k_is_resampled_even_when_open_succeeds(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 48000)
            self.assertIsNotNone(capture._resampler)
            stream = self.FakeStream.instances[0]
            self.assertEqual(stream.samplerate, 48000)
            self.assertEqual(stream.blocksize, 4800)
            self.assertTrue(stream.started)

            stream.callback(np.full((4800, 1), 0.25, dtype=np.float32), 4800, None, None)
            block = capture.queue.get_nowait()
            self.assertEqual(len(block), 1600)
            self.assertTrue(np.allclose(block, 0.25, atol=1e-5))

            capture.stop()
            self.assertIsNone(capture._resampler)
            self.assertIsNone(capture._stream)
            self.assertTrue(stream.closed)

    def test_requested_16k_has_no_resampler(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=16000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 16000)
            self.assertIsNone(capture._resampler)
            stream = self.FakeStream.instances[0]
            self.assertEqual(stream.blocksize, 1600)
            stream.callback(np.full((1600, 1), 0.5, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertEqual(len(block), 1600)
            self.assertTrue(np.allclose(block, 0.5))
            capture.stop()
            self.assertTrue(stream.closed)

    def test_input_gain_amplifies_and_clips(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=16000, block_ms=100, gain=2.0)
            capture.start()
            stream = self.FakeStream.instances[0]
            stream.callback(np.full((1600, 1), 0.25, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, 0.5))
            # Усиленный сигнал громче 100 % ограничивается диапазоном [-1, 1].
            stream.callback(np.full((1600, 1), 0.8, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, 1.0))
            stream.callback(np.full((1600, 1), -0.9, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, -1.0))
            capture.stop()

    def test_fallback_to_native_rate_uses_resampler(self) -> None:
        self.FakeStream.fail_rates = {48000}
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 44100.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 44100)
            self.assertIsNotNone(capture._resampler)
            self.assertEqual(len(self.FakeStream.instances), 2)
            first, second = self.FakeStream.instances
            self.assertEqual(first.samplerate, 48000)
            self.assertTrue(first.closed)
            self.assertEqual(second.samplerate, 44100)
            self.assertTrue(second.started)
            self.assertEqual(second.blocksize, 4410)

            second.callback(np.ones((4410, 1), dtype=np.float32), 4410, None, None)
            block = capture.queue.get_nowait()
            self.assertGreaterEqual(len(block), 1590)
            self.assertLessEqual(len(block), 1610)
            self.assertTrue(np.isfinite(block).all())
            self.assertLessEqual(float(np.max(np.abs(block))), 1.1)
            capture.stop()
            self.assertTrue(second.closed)

    def test_same_native_rate_failure_is_reported_once(self) -> None:
        self.FakeStream.fail_rates = {48000}
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 48000.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            with self.assertRaises(AudioError) as ctx:
                capture.start()
            self.assertIsNone(capture._stream)
            self.assertIsNone(capture._resampler)
            self.assertEqual(len(self.FakeStream.instances), 1)
            self.assertTrue(self.FakeStream.instances[0].closed)
            self.assertEqual(str(ctx.exception).count("Попытка на 48000"), 1)

    def test_auto_device_refreshes_portaudio(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.refresh_portaudio"
        ) as mock_refresh:
            capture = MicCapture(device="default", samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_called_once()
            self.assertEqual(len(self.FakeStream.instances), 1)
            self.assertIsNone(self.FakeStream.instances[0].device)
            capture.stop()

    def test_none_device_does_not_refresh_portaudio(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.refresh_portaudio"
        ) as mock_refresh:
            capture = MicCapture(device=None, samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_not_called()
            capture.stop()

    def test_explicit_device_does_not_refresh_portaudio(self) -> None:
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 16000.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ), mock.patch("voice_input.audio.refresh_portaudio") as mock_refresh:
            capture = MicCapture(device=8, samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_not_called()
            self.assertEqual(self.FakeStream.instances[0].device, 8)
            capture.stop()


class MicTestPlaybackTests(unittest.TestCase):
    def test_prepare_playback_identity(self) -> None:
        audio = np.linspace(-0.5, 0.5, 800, dtype=np.float32)
        result = mic_test.prepare_playback(audio, 16000, 16000)
        self.assertIs(result, audio)

    def test_prepare_playback_resamples(self) -> None:
        t = np.arange(8000, dtype=np.float32) / 8000.0
        audio = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        result = mic_test.prepare_playback(audio, 8000, 16000)
        self.assertGreaterEqual(len(result), 15990)
        self.assertLessEqual(len(result), 16000)
        self.assertTrue(np.isfinite(result).all())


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


class VoiceCommandsTests(unittest.TestCase):
    def test_punctuation_commands(self) -> None:
        cases = {
            "Привет поставить точку": "Привет.",
            "Привет, поставить точку.": "Привет.",
            "Привет поставить точку Как дела": "Привет. Как дела",
            "Привет. Поставить точку": "Привет.",
            "Привет поставить запятую мир": "Привет, мир",
            "Привет поставить вопросительный знак": "Привет?",
            "Привет поставить восклицательный знак": "Привет!",
            "Привет поставить двоеточие мир": "Привет: мир",
            "Привет поставить точку с запятой мир": "Привет; мир",
            "Привет поставить тире мир": "Привет — мир",
            "поставить точку": ".",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), expected)

    def test_newline_and_hyphen(self) -> None:
        self.assertEqual(
            apply_voice_commands("Привет перенос строки Пока"),
            "Привет\nПока",
        )
        self.assertEqual(
            apply_voice_commands("Привет, перенос строки, пока"),
            "Привет\nпока",
        )
        self.assertEqual(
            apply_voice_commands("Привет. Перенос строки Пока"),
            "Привет.\nПока",
        )
        self.assertEqual(
            apply_voice_commands("кто поставить дефис то"),
            "кто-то",
        )
        self.assertEqual(
            apply_voice_commands("Скажи: новая строка"),
            "Скажи:\n",
        )

    def test_plain_text_unchanged(self) -> None:
        for text in (
            "обычный текст без команд",
            "Это точка невозврата",
            "в документе новый абзац",
            "",
        ):
            with self.subTest(text=text):
                self.assertEqual(apply_voice_commands(text), text)

    def test_delete_words(self) -> None:
        cases = {
            "привет мир удалить 1 слово": "привет",
            "привет мир удалить одно слово": "привет",
            "один два три удалить два слова": "один",
            "привет мир удалить слово": "привет",
            "привет мир удалить": "привет",
            "привет мир удалить 10 слов": "",
            "привет мир, удалить одно слово.": "привет",
            "привет мир удалить 1 слово пока": "привет пока",
            "привет мир удалить всё": "",
            "привет мир удалить весь текст": "",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), expected)

    def test_delete_characters(self) -> None:
        cases = {
            "привет мир удалить 1 символ": "привет ми",
            "привет мир удалить 4 символа": "привет",
            "привет мир удалить один символ": "привет ми",
            "привет мир удалить одну букву": "привет ми",
            "привет мир удалить 20 символов": "",
            "привет мир удалить 0 символов": "привет мир",
            "привет мир удалить двадцать один символ": "",
            "привет мир поставить точку удалить 1 символ": "привет мир",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), expected)

    def test_delete_multiple_and_idempotent(self) -> None:
        once = apply_voice_commands("один два три удалить 1 слово удалить 1 слово")
        self.assertEqual(once, "один")
        self.assertEqual(apply_voice_commands(once), once)

    def test_idempotent(self) -> None:
        once = apply_voice_commands(
            "Привет поставить запятую мир поставить точку перенос строки пока"
        )
        self.assertEqual(once, "Привет, мир.\nпока")
        self.assertEqual(apply_voice_commands(once), once)

    def test_ordinary_delete_phrases_unchanged(self) -> None:
        cases = (
            "Я хочу удалить файл",
            "Как удалить программу",
            "Помоги удалить вирус с компьютера",
            "Мы будем удалять старые файлы",
            "Я хочу удалить всё лишнее",
            "привет мир удалить всё пока",
            "привет мир удалить все слова пока",
            "привет мир удалить все символы пока",
            "привет мир удалить пока",
            "привет мир удалить всё-таки",
            "  обычный текст с пробелами  ",
            "привет\nмир",
        )
        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), source)

    def test_delete_forms_and_newlines(self) -> None:
        cases = {
            "привет мир удалить": "привет",
            "привет мир удали": "привет",
            "привет мир удалите": "привет",
            "привет мир удали 1 слово": "привет",
            "привет мир удаляй 2 символа": "привет м",
            "один два три удалите 2 слова": "один",
            "привет мир удалить всё.": "",
            "привет мир удалить все слова": "",
            "привет мир удалить все символы": "",
            "привет мир удалить весь текст": "",
            "привет мир удалить текст": "",
            "привет мир удалить 0 символов": "привет мир",
            "привет мир удалить 100 слов": "",
            "привет\nмир удалить 3 символа": "привет",
            "привет\nмир удалить 4 символа": "привет",
            "привет\nмир удалить 1 символ пока": "привет\nми пока",
            "привет\nмир удалить 1 слово пока": "привет пока",
            "один два\nтри удалить одно слово": "один два",
            "один два три удалить 2 слова пока": "один пока",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), expected)

    def test_punctuation_newline_and_spaces(self) -> None:
        cases = {
            "Привет поставить точку\nПока": "Привет.\nПока",
            "Привет поставить запятую\nПока": "Привет,\nПока",
            "Привет поставить точку с запятой\nПока": "Привет;\nПока",
            "  обычный текст  ": "  обычный текст  ",
            "обычный текст\nс переносом": "обычный текст\nс переносом",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(apply_voice_commands(source), expected)


class DecodeSessionCommandsTests(unittest.TestCase):
    @staticmethod
    def _run(text: str, *, enabled: bool = True, refiner=None) -> list[tuple[str, int, str]]:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return text

        events: list[tuple[str, int, str]] = []
        cfg = Config(
            model_dir=Path("."),
            tail_padding_sec=0.0,
            max_duration_sec=30.0,
            voice_commands_enabled=enabled,
        )
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, value: events.append((kind, sid, value)),
            capture_factory=FakeMic,
            refiner=refiner,
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)
        return events

    def test_partial_and_final_have_commands_applied(self) -> None:
        events = self._run("привет поставить точку")
        partials = [text for kind, _, text in events if kind == "partial"]
        self.assertIn("привет.", partials)
        self.assertEqual([text for kind, _, text in events if kind == "final"], ["привет."])

    def test_refiner_result_also_gets_commands(self) -> None:
        class FakeRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                return "уточнённый текст поставить точку"

        events = self._run("черновик", refiner=FakeRefiner())
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["уточнённый текст."],
        )

    def test_delete_command_applies_to_partial_and_final(self) -> None:
        events = self._run("привет мир удалить одно слово")
        partials = [text for kind, _, text in events if kind == "partial"]
        self.assertIn("привет", partials)
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["привет"],
        )

    def test_commands_can_be_disabled(self) -> None:
        events = self._run("привет поставить точку", enabled=False)
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["привет поставить точку"],
        )

    def test_session_capture_is_always_fixed_to_16k(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        with mock.patch("voice_input.session.MicCapture") as mic_cls:
            cfg = Config(model_dir=Path("."), input_device=3, input_gain=2.0)
            session = DecodeSession(mock.Mock(), cfg, emit=lambda *args: None)
            session._capture_factory()
        mic_cls.assert_called_once_with(
            device=3, samplerate=16000, block_ms=100, gain=2.0
        )


class RefinerProtocolTests(unittest.TestCase):
    def test_worker_protocol_and_restart(self) -> None:
        from voice_input import refiner as refiner_module
        from voice_input.refiner import GigaAMRefiner

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            worker = tmp_path / "fake_worker.py"
            worker.write_text(
                "import json, struct, sys\n"
                "out = sys.stdout.buffer\n"
                "def send(obj):\n"
                "    out.write((json.dumps(obj) + '\\n').encode('utf-8'))\n"
                "    out.flush()\n"
                "send({'ready': True})\n"
                "data = sys.stdin.buffer\n"
                "while True:\n"
                "    header = data.read(4)\n"
                "    if len(header) < 4:\n"
                "        break\n"
                "    count = struct.unpack('<I', header)[0]\n"
                "    if count == 0:\n"
                "        break\n"
                "    raw = data.read(count * 4)\n"
                "    if len(raw) < count * 4:\n"
                "        break\n"
                "    send({'ok': True, 'text': 'samples=' + str(count)})\n",
                encoding="utf-8",
            )
            with mock.patch.object(refiner_module, "WORKER_SCRIPT", worker):
                client = GigaAMRefiner(model_dir, worker_python=Path(sys.executable))
                try:
                    client.start(timeout=10.0)
                    self.assertEqual(
                        client.refine(np.zeros(1600, dtype=np.float32)),
                        "samples=1600",
                    )
                    client.close()
                    # После закрытия клиент поднимает процесс заново.
                    self.assertEqual(
                        client.refine(np.zeros(800, dtype=np.float32)),
                        "samples=800",
                    )
                finally:
                    client.close()

    def test_cancel_and_close_interrupt_waiting_request(self) -> None:
        from voice_input import refiner as refiner_module
        from voice_input.refiner import GigaAMRefiner, RefinerError

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            worker = tmp_path / "sleeping_worker.py"
            worker.write_text(
                "import json, struct, sys, time\n"
                "out = sys.stdout.buffer\n"
                "def send(obj):\n"
                "    out.write((json.dumps(obj) + '\\n').encode('utf-8'))\n"
                "    out.flush()\n"
                "send({'ready': True})\n"
                "data = sys.stdin.buffer\n"
                "while True:\n"
                "    header = data.read(4)\n"
                "    if len(header) < 4:\n"
                "        break\n"
                "    count = struct.unpack('<I', header)[0]\n"
                "    if count == 0:\n"
                "        break\n"
                "    raw = data.read(count * 4)\n"
                "    if len(raw) < count * 4:\n"
                "        break\n"
                "    time.sleep(30)\n"
                "    send({'ok': True, 'text': 'late'})\n",
                encoding="utf-8",
            )
            with mock.patch.object(refiner_module, "WORKER_SCRIPT", worker):
                client = GigaAMRefiner(model_dir, worker_python=Path(sys.executable))

                def start_refine(cancel_event: threading.Event | None) -> tuple[threading.Thread, list[BaseException]]:
                    errors: list[BaseException] = []

                    def target() -> None:
                        try:
                            client.refine(np.zeros(800, dtype=np.float32), cancel_event=cancel_event)
                        except BaseException as exc:  # noqa: BLE001
                            errors.append(exc)

                    thread = threading.Thread(target=target, daemon=True)
                    thread.start()
                    return thread, errors

                try:
                    client.start(timeout=10.0)
                    cancel = threading.Event()
                    thread, errors = start_refine(cancel)
                    time.sleep(0.15)
                    started = time.monotonic()
                    cancel.set()
                    thread.join(timeout=2.0)
                    cancel_elapsed = time.monotonic() - started
                    self.assertFalse(thread.is_alive())
                    self.assertLess(cancel_elapsed, 1.5)
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], RefinerError)
                    self.assertIn("отменено", str(errors[0]).lower())

                    # Закрытие во время ожидания ответа не должно ждать 60 секунд.
                    thread, errors = start_refine(None)
                    time.sleep(0.15)
                    started = time.monotonic()
                    client.close()
                    close_elapsed = time.monotonic() - started
                    thread.join(timeout=2.0)
                    self.assertFalse(thread.is_alive())
                    self.assertLess(close_elapsed, 1.5)
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], RefinerError)
                    self.assertIn("закрывается", str(errors[0]).lower())
                finally:
                    client.close()

    def test_start_error_when_python_missing(self) -> None:
        from voice_input.refiner import GigaAMRefiner, RefinerError

        with tempfile.TemporaryDirectory() as tmp:
            client = GigaAMRefiner(Path(tmp), worker_python=Path(tmp) / "no-python.exe")
            with self.assertRaises(RefinerError):
                client.start(timeout=1.0)
            client.close()


class DecodeSessionRefinerTests(unittest.TestCase):
    def test_refiner_gets_only_real_audio_and_replaces_final(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()
                self.started = False
                self.stopped = False

            def start(self) -> None:
                self.started = True
                self.queue.put(np.full(1600, 0.25, dtype=np.float32))
                self.queue.put(np.full(1600, -0.25, dtype=np.float32))

            def stop(self) -> None:
                self.stopped = True

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик Zipformer"

        class FakeRefiner:
            def __init__(self) -> None:
                self.received: np.ndarray | None = None

            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                self.received = np.asarray(samples).copy()
                return "уточнённый GigaAM"

        mic = FakeMic()
        refiner = FakeRefiner()
        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.8, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=lambda: mic,
            refiner=refiner,
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)

        self.assertFalse(session._thread.is_alive())
        self.assertEqual([t for k, _, t in events if k == "final"], ["уточнённый GigaAM"])
        self.assertIsNotNone(refiner.received)
        assert refiner.received is not None
        # Только два реальных блока по 1600 сэмплов; хвостовая тишина не попала.
        self.assertEqual(len(refiner.received), 3200)
        self.assertTrue(np.allclose(refiner.received[:1600], 0.25))
        self.assertTrue(np.allclose(refiner.received[1600:], -0.25))

    def test_refiner_error_falls_back_to_zipformer(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик Zipformer"

        class BrokenRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                raise RuntimeError("boom")

        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.0, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=FakeMic,
            refiner=BrokenRefiner(),
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)
        self.assertEqual([t for k, _, t in events if k == "final"], ["черновик Zipformer"])

    def test_cancel_during_refine_emits_canceled(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик"

        entered = threading.Event()
        seen: list[object] = []

        class BlockingRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                seen.append(len(samples))
                entered.set()
                assert cancel_event is not None
                seen.append(cancel_event.wait(2.0))
                if cancel_event.is_set():
                    raise RuntimeError("отменено")
                return "не должно"

        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.0, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=FakeMic,
            refiner=BlockingRefiner(),
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while (
            not any(kind == "partial" for kind, _, _ in events)
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        session.request_stop()
        self.assertTrue(entered.wait(2.0))
        session.request_cancel()
        session.join(timeout=2.0)

        self.assertFalse(session._thread.is_alive())
        kinds = [kind for kind, _, _ in events]
        self.assertIn("canceled", kinds)
        self.assertNotIn("final", kinds)
        self.assertNotIn("error", kinds)
        self.assertEqual(seen[0], 3200)
        self.assertEqual(seen[1], True)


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


class DownloadModelTests(unittest.TestCase):
    def test_download_file_sets_timeout(self) -> None:
        import download_model

        class FakeResponse:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self.headers = {"Content-Length": str(len(data))}

            def __enter__(self):
                return self

            def __exit__(self, *args: object) -> bool:
                return False

            def read(self, size: int) -> bytes:
                chunk, self._data = self._data[:size], self._data[size:]
                return chunk

        data = b"abc" * 100
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.bin"
            with mock.patch(
                "download_model.urllib.request.urlopen",
                return_value=FakeResponse(data),
            ) as urlopen:
                result = download_model.download_file(
                    "https://example.test/model.bin", dest, expected_size=len(data)
                )
            self.assertEqual(result, dest)
            self.assertEqual(dest.read_bytes(), data)
            self.assertEqual(
                urlopen.call_args.kwargs.get("timeout"),
                download_model.DOWNLOAD_TIMEOUT_SEC,
            )


class LogTrimTests(unittest.TestCase):
    def test_trims_to_freshest_half_when_over_threshold(self) -> None:
        from main import _trim_log_file

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "voice_input.log"
            log_path.write_text(
                "".join(f"line {i:03d}\n" for i in range(200)), encoding="utf-8"
            )
            _trim_log_file(log_path, max_bytes=100)

            kept = log_path.read_text(encoding="utf-8")
            kept_lines = kept.splitlines()
            # Осталась примерно половина самых свежих строк, целыми строками.
            self.assertGreater(len(kept_lines), 60)
            self.assertLess(len(kept_lines), 140)
            self.assertTrue(all(line.startswith("line ") for line in kept_lines))
            self.assertEqual(kept_lines[-1], "line 199")
            self.assertNotIn("line 000", kept)

    def test_no_trim_under_threshold(self) -> None:
        from main import _trim_log_file

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "voice_input.log"
            log_path.write_text("старая\nстрока\n", encoding="utf-8")
            before = log_path.read_bytes()
            _trim_log_file(log_path, max_bytes=10_000_000)
            self.assertEqual(log_path.read_bytes(), before)

    def test_missing_file_is_noop(self) -> None:
        from main import _trim_log_file

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "nope.log"
            _trim_log_file(log_path, max_bytes=10)
            self.assertFalse(log_path.exists())


if __name__ == "__main__":
    unittest.main()
