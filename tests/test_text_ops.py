"""Тесты диффа правок и инъекции текста (diff_edits, TextInjector, SendInput)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import FakeBackend
from voice_input.text_ops import (
    KEYEVENTF_KEYUP,
    VK_RETURN,
    VK_SHIFT,
    InjectionError,
    SendInputBackend,
    TextInjector,
    diff_edits,
    utf16_units,
)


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

    def test_long_final_replacement_types_without_touching_clipboard(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        backend.text = "существующий текст: "
        draft = "черновик zipformer который надо заменить"
        injector.update(draft, final=False)
        backend.calls.clear()

        final = "Черновик GigaAM, который надо заменить!"
        with mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip:
            injector.update(final, final=True)
        set_clip.assert_not_called()

        self.assertEqual(backend.text, "существующий текст: " + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(
            backend.calls,
            [
                ("bs", utf16_units(draft)),
                ("type", final),
            ],
        )

    def test_long_final_append_only_types_suffix(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        existing = "начало: "
        backend.text = existing
        draft = "старый текст"
        injector.update(draft, final=False)

        suffix = " и длинное продолжение, которого ещё не было в поле"
        final = draft + suffix
        injector.update(final, final=True)
        self.assertEqual(backend.text, existing + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(backend.calls, [("type", draft), ("type", suffix)])

    def test_long_final_deletion_only_deletes_tail_once(self) -> None:
        backend = FakeBackend()
        injector = TextInjector("live", backend=backend)
        backend.text = "начало: "
        injector.update("x" * 60, final=False)
        backend.calls.clear()

        final = "x" * 10
        injector.update(final, final=True)
        self.assertEqual(backend.text, "начало: " + final)
        self.assertEqual(injector.inserted, final)
        self.assertEqual(backend.calls, [("bs", 50)])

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


if __name__ == "__main__":
    unittest.main()
