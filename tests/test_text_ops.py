"""Тесты диффа правок и инъекции текста (diff_edits, TextInjector, SendInput)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import FakeBackend, FastFakeBackend
from voice_input.text_ops import (
    KEYEVENTF_EXTENDEDKEY,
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
    word_select_plan,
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



class WordSelectPlanTests(unittest.TestCase):
    def test_plain_words_accelerated(self) -> None:
        # «привет » выделяется посимвольно, «мир как дела» — тремя прыжками.
        self.assertEqual(word_select_plan("привет мир как дела"), (0, 3, 7))

    def test_trailing_punctuation_peeled_then_words_accelerated(self) -> None:
        self.assertEqual(word_select_plan("привет, мир как дела."), (1, 2, 12))

    def test_hyphenated_word_peeled_char_by_char(self) -> None:
        self.assertEqual(word_select_plan("a b c well-known"), (11, 2, 2))

    def test_plan_preserves_total_length_for_any_tail(self) -> None:
        tails = [
            "привет",
            "привет мир",
            "привет, мир!",
            "a b c well-known",
            "два  пробела подряд",
            "строка\nвторая строка",
            "😀 привет мир",
        ]
        for tail in tails:
            tail_chars, jumps, head_chars = word_select_plan(tail)
            # Число посимвольных шагов + слова, которые покрывают прыжки.
            words_units = (
                utf16_units(tail)
                - tail_chars
                - head_chars
            )
            if jumps == 0:
                self.assertEqual(words_units, 0, tail)
            else:
                self.assertGreater(words_units, 0, tail)
                self.assertLess(tail_chars + head_chars, utf16_units(tail), tail)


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
        self.assertEqual(backend.last_select_tail, draft)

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
        raw_backend = SendInputBackend(
            clipboard_restore_delay=0.01, clipboard_restore_async=False
        )
        with mock.patch("voice_input.text_ops._send_events") as send:
            raw_backend.select_left(3)
        events = send.call_args.args[0]
        self.assertEqual(len(events), 8)
        self.assertEqual((int(events[0].ki.wVk), int(events[0].ki.dwFlags)), (VK_SHIFT, 0))
        for index in range(3):
            down, up = events[1 + 2 * index], events[2 + 2 * index]
            self.assertEqual(
                (int(down.ki.wVk), int(down.ki.dwFlags)),
                (VK_LEFT, KEYEVENTF_EXTENDEDKEY),
            )
            self.assertEqual(
                (int(up.ki.wVk), int(up.ki.dwFlags)),
                (VK_LEFT, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP),
            )
        self.assertEqual(
            (int(events[-1].ki.wVk), int(events[-1].ki.dwFlags)),
            (VK_SHIFT, KEYEVENTF_KEYUP),
        )

        with mock.patch(
            "voice_input.text_ops.get_clipboard_text",
            side_effect=["старое", "новое"],
        ), \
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
        with mock.patch(
            "voice_input.text_ops.get_clipboard_text",
            side_effect=["старое", "новое"],
        ), \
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
        with mock.patch(
            "voice_input.text_ops.get_clipboard_text",
            side_effect=["старое", "новое"],
        ), \
             mock.patch("voice_input.text_ops.set_clipboard_text") as set_clip, \
             mock.patch(
                 "voice_input.text_ops._send_events",
                 side_effect=[InjectionError(5, "blocked", completed_events=2), None],
             ), \
             mock.patch("voice_input.text_ops.time.sleep") as sleep:
            raw_backend.paste_text("новое")
        self.assertEqual(set_clip.call_args_list, [mock.call("новое"), mock.call("старое")])
        sleep.assert_called_once_with(0.01)

    def test_send_input_select_long_draft_uses_word_jumps(self) -> None:
        raw_backend = SendInputBackend()
        draft = " ".join(["слово"] * 200)
        with mock.patch("voice_input.text_ops._send_events") as send:
            raw_backend.select_left(utf16_units(draft), draft)
        events = send.call_args.args[0]
        left_downs = [
            event
            for event in events
            if int(event.ki.wVk) == VK_LEFT
            and not (int(event.ki.dwFlags) & KEYEVENTF_KEYUP)
        ]
        vks = [int(event.ki.wVk) for event in events]
        self.assertIn(VK_CONTROL, vks)
        # 200 слов: 199 прыжков + 6 символов первого слова, а не 1199 стрелок.
        self.assertEqual(len(left_downs), 205)
        self.assertEqual(vks[0], VK_SHIFT)
        self.assertEqual(vks[-1], VK_SHIFT)

    def test_send_input_async_clipboard_restore_does_not_block_and_respects_user_copy(self) -> None:
        raw_backend = SendInputBackend(clipboard_restore_delay=0.01)
        clipboard = {"value": "старое"}

        def fake_get() -> str:
            return clipboard["value"]

        def fake_set(value: str) -> None:
            clipboard["value"] = value

        with mock.patch("voice_input.text_ops.get_clipboard_text", side_effect=fake_get), \
             mock.patch("voice_input.text_ops.set_clipboard_text", side_effect=fake_set), \
             mock.patch("voice_input.text_ops._send_events"), \
             mock.patch("voice_input.text_ops.threading.Thread") as thread_cls, \
             mock.patch("voice_input.text_ops.time.sleep"):
            raw_backend.paste_text("новое")
            # Вставка вернулась сразу, буфер ещё наш — приложение успеет его прочитать.
            self.assertEqual(clipboard["value"], "новое")
            target = thread_cls.call_args.kwargs["target"]
            self.assertTrue(thread_cls.call_args.kwargs["daemon"])
            target()
            self.assertEqual(clipboard["value"], "старое")

            # Если пользователь успел скопировать своё, старый буфер не затираем.
            clipboard["value"] = "старое"
            raw_backend.paste_text("новое2")
            clipboard["value"] = "пользовательское"
            thread_cls.call_args.kwargs["target"]()
            self.assertEqual(clipboard["value"], "пользовательское")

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
            [
                (VK_RIGHT, KEYEVENTF_EXTENDEDKEY),
                (VK_RIGHT, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP),
            ],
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


if __name__ == "__main__":
    unittest.main()
