"""Вставка распознанного текста в активное поле ввода (Windows SendInput / буфер обмена)."""

from __future__ import annotations

import bisect
import ctypes
import logging
import threading
import time
from ctypes import wintypes
from typing import Callable

log = logging.getLogger("voice_input")


def _normalize_newlines(text: str) -> str:
    """Один перевод строки — одно нажатие Enter (CRLF и одиночный CR тоже)."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _drop_utf16_tail(text: str, units: int) -> str:
    """Убирает с конца строки примерно units единиц UTF-16 (целыми символами)."""
    if units <= 0 or not text:
        return text
    removed = 0
    index = len(text)
    while index > 0 and removed < units:
        index -= 1
        removed += utf16_units(text[index])
    return text[:index]


def utf16_units(text: str) -> int:
    """Длина строки в единицах UTF-16 (именно столько Backspace нужно для её удаления)."""
    return len(text.encode("utf-16-le")) // 2


def diff_edits(old: str, new: str) -> tuple[int, str]:
    """Возвращает (сколько Backspace нажать, какой текст допечатать), чтобы old -> new.

    Общий префикс не перепечатывается: при потоковых обновлениях обычно меняется
    только хвост, а при дописывании новых слов — вообще ничего не удаляется.
    """
    common = 0
    limit = min(len(old), len(new))
    while common < limit and old[common] == new[common]:
        common += 1
    return utf16_units(old[common:]), new[common:]


# --- Win32 structures for SendInput -----------------------------------------

ULONG_PTR = ctypes.c_size_t

INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_BACK = 0x08
VK_RETURN = 0x0D
VK_TAB = 0x09
VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_V = 0x56


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT
_user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
_user32.GetAsyncKeyState.restype = ctypes.c_short

_MODIFIER_VKS = (VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN)
_KEY_DOWN_MASK = 0x8000

# Сколько ждать, пока пользователь отпустит модификаторы (например, Ctrl+Alt
# из горячей клавиши), прежде чем синтезировать ввод.
MODIFIER_RELEASE_TIMEOUT_SEC = 1.0

# Быстрая замена черновика через буфер обмена имеет смысл только для достаточно
# длинного текста: короткие правки быстрее и безопаснее делать Backspace'ами.
FAST_REPLACE_MIN_UNITS = 40

# Сколько ждать, чтобы активное приложение успело прочитать буфер обмена после
# Ctrl+V, прежде чем вернуть туда прежний текст пользователя. Возврат идёт в
# фоновом потоке и только если в буфере всё ещё наш вставленный текст: иначе
# при длинной вставке старый буфер подставлялся раньше, чем приложение
# обрабатывало Ctrl+V.
PASTE_CLIPBOARD_RESTORE_DELAY_SEC = 0.8


def pressed_modifier_vks() -> list[int]:
    """Список физически зажатых модификаторов (Ctrl/Alt/Shift/Win)."""
    return [
        vk
        for vk in _MODIFIER_VKS
        if _user32.GetAsyncKeyState(vk) & _KEY_DOWN_MASK
    ]


def modifiers_pressed() -> bool:
    return bool(pressed_modifier_vks())


def release_pressed_modifiers(vks: list[int]) -> None:
    """Синтезирует отпускание зажатых модификаторов перед вставкой текста.

    Иначе Backspace при зажатом Ctrl превращается в Ctrl+Backspace (удаление
    предыдущего слова), и замена черновика может «съесть» уже существующий
    текст поля.
    """
    events: list[INPUT] = []
    for vk in vks:
        events.append(_key_event(vk=vk, scan=0, flags=KEYEVENTF_KEYUP))
    if events:
        try:
            _send_events(events)
        except InjectionError:
            log.debug("Не удалось отпустить модификаторы перед вставкой текста.")


def _key_event(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    ev = INPUT()
    ev.type = INPUT_KEYBOARD
    ev.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
    return ev


class InjectionError(OSError):
    """SendInput вставил события частично или был заблокирован (например, UIPI)."""

    def __init__(self, errno_code: int, message: str, *, completed_events: int = 0):
        super().__init__(errno_code, message)
        self.completed_events = max(0, int(completed_events))
        self.typed_chars = 0
        self.removed_units = 0


def _send_events(events: list[INPUT], chunk_size: int = 64) -> None:
    """Отправляет события в активное окно. Бросает InjectionError, если SendInput заблокирован."""
    for start in range(0, len(events), chunk_size):
        chunk = events[start : start + chunk_size]
        array = (INPUT * len(chunk))(*chunk)
        sent = _user32.SendInput(len(chunk), array, ctypes.sizeof(INPUT))
        if sent != len(chunk):
            err = ctypes.get_last_error()
            completed = start + max(0, min(int(sent), len(chunk)))
            raise InjectionError(
                err,
                f"SendInput вставил только {completed} из {len(events)} событий "
                f"(код {err}; часто это значит, что активное окно запущено от администратора)",
                completed_events=completed,
            )


def _press_vk(vk: int, *, extended: bool = False) -> list[INPUT]:
    flags = KEYEVENTF_EXTENDEDKEY if extended else 0
    return [
        _key_event(vk=vk, scan=0, flags=flags),
        _key_event(vk=vk, scan=0, flags=flags | KEYEVENTF_KEYUP),
    ]


def _unicode_char_events(text: str) -> list[INPUT]:
    events: list[INPUT] = []
    raw = text.encode("utf-16-le")
    for i in range(0, len(raw), 2):
        unit = raw[i] | (raw[i + 1] << 8)
        events.append(_key_event(scan=unit, flags=KEYEVENTF_UNICODE))
        events.append(_key_event(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    return events


def word_select_plan(tail: str) -> tuple[int, int, int]:
    """Разбивает выделение хвоста на (символы в конце, прыжки по словам, символы в начале).

    Ctrl+Shift+Left безопасно использовать только для подряд идущих
    буквенно-цифровых слов через обычный пробел: границы таких слов совпадают
    в любом поле ввода. Пунктуацию, дефисы и хвостовые пробелы выделяем
    поштучно. В сумме шаги покрывают ровно весь tail.
    """
    remaining = tail
    tail_chars = 0
    word_jumps = 0
    head_chars = 0
    while remaining:
        # Хвостовую пунктуацию и пробелы снимаем посимвольно, чтобы не потерять
        # последнее слово перед точкой/запятой.
        while remaining and not remaining[-1].isalnum():
            tail_chars += utf16_units(remaining[-1])
            remaining = remaining[:-1]
        if not remaining:
            break
        parts = remaining.split(" ")
        last = parts[-1]
        if not last.isalnum():
            # Слово с дефисом, подчёркиванием и т.п.: его границы в разных полях
            # ввода неоднозначны, поэтому выделяем такой токен целиком посимвольно.
            tail_chars += utf16_units(last)
            remaining = remaining[: -len(last)]
            continue
        pure = 0
        for part in reversed(parts):
            if part and part.isalnum():
                pure += 1
            else:
                break
        if pure < 2:
            # Одиночное слово прыжком не выделить, не зацепив текст перед черновиком.
            tail_chars += utf16_units(last)
            remaining = remaining[: -len(last)]
            continue
        selected = parts[-(pure - 1) :]
        selected_len = sum(len(part) for part in selected) + (len(selected) - 1)
        head_chars = utf16_units(remaining[: len(remaining) - selected_len])
        word_jumps = pure - 1
        break
    return tail_chars, word_jumps, head_chars


class SendInputBackend:
    """Печатает текст в активное поле через синтетические нажатия клавиш."""

    def __init__(
        self,
        newline_mode: str = "enter",
        clipboard_restore_delay: float = PASTE_CLIPBOARD_RESTORE_DELAY_SEC,
        clipboard_restore_async: bool = True,
    ):
        self.newline_mode = newline_mode
        self.clipboard_restore_delay = clipboard_restore_delay
        self.clipboard_restore_async = clipboard_restore_async
        self._clipboard_lock = threading.Lock()
        self._clipboard_generation = 0

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        events: list[INPUT] = []
        for _ in range(count):
            events.extend(_press_vk(VK_BACK))
        try:
            _send_events(events)
        except InjectionError as exc:
            exc.removed_units = min(count, exc.completed_events // 2)
            raise

    def select_left(self, count: int, tail: str | None = None) -> None:
        """Выделяет count единиц UTF-16 слева от курсора через Shift+Left.

        Если передан выделяемый хвост tail, подряд идущие слова выделяются
        быстрыми прыжками Ctrl+Shift+Left, а пунктуация и края — посимвольно.
        """
        if count <= 0:
            return
        if tail is not None and utf16_units(tail) == count:
            tail_chars, word_jumps, head_chars = word_select_plan(tail)
        else:
            tail_chars, word_jumps, head_chars = count, 0, 0
        events: list[INPUT] = [_key_event(vk=VK_SHIFT, scan=0, flags=0)]
        for _ in range(tail_chars):
            # Стрелки — расширенные клавиши: без KEYEVENTF_EXTENDEDKEY многие
            # приложения (например, Tk/часть Electron-полей) не видят выделение.
            events.extend(_press_vk(VK_LEFT, extended=True))
        if word_jumps:
            events.append(_key_event(vk=VK_CONTROL, scan=0, flags=0))
            for _ in range(word_jumps):
                events.extend(_press_vk(VK_LEFT, extended=True))
            events.append(_key_event(vk=VK_CONTROL, scan=0, flags=KEYEVENTF_KEYUP))
        for _ in range(head_chars):
            events.extend(_press_vk(VK_LEFT, extended=True))
        events.append(_key_event(vk=VK_SHIFT, scan=0, flags=KEYEVENTF_KEYUP))
        try:
            _send_events(events)
        except InjectionError:
            release = []
            if word_jumps:
                release.append(_key_event(vk=VK_CONTROL, scan=0, flags=KEYEVENTF_KEYUP))
            release.append(_key_event(vk=VK_SHIFT, scan=0, flags=KEYEVENTF_KEYUP))
            try:
                _send_events(release)
            except InjectionError:
                pass
            try:
                self.collapse_selection()
            except InjectionError:
                pass
            raise

    def collapse_selection(self) -> None:
        """Снимает выделение, возвращая курсор к его правому краю."""
        _send_events(_press_vk(VK_RIGHT, extended=True))

    def delete_selection(self) -> None:
        """Удаляет выделенное одним Backspace (если выделения нет — один символ)."""
        self.backspace(1)

    def paste_text(self, text: str) -> None:
        """Вставляет text через Ctrl+V, временно подменяя буфер обмена."""
        if not text:
            return
        previous = get_clipboard_text()
        set_clipboard_text(text)
        events = [
            _key_event(vk=VK_CONTROL, scan=0, flags=0),
            _key_event(vk=VK_V, scan=0, flags=0),
            _key_event(vk=VK_V, scan=0, flags=KEYEVENTF_KEYUP),
            _key_event(vk=VK_CONTROL, scan=0, flags=KEYEVENTF_KEYUP),
        ]
        try:
            _send_events(events)
        except InjectionError as exc:
            try:
                _send_events(
                    [
                        _key_event(vk=VK_V, scan=0, flags=KEYEVENTF_KEYUP),
                        _key_event(vk=VK_CONTROL, scan=0, flags=KEYEVENTF_KEYUP),
                    ]
                )
            except InjectionError:
                pass
            if exc.completed_events >= 2:
                # Ctrl и V уже нажаты — вставка, скорее всего, произошла; не откатываем её.
                self._schedule_clipboard_restore(previous, text)
                return
            self._restore_clipboard_now(previous, text)
            raise
        self._schedule_clipboard_restore(previous, text)

    def _schedule_clipboard_restore(self, previous: str | None, pasted: str) -> None:
        if previous is None or previous == pasted:
            return
        with self._clipboard_lock:
            self._clipboard_generation += 1
            generation = self._clipboard_generation
        if not self.clipboard_restore_async or self.clipboard_restore_delay <= 0:
            if self.clipboard_restore_delay > 0:
                time.sleep(self.clipboard_restore_delay)
            self._restore_clipboard_now(previous, pasted)
            return

        def restore() -> None:
            time.sleep(self.clipboard_restore_delay)
            with self._clipboard_lock:
                if generation != self._clipboard_generation:
                    return
                self._restore_clipboard_now(previous, pasted)

        threading.Thread(target=restore, name="clipboard-restore", daemon=True).start()

    def _restore_clipboard_now(self, previous: str | None, pasted: str) -> None:
        if previous is None or previous == pasted:
            return
        try:
            # Возвращаем буфер, только если пользователь/другое приложение
            # не успели положить туда что-то своё, и только если там всё ещё
            # наш вставленный текст.
            if get_clipboard_text() != pasted:
                return
            set_clipboard_text(previous)
        except OSError:
            log.debug("Не удалось вернуть прежний текст в буфер обмена.")

    def _newline_events(self) -> list[INPUT]:
        if self.newline_mode == "shift_enter":
            return [
                _key_event(vk=VK_SHIFT, scan=0, flags=0),
                _key_event(vk=VK_RETURN, scan=0, flags=0),
                _key_event(vk=VK_RETURN, scan=0, flags=KEYEVENTF_KEYUP),
                _key_event(vk=VK_SHIFT, scan=0, flags=KEYEVENTF_KEYUP),
            ]
        return _press_vk(VK_RETURN)

    def type_text(self, text: str) -> None:
        if not text:
            return
        text = _normalize_newlines(text)
        events: list[INPUT] = []
        boundaries: list[int] = []
        for ch in text:
            if ch == "\n":
                events.extend(self._newline_events())
            elif ch == "\t":
                events.extend(_press_vk(VK_TAB))
            else:
                events.extend(_unicode_char_events(ch))
            boundaries.append(len(events))
        try:
            _send_events(events)
        except InjectionError as exc:
            exc.typed_chars = bisect.bisect_right(boundaries, exc.completed_events)
            raise


# --- Clipboard ---------------------------------------------------------------

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.GlobalAlloc.argtypes = (wintypes.UINT, ctypes.c_size_t)
_kernel32.GlobalAlloc.restype = ctypes.c_void_p
_kernel32.GlobalLock.argtypes = (ctypes.c_void_p,)
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
_kernel32.GlobalFree.argtypes = (ctypes.c_void_p,)
_kernel32.GlobalFree.restype = ctypes.c_void_p
_user32.OpenClipboard.argtypes = (wintypes.HWND,)
_user32.OpenClipboard.restype = wintypes.BOOL
_user32.EmptyClipboard.restype = wintypes.BOOL
_user32.SetClipboardData.argtypes = (wintypes.UINT, ctypes.c_void_p)
_user32.SetClipboardData.restype = ctypes.c_void_p
_user32.GetClipboardData.argtypes = (wintypes.UINT,)
_user32.GetClipboardData.restype = ctypes.c_void_p
_user32.CloseClipboard.restype = wintypes.BOOL


def get_clipboard_text() -> str | None:
    """Возвращает текст из буфера обмена Windows или None, если текста нет."""
    for _ in range(15):
        if _user32.OpenClipboard(None):
            break
        time.sleep(0.03)
    else:
        return None

    try:
        handle = _user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def set_clipboard_text(text: str) -> None:
    """Кладёт текст в буфер обмена Windows (CF_UNICODETEXT)."""
    data = (text + "\0").encode("utf-16-le")
    for _ in range(15):
        if _user32.OpenClipboard(None):
            break
        time.sleep(0.03)
    else:
        raise OSError("Не удалось открыть буфер обмена (занят другим приложением)")

    handle = None
    try:
        if not _user32.EmptyClipboard():
            raise OSError(ctypes.get_last_error(), "EmptyClipboard завершился ошибкой")
        handle = _kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not handle:
            raise OSError(ctypes.get_last_error(), "GlobalAlloc завершился ошибкой")
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            raise OSError(ctypes.get_last_error(), "GlobalLock завершился ошибкой")
        ctypes.memmove(ptr, data, len(data))
        _kernel32.GlobalUnlock(handle)
        if not _user32.SetClipboardData(CF_UNICODETEXT, handle):
            raise OSError(ctypes.get_last_error(), "SetClipboardData завершился ошибкой")
        handle = None  # буфер обмена забрал владение
    finally:
        _user32.CloseClipboard()
        if handle:
            _kernel32.GlobalFree(handle)


# --- TextInjector ------------------------------------------------------------


class TextInjector:
    """Следит за уже вставленным текстом и обновляет поле ввода.

    Режимы:
      live      — текст появляется в поле по мере распознавания (частичные
                  гипотезы заменяются через Backspace).
      on_stop   — поле не трогается до остановки, затем вставляется финальный текст.
      clipboard — финальный текст только копируется в буфер обмена.
    """

    def __init__(
        self,
        mode: str = "live",
        backend: SendInputBackend | None = None,
        newline_mode: str = "enter",
        replace_method: str = "backspace",
        modifiers_down: Callable[[], bool] | None = None,
        modifier_vks: Callable[[], list[int]] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ):
        self.mode = mode
        self.backend = backend or SendInputBackend(newline_mode)
        self._newline_mode = newline_mode
        self._replace_method = replace_method
        if hasattr(self.backend, "newline_mode"):
            self.backend.newline_mode = newline_mode
        self.inserted = ""
        self._modifiers_down = modifiers_down or modifiers_pressed
        self._modifier_vks = modifier_vks or pressed_modifier_vks
        self._sleep = sleep_fn or time.sleep
        self._monotonic = monotonic_fn or time.monotonic
        self._release_supported = modifiers_down is None

    @property
    def newline_mode(self) -> str:
        return self._newline_mode

    @newline_mode.setter
    def newline_mode(self, value: str) -> None:
        self._newline_mode = value
        if hasattr(self.backend, "newline_mode"):
            self.backend.newline_mode = value

    @property
    def replace_method(self) -> str:
        return self._replace_method

    @replace_method.setter
    def replace_method(self, value: str) -> None:
        self._replace_method = value

    def reset(self) -> None:
        self.inserted = ""

    def _wait_modifiers_released(self, timeout: float) -> None:
        """Ждёт отпускания Ctrl/Alt/Shift/Win, чтобы не слать им Backspace/символы."""
        if not self._modifiers_down():
            return
        deadline = self._monotonic() + timeout
        while self._modifiers_down():
            if self._monotonic() >= deadline:
                if self._release_supported:
                    release_pressed_modifiers(self._modifier_vks())
                else:
                    log.warning(
                        "Модификаторы всё ещё зажаты — вставка текста может сработать как сочетание клавиш."
                    )
                return
            self._sleep(0.01)

    def update(self, text: str, final: bool = False) -> None:
        if self.mode == "clipboard":
            if final and text.strip():
                set_clipboard_text(text)
            return
        if self.mode == "on_stop" and not final:
            return
        text = _normalize_newlines(text)
        if text == self.inserted:
            return
        if not final and self._modifiers_down():
            # Частичную гипотезу можно пропустить: следующая или финал её заменят.
            # Пока зажаты модификаторы, Backspace/символы ушли бы как Ctrl+Backspace и т.п.
            return
        if final:
            self._wait_modifiers_released(MODIFIER_RELEASE_TIMEOUT_SEC)
        old = self.inserted
        backspaces, suffix = diff_edits(old, text)
        prefix_len = len(text) - len(suffix)
        if self._can_fast_replace(final, backspaces, suffix):
            self._fast_replace(text, backspaces, suffix, prefix_len)
            return
        if backspaces:
            try:
                self.backend.backspace(backspaces)
            except Exception as exc:
                removed = getattr(exc, "removed_units", 0)
                if removed:
                    self.inserted = _drop_utf16_tail(old, min(int(removed), backspaces))
                raise
            # Хвост старого текста уже удалён — фиксируем фактическое состояние,
            # даже если следующим шагом type_text упадёт.
            self.inserted = text[:prefix_len]
        if suffix:
            try:
                self.backend.type_text(suffix)
            except Exception as exc:
                typed = getattr(exc, "typed_chars", 0)
                if typed:
                    typed = max(0, min(int(typed), len(suffix)))
                    self.inserted += suffix[:typed]
                raise
        self.inserted = text

    def _can_fast_replace(self, final: bool, backspaces: int, suffix: str) -> bool:
        if not final or self._replace_method != "clipboard":
            return False
        if backspaces + utf16_units(suffix) < FAST_REPLACE_MIN_UNITS:
            return False
        backend = self.backend
        if not hasattr(backend, "paste_text"):
            return False
        if backspaces > 0 and not hasattr(backend, "select_left"):
            return False
        if not suffix and not hasattr(backend, "delete_selection"):
            return False
        return True

    def _fast_replace(self, text: str, backspaces: int, suffix: str, prefix_len: int) -> None:
        """Заменяет хвост черновика: выделяет его Shift+Left и вставляет финал через Ctrl+V."""
        backend = self.backend
        selected = False
        if backspaces:
            old_tail = self.inserted[prefix_len:]
            backend.select_left(backspaces, old_tail)
            selected = True
        try:
            if suffix:
                try:
                    backend.paste_text(suffix)
                except InjectionError:
                    raise
                except OSError:
                    # Буфер обмена недоступен: печатаем финал поверх выделения.
                    try:
                        backend.type_text(suffix)
                    except Exception as exc:
                        typed = getattr(exc, "typed_chars", 0)
                        if typed:
                            typed = max(0, min(int(typed), len(suffix)))
                            self.inserted = text[:prefix_len + typed]
                        raise
            else:
                try:
                    backend.delete_selection()
                except Exception as exc:
                    removed = getattr(exc, "removed_units", 0)
                    if removed:
                        self.inserted = text[:prefix_len]
                    raise
        except Exception:
            if selected and hasattr(backend, "collapse_selection"):
                try:
                    backend.collapse_selection()
                except Exception:
                    pass
            raise
        self.inserted = text

    def undo(self) -> None:
        """Удаляет из поля всё, что успели вставить в текущей сессии."""
        if not self.inserted:
            return
        self._wait_modifiers_released(MODIFIER_RELEASE_TIMEOUT_SEC)
        count = utf16_units(self.inserted)
        self.backend.backspace(count)
        self.inserted = ""
