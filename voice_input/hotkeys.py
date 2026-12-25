"""Глобальные горячие клавиши и кнопки мыши для Windows.

Клавиатурные сочетания регистрируются через RegisterHotKey (система сама
«съедает» нажатие, поэтому оно не попадает в активное приложение).
Кнопки мыши (mouse3/mouse4/mouse5) ловятся низкоуровневым хуком WH_MOUSE_LL.
Пока идёт запись, дополнительно перехватывается Esc для отмены.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("voice_input")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
WM_APP = 0x8000
WM_XBUTTONDOWN = 0x020B
WM_XBUTTONUP = 0x020C
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
XBUTTON1 = 0x0001
XBUTTON2 = 0x0002
WH_MOUSE_LL = 14
VK_ESCAPE = 0x1B
PM_NOREMOVE = 0x0000

HOTKEY_ID = 1
CANCEL_ID = 2
WM_APP_ENABLE_CANCEL = WM_APP + 1
WM_APP_DISABLE_CANCEL = WM_APP + 2

_MODIFIERS = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "windows": MOD_WIN,
    "super": MOD_WIN,
}

_NAMED_KEYS = {
    "space": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "backspace": 0x08,
    "esc": 0x1B,
    "escape": 0x1B,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "pause": 0x13,
    "printscreen": 0x2C,
    "minus": 0xBD,
    "comma": 0xBC,
    "period": 0xBE,
    "slash": 0xBF,
    "`": 0xC0,
    "backtick": 0xC0,
    "tilde": 0xC0,
    "ё": 0xC0,
    "=": 0xBB,
    "equals": 0xBB,
    "plus": 0xBB,
    ";": 0xBA,
    "'": 0xDE,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
}
for _i in range(1, 25):
    _NAMED_KEYS[f"f{_i}"] = 0x6F + _i  # F1=0x70 ... F24=0x87

_MOUSE_NAMES = {"mouse3", "mouse4", "mouse5"}

# --- Win32 prototypes --------------------------------------------------------

user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
user32.RegisterHotKey.restype = wintypes.BOOL
user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
user32.UnregisterHotKey.restype = wintypes.BOOL
user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
user32.GetMessageW.restype = ctypes.c_int
user32.PeekMessageW.argtypes = (
    ctypes.POINTER(wintypes.MSG),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
    wintypes.UINT,
)
user32.PeekMessageW.restype = wintypes.BOOL
user32.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.PostThreadMessageW.restype = wintypes.BOOL
user32.SetWindowsHookExW.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD)
user32.SetWindowsHookExW.restype = ctypes.c_void_p
user32.UnhookWindowsHookEx.argtypes = (ctypes.c_void_p,)
user32.UnhookWindowsHookEx.restype = wintypes.BOOL
user32.CallNextHookEx.argtypes = (ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
user32.CallNextHookEx.restype = ctypes.c_ssize_t
kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetCurrentThreadId.restype = wintypes.DWORD


@dataclass(frozen=True)
class HotkeySpec:
    raw: str
    kind: str  # "keyboard" | "mouse"
    modifiers: int = 0
    vk: int = 0
    mouse_button: str = ""


def parse_hotkey(spec: str) -> HotkeySpec:
    """'ctrl+alt+space' -> keyboard; 'mouse4' / 'mouse5' / 'mouse3' -> mouse."""
    raw = spec.strip()
    lowered = raw.lower().replace(" ", "").replace("ё", "`")
    if lowered in _MOUSE_NAMES:
        return HotkeySpec(raw=raw, kind="mouse", mouse_button=lowered)
    if not lowered:
        raise ValueError("hotkey пуст")

    parts = [p for p in lowered.split("+") if p]
    if not parts:
        raise ValueError(f"Некорректная горячая клавиша: {spec!r}")

    modifiers = 0
    for token in parts[:-1]:
        if token not in _MODIFIERS:
            raise ValueError(
                f"Неизвестный модификатор {token!r} в hotkey={spec!r}. "
                "Допустимо: ctrl, alt, shift, win."
            )
        modifiers |= _MODIFIERS[token]

    key = parts[-1]
    if not key and raw.endswith("+"):
        key = "+"

    if key in _NAMED_KEYS:
        vk = _NAMED_KEYS[key]
        is_function_key = key.startswith("f") and key[1:].isdigit()
    elif len(key) == 1 and key.isascii() and key.isalnum():
        vk = ord(key.upper())
        is_function_key = False
    elif key == "+":
        vk = 0xBB  # VK_OEM_PLUS
        is_function_key = False
    elif len(key) == 1 and key.isascii():
        scan = user32.VkKeyScanW(ord(key))
        if scan == -1 or scan == 0xFFFF:
            raise ValueError(f"Не удалось определить клавишу {key!r} в hotkey={spec!r}")
        vk = scan & 0xFF
        is_function_key = False
    else:
        raise ValueError(
            f"Неизвестная клавиша {key!r} в hotkey={spec!r}. "
            "Примеры: ctrl+alt+space, ctrl+shift+q, alt+f9, mouse4."
        )

    if modifiers == 0 and not is_function_key:
        raise ValueError(
            f"Для hotkey={spec!r} нужен хотя бы один модификатор (ctrl/alt/shift/win), "
            "иначе клавиша будет перехвачена глобально. Можно также mouse4/mouse5/mouse3."
        )
    return HotkeySpec(raw=raw, kind="keyboard", modifiers=modifiers, vk=vk)


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", _POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


_MouseHookProc = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
)


def _format_register_error(spec: HotkeySpec, code: int) -> str:
    reasons = {
        5: "доступ запрещён",
        1400: "некорректное сочетание клавиш",
        1409: "это сочетание уже занято другим приложением",
    }
    reason = reasons.get(code, "неизвестная ошибка")
    return (
        f"Не удалось зарегистрировать hotkey={spec.raw!r}: {reason} (код {code}). "
        "Измените hotkey в config.json (например, 'ctrl+alt+space' или 'mouse4')."
    )


class HotkeyListener:
    """Слушает глобальную кнопку и шлёт в callback действия 'toggle' / 'cancel'."""

    def __init__(self, spec: str, on_action: Callable[[str], None]):
        self.spec = parse_hotkey(spec)
        self._on_action = on_action
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._ready = threading.Event()
        self._error: str | None = None
        self._hook: int | None = None
        self._hook_proc = None
        self._cancel_enabled = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="hotkey-listener", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise RuntimeError("Обработчик горячей клавиши не запустился за 5 секунд")
        if self._error:
            raise RuntimeError(self._error)

    def set_cancel_enabled(self, enabled: bool) -> None:
        """Включает/выключает перехват Esc (нужен только во время записи)."""
        if not self._thread_id:
            return
        msg = WM_APP_ENABLE_CANCEL if enabled else WM_APP_DISABLE_CANCEL
        user32.PostThreadMessageW(self._thread_id, msg, 0, 0)

    def stop(self) -> None:
        thread, tid = self._thread, self._thread_id
        if thread is not None and thread.is_alive() and tid:
            user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            thread.join(timeout=2.0)
        self._thread = None
        self._thread_id = 0

    def _mouse_proc(self, n_code: int, w_param: int, l_param: int) -> int:
        try:
            if n_code >= 0:
                button = self.spec.mouse_button
                if button == "mouse3":
                    if w_param in (WM_MBUTTONDOWN, WM_MBUTTONUP):
                        if w_param == WM_MBUTTONDOWN:
                            self._on_action("toggle")
                        return 1
                elif w_param in (WM_XBUTTONDOWN, WM_XBUTTONUP):
                    info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                    xbutton = (info.mouseData >> 16) & 0xFFFF
                    wanted = XBUTTON1 if button == "mouse4" else XBUTTON2
                    if xbutton == wanted:
                        if w_param == WM_XBUTTONDOWN:
                            self._on_action("toggle")
                        return 1
        except Exception:  # noqa: BLE001
            # Исключение не должно «зависать» в WH_MOUSE_LL: логируем и пропускаем событие дальше.
            log.exception("Ошибка в обработчике кнопки мыши %s", self.spec.raw)
        return user32.CallNextHookEx(None, n_code, w_param, l_param)

    def _run(self) -> None:
        self._thread_id = int(kernel32.GetCurrentThreadId())
        msg = wintypes.MSG()
        # Создаём очередь сообщений потока до регистрации.
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)

        try:
            if self.spec.kind == "keyboard":
                flags = self.spec.modifiers | MOD_NOREPEAT
                if not user32.RegisterHotKey(None, HOTKEY_ID, flags, self.spec.vk):
                    code = ctypes.get_last_error()
                    self._error = _format_register_error(self.spec, code)
                    self._ready.set()
                    return
            else:
                self._hook_proc = _MouseHookProc(self._mouse_proc)
                module = kernel32.GetModuleHandleW(None)
                self._hook = user32.SetWindowsHookExW(
                    WH_MOUSE_LL,
                    ctypes.cast(self._hook_proc, ctypes.c_void_p),
                    module,
                    0,
                )
                if not self._hook:
                    code = ctypes.get_last_error()
                    self._error = (
                        f"Не удалось установить перехват кнопки мыши {self.spec.raw!r} "
                        f"(код {code}). Попробуйте клавиатурное сочетание в config.json."
                    )
                    self._ready.set()
                    return
        except Exception as exc:  # noqa: BLE001
            self._error = f"Ошибка инициализации глобальной кнопки: {exc}"
            self._ready.set()
            return

        self._ready.set()
        try:
            while True:
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == WM_HOTKEY:
                    if msg.wParam == HOTKEY_ID:
                        self._on_action("toggle")
                    elif msg.wParam == CANCEL_ID:
                        self._on_action("cancel")
                elif msg.message == WM_APP_ENABLE_CANCEL:
                    if not self._cancel_enabled:
                        if user32.RegisterHotKey(None, CANCEL_ID, MOD_NOREPEAT, VK_ESCAPE):
                            self._cancel_enabled = True
                        else:
                            log.warning(
                                "Не удалось перехватить Esc для отмены (код %d); "
                                "отменить ввод можно повторной кнопкой до фиксации или из меню в трее.",
                                ctypes.get_last_error(),
                            )
                elif msg.message == WM_APP_DISABLE_CANCEL:
                    if self._cancel_enabled:
                        user32.UnregisterHotKey(None, CANCEL_ID)
                        self._cancel_enabled = False
        finally:
            if self._cancel_enabled:
                user32.UnregisterHotKey(None, CANCEL_ID)
                self._cancel_enabled = False
            if self.spec.kind == "keyboard":
                user32.UnregisterHotKey(None, HOTKEY_ID)
            if self._hook:
                user32.UnhookWindowsHookEx(self._hook)
                self._hook = None
