"""Общие фейковые backend-объекты для тестов вставки текста."""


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
        self.last_select_tail: str | None = None

    def select_left(self, count: int, tail: str | None = None) -> None:
        self.calls.append(("select", count))
        self.last_select_tail = tail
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

