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
    """Фейковый backend с вставкой через буфер обмена."""

    def __init__(self) -> None:
        super().__init__()
        self.paste_error: BaseException | None = None

    def paste_text(self, text: str) -> None:
        if self.paste_error is not None:
            error = self.paste_error
            self.paste_error = None
            raise error
        self.calls.append(("paste", text))
        self.text += text
