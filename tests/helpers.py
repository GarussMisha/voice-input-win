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
