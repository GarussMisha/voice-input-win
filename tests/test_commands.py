"""Тесты голосовых команд пунктуации и удаления."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_input.commands import apply_voice_commands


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


if __name__ == "__main__":
    unittest.main()
