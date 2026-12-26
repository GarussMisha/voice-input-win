"""Тесты обрезки файла лога."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
