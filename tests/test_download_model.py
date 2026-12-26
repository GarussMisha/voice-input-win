"""Тесты загрузки моделей."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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


if __name__ == "__main__":
    unittest.main()
