"""Тесты протокола клиента GigaAM-рефайнера."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class RefinerProtocolTests(unittest.TestCase):
    def test_worker_protocol_and_restart(self) -> None:
        from voice_input import refiner as refiner_module
        from voice_input.refiner import GigaAMRefiner

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            worker = tmp_path / "fake_worker.py"
            worker.write_text(
                "import json, struct, sys\n"
                "out = sys.stdout.buffer\n"
                "def send(obj):\n"
                "    out.write((json.dumps(obj) + '\\n').encode('utf-8'))\n"
                "    out.flush()\n"
                "send({'ready': True})\n"
                "data = sys.stdin.buffer\n"
                "while True:\n"
                "    header = data.read(4)\n"
                "    if len(header) < 4:\n"
                "        break\n"
                "    count = struct.unpack('<I', header)[0]\n"
                "    if count == 0:\n"
                "        break\n"
                "    raw = data.read(count * 4)\n"
                "    if len(raw) < count * 4:\n"
                "        break\n"
                "    send({'ok': True, 'text': 'samples=' + str(count)})\n",
                encoding="utf-8",
            )
            with mock.patch.object(refiner_module, "WORKER_SCRIPT", worker):
                client = GigaAMRefiner(model_dir, worker_python=Path(sys.executable))
                try:
                    client.start(timeout=10.0)
                    self.assertEqual(
                        client.refine(np.zeros(1600, dtype=np.float32)),
                        "samples=1600",
                    )
                    client.close()
                    # После закрытия клиент поднимает процесс заново.
                    self.assertEqual(
                        client.refine(np.zeros(800, dtype=np.float32)),
                        "samples=800",
                    )
                finally:
                    client.close()

    def test_cancel_and_close_interrupt_waiting_request(self) -> None:
        from voice_input import refiner as refiner_module
        from voice_input.refiner import GigaAMRefiner, RefinerError

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            worker = tmp_path / "sleeping_worker.py"
            worker.write_text(
                "import json, struct, sys, time\n"
                "out = sys.stdout.buffer\n"
                "def send(obj):\n"
                "    out.write((json.dumps(obj) + '\\n').encode('utf-8'))\n"
                "    out.flush()\n"
                "send({'ready': True})\n"
                "data = sys.stdin.buffer\n"
                "while True:\n"
                "    header = data.read(4)\n"
                "    if len(header) < 4:\n"
                "        break\n"
                "    count = struct.unpack('<I', header)[0]\n"
                "    if count == 0:\n"
                "        break\n"
                "    raw = data.read(count * 4)\n"
                "    if len(raw) < count * 4:\n"
                "        break\n"
                "    time.sleep(30)\n"
                "    send({'ok': True, 'text': 'late'})\n",
                encoding="utf-8",
            )
            with mock.patch.object(refiner_module, "WORKER_SCRIPT", worker):
                client = GigaAMRefiner(model_dir, worker_python=Path(sys.executable))

                def start_refine(cancel_event: threading.Event | None) -> tuple[threading.Thread, list[BaseException]]:
                    errors: list[BaseException] = []

                    def target() -> None:
                        try:
                            client.refine(np.zeros(800, dtype=np.float32), cancel_event=cancel_event)
                        except BaseException as exc:  # noqa: BLE001
                            errors.append(exc)

                    thread = threading.Thread(target=target, daemon=True)
                    thread.start()
                    return thread, errors

                try:
                    client.start(timeout=10.0)
                    cancel = threading.Event()
                    thread, errors = start_refine(cancel)
                    time.sleep(0.15)
                    started = time.monotonic()
                    cancel.set()
                    thread.join(timeout=2.0)
                    cancel_elapsed = time.monotonic() - started
                    self.assertFalse(thread.is_alive())
                    self.assertLess(cancel_elapsed, 1.5)
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], RefinerError)
                    self.assertIn("отменено", str(errors[0]).lower())

                    # Закрытие во время ожидания ответа не должно ждать 60 секунд.
                    thread, errors = start_refine(None)
                    time.sleep(0.15)
                    started = time.monotonic()
                    client.close()
                    close_elapsed = time.monotonic() - started
                    thread.join(timeout=2.0)
                    self.assertFalse(thread.is_alive())
                    self.assertLess(close_elapsed, 1.5)
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], RefinerError)
                    self.assertIn("закрывается", str(errors[0]).lower())
                finally:
                    client.close()

    def test_start_error_when_python_missing(self) -> None:
        from voice_input.refiner import GigaAMRefiner, RefinerError

        with tempfile.TemporaryDirectory() as tmp:
            client = GigaAMRefiner(Path(tmp), worker_python=Path(tmp) / "no-python.exe")
            with self.assertRaises(RefinerError):
                client.start(timeout=1.0)
            client.close()


if __name__ == "__main__":
    unittest.main()
