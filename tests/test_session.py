"""Тесты сессии диктовки: голосовые команды и рефайнер."""

from __future__ import annotations

import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class DecodeSessionCommandsTests(unittest.TestCase):
    @staticmethod
    def _run(text: str, *, enabled: bool = True, refiner=None) -> list[tuple[str, int, str]]:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return text

        events: list[tuple[str, int, str]] = []
        cfg = Config(
            model_dir=Path("."),
            tail_padding_sec=0.0,
            max_duration_sec=30.0,
            voice_commands_enabled=enabled,
        )
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, value: events.append((kind, sid, value)),
            capture_factory=FakeMic,
            refiner=refiner,
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)
        return events

    def test_partial_and_final_have_commands_applied(self) -> None:
        events = self._run("привет поставить точку")
        partials = [text for kind, _, text in events if kind == "partial"]
        self.assertIn("привет.", partials)
        self.assertEqual([text for kind, _, text in events if kind == "final"], ["привет."])

    def test_refiner_result_also_gets_commands(self) -> None:
        class FakeRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                return "уточнённый текст поставить точку"

        events = self._run("черновик", refiner=FakeRefiner())
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["уточнённый текст."],
        )

    def test_delete_command_applies_to_partial_and_final(self) -> None:
        events = self._run("привет мир удалить одно слово")
        partials = [text for kind, _, text in events if kind == "partial"]
        self.assertIn("привет", partials)
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["привет"],
        )

    def test_commands_can_be_disabled(self) -> None:
        events = self._run("привет поставить точку", enabled=False)
        self.assertEqual(
            [text for kind, _, text in events if kind == "final"],
            ["привет поставить точку"],
        )

    def test_session_capture_is_always_fixed_to_16k(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        with mock.patch("voice_input.session.MicCapture") as mic_cls:
            cfg = Config(model_dir=Path("."), input_device=3, input_gain=2.0)
            session = DecodeSession(mock.Mock(), cfg, emit=lambda *args: None)
            session._capture_factory()
        mic_cls.assert_called_once_with(
            device=3, samplerate=16000, block_ms=100, gain=2.0
        )



class DecodeSessionRefinerTests(unittest.TestCase):
    def test_refiner_gets_only_real_audio_and_replaces_final(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()
                self.started = False
                self.stopped = False

            def start(self) -> None:
                self.started = True
                self.queue.put(np.full(1600, 0.25, dtype=np.float32))
                self.queue.put(np.full(1600, -0.25, dtype=np.float32))

            def stop(self) -> None:
                self.stopped = True

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик Zipformer"

        class FakeRefiner:
            def __init__(self) -> None:
                self.received: np.ndarray | None = None

            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                self.received = np.asarray(samples).copy()
                return "уточнённый GigaAM"

        mic = FakeMic()
        refiner = FakeRefiner()
        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.8, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=lambda: mic,
            refiner=refiner,
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)

        self.assertFalse(session._thread.is_alive())
        self.assertEqual([t for k, _, t in events if k == "final"], ["уточнённый GigaAM"])
        self.assertIsNotNone(refiner.received)
        assert refiner.received is not None
        # Только два реальных блока по 1600 сэмплов; хвостовая тишина не попала.
        self.assertEqual(len(refiner.received), 3200)
        self.assertTrue(np.allclose(refiner.received[:1600], 0.25))
        self.assertTrue(np.allclose(refiner.received[1600:], -0.25))

    def test_refiner_error_falls_back_to_zipformer(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик Zipformer"

        class BrokenRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                raise RuntimeError("boom")

        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.0, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=FakeMic,
            refiner=BrokenRefiner(),
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.01)
        session.request_stop()
        session.join(timeout=3.0)
        self.assertEqual([t for k, _, t in events if k == "final"], ["черновик Zipformer"])

    def test_cancel_during_refine_emits_canceled(self) -> None:
        from voice_input.config import Config
        from voice_input.session import DecodeSession

        class FakeMic:
            def __init__(self) -> None:
                self.queue: queue.Queue[np.ndarray] = queue.Queue()

            def start(self) -> None:
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))
                self.queue.put(np.full(1600, 0.1, dtype=np.float32))

            def stop(self) -> None:
                pass

        class FakeRecognizer:
            def create_stream(self, language=None):
                return {}

            def accept(self, stream, block) -> None:
                pass

            def decode_ready(self, stream) -> None:
                pass

            def finish(self, stream) -> None:
                pass

            def text(self, stream) -> str:
                return "черновик"

        entered = threading.Event()
        seen: list[object] = []

        class BlockingRefiner:
            def refine(self, samples: np.ndarray, cancel_event=None) -> str:
                seen.append(len(samples))
                entered.set()
                assert cancel_event is not None
                seen.append(cancel_event.wait(2.0))
                if cancel_event.is_set():
                    raise RuntimeError("отменено")
                return "не должно"

        events: list[tuple[str, int, str]] = []
        cfg = Config(model_dir=Path("."), tail_padding_sec=0.0, max_duration_sec=30.0)
        session = DecodeSession(
            FakeRecognizer(),
            cfg,
            emit=lambda kind, sid, text: events.append((kind, sid, text)),
            capture_factory=FakeMic,
            refiner=BlockingRefiner(),
        )
        session.start()
        deadline = time.monotonic() + 3.0
        while (
            not any(kind == "partial" for kind, _, _ in events)
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        session.request_stop()
        self.assertTrue(entered.wait(2.0))
        session.request_cancel()
        session.join(timeout=2.0)

        self.assertFalse(session._thread.is_alive())
        kinds = [kind for kind, _, _ in events]
        self.assertIn("canceled", kinds)
        self.assertNotIn("final", kinds)
        self.assertNotIn("error", kinds)
        self.assertEqual(seen[0], 3200)
        self.assertEqual(seen[1], True)


if __name__ == "__main__":
    unittest.main()
