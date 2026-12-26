"""Тесты аудио: ресемплер, выбор устройств, захват микрофона, прослушивание."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mic_test
from voice_input.audio import (
    AudioError,
    MicCapture,
    StreamingLinearResampler,
    choose_input_device,
    describe_input_device,
    is_auto_device,
    list_input_devices,
    resolve_input_device,
)


class ResamplerTests(unittest.TestCase):
    def test_48k_to_16k_length_and_signal(self) -> None:
        resampler = StreamingLinearResampler(48000, 16000)
        t = np.arange(4800, dtype=np.float32) / 48000.0
        signal = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        chunks = [signal[i:i + 700] for i in range(0, len(signal), 700)]
        out = np.concatenate([resampler.process(c) for c in chunks])
        self.assertLessEqual(len(out), 1605)
        self.assertGreaterEqual(len(out), 1595)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(float(np.max(np.abs(out))), 0.6)

    def test_identity_rate(self) -> None:
        resampler = StreamingLinearResampler(16000, 16000)
        x = np.linspace(-0.5, 0.5, 320, dtype=np.float32)
        np.testing.assert_allclose(resampler.process(x), x)



class InputDeviceInfoTests(unittest.TestCase):
    def test_default_device_info(self) -> None:
        fake = {"index": 1, "name": "Headset", "default_samplerate": 44100.0}
        with mock.patch("voice_input.audio.sd.query_devices", return_value=fake):
            self.assertEqual(describe_input_device(None), (1, "Headset", 44100))

    def test_list_input_devices_cleans_names(self) -> None:
        fake = [
            {
                "max_input_channels": 1,
                "name": " Mic\nArray ",
                "default_samplerate": 48000.0,
            },
            {
                "max_input_channels": 0,
                "name": "Output",
                "default_samplerate": 44100.0,
            },
        ]
        with mock.patch("voice_input.audio.sd.query_devices", return_value=fake):
            self.assertEqual(list_input_devices(), [(0, "Mic Array", 48000)])

    def test_choose_input_device_by_position(self) -> None:
        devices = [(1, "First", 16000), (9, "Second", 44100)]
        answers = iter(["", "abc", "3", "2"])
        output: list[str] = []
        with mock.patch("voice_input.audio.list_input_devices", return_value=devices):
            chosen = choose_input_device(
                input_fn=lambda _prompt: next(answers),
                print_fn=output.append,
            )
        self.assertEqual(chosen, 9)
        self.assertTrue(any("1) First" in line for line in output))
        self.assertTrue(any("2) Second" in line for line in output))
        self.assertTrue(any("Некорректный номер" in line for line in output))

    def test_choose_input_device_cancel(self) -> None:
        devices = [(1, "First", 16000)]
        output: list[str] = []

        def eof(_prompt: str) -> str:
            raise EOFError

        with mock.patch("voice_input.audio.list_input_devices", return_value=devices):
            chosen = choose_input_device(input_fn=eof, print_fn=output.append)
        self.assertIsNone(chosen)
        self.assertTrue(any("прерван" in line for line in output))

    def test_is_auto_device(self) -> None:
        self.assertTrue(is_auto_device(None))
        self.assertTrue(is_auto_device(""))
        self.assertTrue(is_auto_device("  "))
        self.assertTrue(is_auto_device("default"))
        self.assertTrue(is_auto_device("Default"))
        self.assertTrue(is_auto_device("AUTO"))
        self.assertTrue(is_auto_device(" auto "))
        self.assertFalse(is_auto_device(8))
        self.assertFalse(is_auto_device("Microphone Array"))
        self.assertFalse(is_auto_device("12"))

    def test_resolve_input_device_auto_values(self) -> None:
        # Авто-значения резолвятся в None (системное устройство по умолчанию)
        # без обращения к устройствам.
        for value in (None, "", "  ", "default", "Default", "auto", " AUTO "):
            with self.subTest(value=value):
                self.assertIsNone(resolve_input_device(value))



class MicCaptureTests(unittest.TestCase):
    class FakeStream:
        instances: list["MicCaptureTests.FakeStream"] = []
        fail_rates: set[int] = set()

        def __init__(
            self,
            device=None,
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=0,
            callback=None,
        ) -> None:
            self.device = device
            self.samplerate = samplerate
            self.blocksize = blocksize
            self.callback = callback
            self.started = False
            self.closed = False
            MicCaptureTests.FakeStream.instances.append(self)

        def start(self) -> None:
            if self.samplerate in MicCaptureTests.FakeStream.fail_rates:
                raise RuntimeError(f"unsupported rate {self.samplerate}")
            self.started = True

        def stop(self) -> None:
            self.started = False

        def close(self) -> None:
            self.closed = True

    def setUp(self) -> None:
        self.FakeStream.instances = []
        self.FakeStream.fail_rates = set()

    def test_requested_48k_is_resampled_even_when_open_succeeds(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 48000)
            self.assertIsNotNone(capture._resampler)
            stream = self.FakeStream.instances[0]
            self.assertEqual(stream.samplerate, 48000)
            self.assertEqual(stream.blocksize, 4800)
            self.assertTrue(stream.started)

            stream.callback(np.full((4800, 1), 0.25, dtype=np.float32), 4800, None, None)
            block = capture.queue.get_nowait()
            self.assertEqual(len(block), 1600)
            self.assertTrue(np.allclose(block, 0.25, atol=1e-5))

            capture.stop()
            self.assertIsNone(capture._resampler)
            self.assertIsNone(capture._stream)
            self.assertTrue(stream.closed)

    def test_requested_16k_has_no_resampler(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=16000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 16000)
            self.assertIsNone(capture._resampler)
            stream = self.FakeStream.instances[0]
            self.assertEqual(stream.blocksize, 1600)
            stream.callback(np.full((1600, 1), 0.5, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertEqual(len(block), 1600)
            self.assertTrue(np.allclose(block, 0.5))
            capture.stop()
            self.assertTrue(stream.closed)

    def test_input_gain_amplifies_and_clips(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream):
            capture = MicCapture(device=None, samplerate=16000, block_ms=100, gain=2.0)
            capture.start()
            stream = self.FakeStream.instances[0]
            stream.callback(np.full((1600, 1), 0.25, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, 0.5))
            # Усиленный сигнал громче 100 % ограничивается диапазоном [-1, 1].
            stream.callback(np.full((1600, 1), 0.8, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, 1.0))
            stream.callback(np.full((1600, 1), -0.9, dtype=np.float32), 1600, None, None)
            block = capture.queue.get_nowait()
            self.assertTrue(np.allclose(block, -1.0))
            capture.stop()

    def test_fallback_to_native_rate_uses_resampler(self) -> None:
        self.FakeStream.fail_rates = {48000}
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 44100.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            capture.start()
            self.assertEqual(capture.capture_rate, 44100)
            self.assertIsNotNone(capture._resampler)
            self.assertEqual(len(self.FakeStream.instances), 2)
            first, second = self.FakeStream.instances
            self.assertEqual(first.samplerate, 48000)
            self.assertTrue(first.closed)
            self.assertEqual(second.samplerate, 44100)
            self.assertTrue(second.started)
            self.assertEqual(second.blocksize, 4410)

            second.callback(np.ones((4410, 1), dtype=np.float32), 4410, None, None)
            block = capture.queue.get_nowait()
            self.assertGreaterEqual(len(block), 1590)
            self.assertLessEqual(len(block), 1610)
            self.assertTrue(np.isfinite(block).all())
            self.assertLessEqual(float(np.max(np.abs(block))), 1.1)
            capture.stop()
            self.assertTrue(second.closed)

    def test_same_native_rate_failure_is_reported_once(self) -> None:
        self.FakeStream.fail_rates = {48000}
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 48000.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ):
            capture = MicCapture(device=None, samplerate=48000, block_ms=100)
            with self.assertRaises(AudioError) as ctx:
                capture.start()
            self.assertIsNone(capture._stream)
            self.assertIsNone(capture._resampler)
            self.assertEqual(len(self.FakeStream.instances), 1)
            self.assertTrue(self.FakeStream.instances[0].closed)
            self.assertEqual(str(ctx.exception).count("Попытка на 48000"), 1)

    def test_auto_device_refreshes_portaudio(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.refresh_portaudio"
        ) as mock_refresh:
            capture = MicCapture(device="default", samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_called_once()
            self.assertEqual(len(self.FakeStream.instances), 1)
            self.assertIsNone(self.FakeStream.instances[0].device)
            capture.stop()

    def test_none_device_does_not_refresh_portaudio(self) -> None:
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.refresh_portaudio"
        ) as mock_refresh:
            capture = MicCapture(device=None, samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_not_called()
            capture.stop()

    def test_explicit_device_does_not_refresh_portaudio(self) -> None:
        fake_info = {
            "max_input_channels": 1,
            "name": "Mic",
            "default_samplerate": 16000.0,
        }
        with mock.patch("voice_input.audio.sd.InputStream", self.FakeStream), mock.patch(
            "voice_input.audio.sd.query_devices", return_value=fake_info
        ), mock.patch("voice_input.audio.refresh_portaudio") as mock_refresh:
            capture = MicCapture(device=8, samplerate=16000, block_ms=100)
            capture.start()
            mock_refresh.assert_not_called()
            self.assertEqual(self.FakeStream.instances[0].device, 8)
            capture.stop()



class MicTestPlaybackTests(unittest.TestCase):
    def test_prepare_playback_identity(self) -> None:
        audio = np.linspace(-0.5, 0.5, 800, dtype=np.float32)
        result = mic_test.prepare_playback(audio, 16000, 16000)
        self.assertIs(result, audio)

    def test_prepare_playback_resamples(self) -> None:
        t = np.arange(8000, dtype=np.float32) / 8000.0
        audio = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        result = mic_test.prepare_playback(audio, 8000, 16000)
        self.assertGreaterEqual(len(result), 15990)
        self.assertLessEqual(len(result), 16000)
        self.assertTrue(np.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
