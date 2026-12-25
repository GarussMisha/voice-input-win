"""Фоновый процесс рефайнера GigaAM-v4 (запускается из .venv-refiner).

Протокол по stdin/stdout (бинарный, little-endian):
  запрос:  uint32 count (0 = выход), затем count * float32 PCM 16 кГц моно;
  ответ:   JSON-строка UTF-8: {"ok": true, "text": "..."} или
           {"ok": false, "error": "..."}.
При старте отправляется {"ready": true} или {"ready": false, "error": "..."}.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys

# Библиотеки (onnxruntime, onnx_asr и т. п.) не должны писать в stdout:
# там бинарный протокол. Весь их вывод уходит в stderr (его читает родитель).
_PROTOCOL_OUT = sys.stdout.buffer
sys.stdout = sys.stderr


def _write(payload: dict) -> None:
    _PROTOCOL_OUT.write(
        (json.dumps(payload, ensure_ascii=True) + "\n").encode("utf-8")
    )
    _PROTOCOL_OUT.flush()


def _read_exact(stream, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Фоновый рефайнер GigaAM-v4")
    parser.add_argument("--model-dir", required=True, help="папка с ONNX-моделью GigaAM-v4")
    args = parser.parse_args(argv)

    try:
        import numpy as np
        import onnx_asr

        model = onnx_asr.load_model(
            "gigaam-v4-e2e-rnnt",
            path=args.model_dir,
            quantization="int8",
        )
    except Exception as exc:  # noqa: BLE001
        _write({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    _write({"ready": True})
    stdin = sys.stdin.buffer
    while True:
        header = _read_exact(stdin, 4)
        if header is None:
            break
        (count,) = struct.unpack("<I", header)
        if count == 0:
            break
        raw = _read_exact(stdin, count * 4)
        if raw is None:
            break
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        try:
            result = model.recognize(samples, sample_rate=16000)
            _write({"ok": True, "text": str(result).strip()})
        except Exception as exc:  # noqa: BLE001
            _write({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
