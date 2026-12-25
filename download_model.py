"""Скачивание моделей голосового ввода: Zipformer small ru (черновик) и GigaAM-v4 (финал).

Запуск:
    .venv\\Scripts\\python.exe download_model.py               # скачать всё, чего ещё нет
    .venv\\Scripts\\python.exe download_model.py --check       # только проверить наличие
    .venv\\Scripts\\python.exe download_model.py --force       # перекачать модели
    .venv\\Scripts\\python.exe download_model.py --skip-refiner  # только Zipformer
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from voice_input.config import BASE_DIR, DEFAULTS
from voice_input.recognizer import resolve_model_dir

# Zipformer small ru (int8, потоковый черновик), Hugging Face csukuangfj.
MODEL_NAME = "sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16"
MODEL_BASE_URL = f"https://huggingface.co/csukuangfj/{MODEL_NAME}/resolve/main/"
MODEL_FILES: dict[str, int] = {
    "encoder.int8.onnx": 26_214_060,
    "decoder.onnx": 2_093_080,
    "joiner.int8.onnx": 259_417,
    "tokens.txt": 6_388,
}
DEFAULT_MODEL_DIR = BASE_DIR / DEFAULTS["model_dir"]

# GigaAM-v4 e2e RNN-T int8 (ONNX, HF: istupakov/gigaam-v4-onnx) — второй проход.
GIGAAM_MODEL_NAME = "gigaam-v4-e2e-rnnt-int8"
GIGAAM_BASE_URL = "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main/"
GIGAAM_FILES: dict[str, int] = {
    "config.json": 259,
    "v4_rnnt_e2e_decoder.int8.onnx": 2_156_695,
    "v4_rnnt_e2e_joint.int8.onnx": 704_031,
    "v4_rnnt_e2e_vocab.txt": 9_982,
    "v4_rnnt_encoder.int8.onnx": 249_687_548,
}
DEFAULT_GIGAAM_DIR = BASE_DIR / DEFAULTS["refiner_model_dir"]
DOWNLOAD_TIMEOUT_SEC = 60.0


def model_is_ready(model_dir: Path) -> bool:
    try:
        resolve_model_dir(model_dir)
        return all(
            (model_dir / name).is_file() and (model_dir / name).stat().st_size == size
            for name, size in MODEL_FILES.items()
        )
    except (FileNotFoundError, OSError):
        return False


def gigaam_model_is_ready(model_dir: Path) -> bool:
    try:
        return all(
            (model_dir / name).is_file() and (model_dir / name).stat().st_size == size
            for name, size in GIGAAM_FILES.items()
        )
    except OSError:
        return False


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    force: bool = False,
) -> Path:
    """Скачивает один файл (с прогрессом и проверкой размера), если его ещё нет."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest.exists()
        and not force
        and (expected_size is None or dest.stat().st_size == expected_size)
    ):
        return dest
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"Скачивание {url}")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "voice-input/1.0"})
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SEC) as response, open(
            tmp, "wb"
        ) as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            last_bucket = -1
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0 and sys.stdout is not None:
                    bucket = int(done * 100 / total) // 5
                    if bucket != last_bucket:
                        last_bucket = bucket
                        sys.stdout.write(
                            f"\rЗагрузка: {int(done * 100 / total):3d}% "
                            f"({done / 1048576:.1f} / {total / 1048576:.1f} МБ)"
                        )
                        sys.stdout.flush()
            if sys.stdout is not None and total > 0:
                sys.stdout.write("\n")
                sys.stdout.flush()
        actual_size = tmp.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            raise RuntimeError(
                f"размер {dest.name} ({actual_size} Б) не совпадает с ожидаемым ({expected_size} Б)"
            )
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def ensure_model(
    model_dir: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Скачивает файлы потокового Zipformer с Hugging Face, если их ещё нет."""
    target = (model_dir or DEFAULT_MODEL_DIR).resolve()
    target.mkdir(parents=True, exist_ok=True)
    for name, size in MODEL_FILES.items():
        download_file(
            MODEL_BASE_URL + name,
            target / name,
            expected_size=size,
            force=force,
        )
    if not model_is_ready(target):
        missing = [
            name
            for name, size in MODEL_FILES.items()
            if not (target / name).is_file() or (target / name).stat().st_size != size
        ]
        raise RuntimeError(f"неполная модель Zipformer в {target}: {', '.join(missing)}")
    return resolve_model_dir(target)


def ensure_gigaam_model(
    model_dir: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Скачивает файлы GigaAM-v4 int8 с Hugging Face, если их ещё нет."""
    target = (model_dir or DEFAULT_GIGAAM_DIR).resolve()
    target.mkdir(parents=True, exist_ok=True)
    for name, size in GIGAAM_FILES.items():
        download_file(
            GIGAAM_BASE_URL + name,
            target / name,
            expected_size=size,
            force=force,
        )
    if not gigaam_model_is_ready(target):
        missing = [
            name
            for name, size in GIGAAM_FILES.items()
            if not (target / name).is_file() or (target / name).stat().st_size != size
        ]
        raise RuntimeError(f"неполная модель GigaAM-v4 в {target}: {', '.join(missing)}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Скачать модели голосового ввода (Zipformer small ru и GigaAM-v4)"
    )
    parser.add_argument("--model-dir", help="куда скачать Zipformer (по умолчанию models/<имя>)")
    parser.add_argument("--refiner-dir", help="куда скачать GigaAM-v4 (по умолчанию models/gigaam-v4-e2e-rnnt-int8)")
    parser.add_argument("--skip-refiner", action="store_true", help="не скачивать GigaAM-v4 (только Zipformer)")
    parser.add_argument("--check", action="store_true", help="только проверить, что модели на месте")
    parser.add_argument("--force", action="store_true", help="перекачать файлы моделей")
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_MODEL_DIR
    refiner_dir = Path(args.refiner_dir) if args.refiner_dir else DEFAULT_GIGAAM_DIR

    if args.check:
        ok = True
        if model_is_ready(model_dir):
            print(f"Zipformer на месте: {model_dir.resolve()}")
        else:
            print(f"Zipformer не найдена или неполная: {model_dir}. Запустите download_model.py")
            ok = False
        if not args.skip_refiner:
            if gigaam_model_is_ready(refiner_dir):
                print(f"GigaAM-v4 на месте: {refiner_dir.resolve()}")
            else:
                print(f"GigaAM-v4 не найдена: {refiner_dir}. Запустите download_model.py")
                ok = False
        return 0 if ok else 1

    try:
        path = ensure_model(model_dir, force=args.force)
        refiner_path = None
        if not args.skip_refiner:
            refiner_path = ensure_gigaam_model(refiner_dir, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"Ошибка подготовки модели: {exc}", file=sys.stderr)
        return 1

    print(f"Готово. Zipformer: {path}")
    if refiner_path is not None:
        print(f"GigaAM-v4: {refiner_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
