"""Проверка микрофонов: записать короткий фрагмент и воспроизвести его.

Запуск:
    .venv\\Scripts\\python.exe mic_test.py
    .venv\\Scripts\\python.exe mic_test.py --list
    .venv\\Scripts\\python.exe mic_test.py --device 18
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import sounddevice as sd

from voice_input.audio import StreamingLinearResampler, list_input_devices


def record_until_enter(device_index: int, rate: int) -> np.ndarray:
    """Пишет с микрофона, пока пользователь не нажмёт Enter."""
    blocks: list[np.ndarray] = []
    warned = False

    def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
        nonlocal warned
        if status and not warned:
            warned = True
            print(f"\n  Статус аудиопотока: {status}", file=sys.stderr)
        blocks.append(indata[:, 0].copy())

    print("Говорите в микрофон, затем нажмите Enter для остановки...")
    with sd.InputStream(
        device=device_index,
        samplerate=rate,
        channels=1,
        dtype="float32",
        callback=callback,
    ):
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass

    if not blocks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(blocks).astype(np.float32, copy=False)


def prepare_playback(audio: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Приводит запись к частоте устройства воспроизведения."""
    if in_rate == out_rate:
        return audio
    resampler = StreamingLinearResampler(in_rate, out_rate)
    return resampler.process(audio)


def play_audio(audio: np.ndarray, rate: int) -> None:
    """Воспроизводит запись через устройство вывода по умолчанию."""
    out_info = sd.query_devices(kind="output")
    out_rate = int(round(float(out_info["default_samplerate"])))
    playback = prepare_playback(audio, rate, out_rate)
    if len(playback) == 0:
        return
    sd.play(playback, samplerate=out_rate, blocking=True)


def print_devices(devices: list[tuple[int, str, int]]) -> None:
    print("Доступные микрофоны:")
    for pos, (index, name, rate) in enumerate(devices, 1):
        print(f"  {pos}) {name} ({rate} Гц, индекс {index})")


def test_device(device_index: int, rate: int, name: str) -> bool:
    print(f"Проверяю: {name} (индекс {device_index}, {rate} Гц).")
    try:
        audio = record_until_enter(device_index, rate)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось записать с микрофона: {exc}")
        return False
    if len(audio) == 0:
        print("Запись пустая — ничего не записано.")
        return False
    peak = float(np.max(np.abs(audio)))
    print(f"Записано {len(audio) / rate:.1f} с, пик {peak:.3f}, воспроизвожу...")
    if peak < 1e-4:
        print("Сигнал почти нулевой (тишина): проверьте выбранный микрофон и уровень записи.")
        return False
    try:
        play_audio(audio, rate)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось воспроизвести запись: {exc}")
        return False
    print("Готово.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка микрофонов: запись и прослушивание")
    parser.add_argument("--list", action="store_true", help="показать устройства ввода и выйти")
    parser.add_argument(
        "--device",
        type=int,
        metavar="ИНДЕКС",
        help="сразу проверить устройство с указанным индексом (из --list) и выйти",
    )
    args = parser.parse_args(argv)

    try:
        devices = list_input_devices()
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось получить список микрофонов: {exc}")
        return 1
    if not devices:
        print("Устройства ввода не найдены.")
        return 1

    if args.list:
        for index, name, rate in devices:
            print(f"  {index}: {name} ({rate} Гц)")
        return 0

    if args.device is not None:
        found = next((d for d in devices if d[0] == args.device), None)
        if found is None:
            print(f"Устройство с индексом {args.device} не найдено. Список: mic_test.py --list")
            return 2
        try:
            return 0 if test_device(found[0], found[2], found[1]) else 1
        except KeyboardInterrupt:
            print("\nВыход.")
            return 0

    while True:
        print()
        print_devices(devices)
        try:
            answer = input(
                f"Выберите номер микрофона (1-{len(devices)}) или q для выхода: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if answer.lower() in ("q", "quit", "exit", "й"):
            return 0
        if not answer.isdigit() or not 1 <= int(answer) <= len(devices):
            print("Некорректный номер.")
            continue
        index, name, rate = devices[int(answer) - 1]
        try:
            test_device(index, rate, name)
        except KeyboardInterrupt:
            print("\nВыход.")
            return 0


if __name__ == "__main__":
    sys.exit(main())
