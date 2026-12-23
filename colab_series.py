"""Запуск с кратким выводом и архивом после каждой модели в Colab."""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from experiments import EXPERIMENTS, SOURCE, read_curve, read_json, validate


def restore(archive, folder, num_envs):
    """Восстанавливает измерения завершённых запусков на новой машине."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "logs").exists():
        raise FileExistsError("В этой серии уже есть logs. Продолжите без --restore.")
    with TemporaryDirectory(dir=folder) as temp, ZipFile(archive) as source:
        for item in source.infolist():
            path = Path(item.filename)
            if len(path.parts) != 3 or path.parts[0] != "logs" or path.parts[1] not in EXPERIMENTS:
                continue
            if path.name not in {"training.json", "episodes.json", "config.json", "trajectory.npz"} \
                    and not path.name.startswith("events.out.tfevents."):
                continue
            source.extract(item, temp)
        logs = Path(temp) / "logs"
        if not (logs / "baseline").is_dir():
            raise ValueError("В архиве отсутствует baseline")
        for run in logs.iterdir():
            meta = read_json(run / "training.json")
            if meta["num_envs"] != num_envs or meta["device"] != "cuda:0":
                raise ValueError("Архив содержит другое число сред или устройство")
            validate(run.name, meta, read_json(run / "episodes.json"))
            read_curve(run, meta["iterations"])
            if not (run / "trajectory.npz").is_file():
                raise ValueError(f"{run.name}: отсутствует траектория")
        logs.rename(folder / "logs")


def bundle(folder):
    """Только результаты и данные для проверки. Чекпоинты остаются рядом."""
    archive = folder / "panda_gpu.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as out:
        for path in (folder / "results").iterdir():
            if path.is_file():
                out.write(path, path.relative_to(folder))
        for name in EXPERIMENTS:
            log_dir = folder / "logs" / name
            if not (log_dir / "episodes.json").exists():
                continue
            for pattern in ["*.json", "events.out.tfevents.*", "trajectory.npz"]:
                for path in log_dir.glob(pattern):
                    out.write(path, path.relative_to(folder))
    archive.with_suffix(".tmp").replace(archive)


def run_series(folder, num_envs, through=None, *, next_only=False):
    folder = folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    names = list(EXPERIMENTS)
    if through:
        names = names[:names.index(through) + 1]
    # experiments.py всё равно проверяет предыдущие опыты и обновляет общие CSV.
    # Не заменяем полный архив промежуточной сводкой из одной строки.
    for name in names:
        if name != names[-1] and (folder / "logs" / name / "episodes.json").is_file():
            continue
        print(f"\n{name} · {num_envs} сред", flush=True)
        cmd = [sys.executable, str(SOURCE / "experiments.py"), "--work-dir", str(folder),
               "--device", "cuda:0", "--num-envs", str(num_envs), "--through", name]
        with (folder / f"{name}.txt").open("a") as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"}) as proc:
                for line in proc.stdout:
                    log.write(line)
                    match = re.search(r"Learning iteration (\d+)/(\d+)", line)
                    if match and int(match[1]) % 50 == 0:
                        print(f"Итерация {match[1]} из {match[2]}", flush=True)
                        log.flush()
            if proc.returncode:
                tail = (folder / f"{name}.txt").read_text().splitlines()[-35:]
                raise RuntimeError("\n".join(tail))
        with (folder / "results/summary.csv").open() as file:
            row = list(csv.DictReader(file))[-1]
        print(f"{name} · mean_reward {row['mean_reward']} · SR {row['successes']}/10", flush=True)
        bundle(folder)
        if name == through or (next_only and name != names[-1]):
            return

    if subprocess.run([sys.executable, str(SOURCE / "frames.py")], cwd=folder).returncode:
        print("Без кадров MuJoCo. Все измерения сохранены.")
    bundle(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=4096)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--through", choices=list(EXPERIMENTS))
    limit.add_argument("--next-only", action="store_true",
                       help="Остановиться после первого незавершённого опыта")
    parser.add_argument("--root", type=Path, default=Path("/content"))
    parser.add_argument("--restore", type=Path, help="Архив с предыдущей машины Colab")
    args = parser.parse_args()
    output = args.root / f"panda_gpu_{args.num_envs}"
    if args.restore:
        restore(args.restore, output, args.num_envs)
    run_series(output, args.num_envs, args.through, next_only=args.next_only)
