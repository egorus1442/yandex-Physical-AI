"""Полная серия из пяти запусков Практики 2 и экспорт данных TensorBoard."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

DEFAULTS = dict(box_target=8.0, gripper_box=4.0, no_floor_collision=0.25,
                robot_target_qpos=0.3)
EXPERIMENTS = {
    "baseline": (1001, {}),
    "max_iters_500": (500, {}),
    "box_target_strong": (1001, {"box_target": 40.0}),
    "qpos_strong": (1001, {"robot_target_qpos": 30.0}),
    "no_gripper_reward": (1001, {"gripper_box": 0.0}),
}
RESULTS = Path("results")
SOURCE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_curve(folder, iterations):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    events.Reload()
    points = events.Scalars("Train/mean_reward")
    steps = [e.step for e in points]
    if steps != list(range(steps[0], iterations)) or not all(math.isfinite(e.value) for e in points):
        raise ValueError(f"{folder}: неполная или неоднозначная кривая обучения")
    components = {
        key: {e.step: e.value for e in events.Scalars("Episode/" + key)}
        for key in DEFAULTS
    }
    return [dict(iteration=e.step, mean_reward=e.value,
                 **{key: values[e.step] for key, values in components.items()})
            for e in points]


def validate(name, run, evaluation):
    iterations, overrides = EXPERIMENTS[name]
    if (run["name"] != name or run["iterations"] != iterations or
            run["scales"] != {**DEFAULTS, **overrides} or run["seed"] != 1
            or run["resume"] or run["learning_rate"] != 0.001 or not run["seconds"] > 0):
        raise ValueError(f"{name}: конфигурация не соответствует плану")
    episodes = evaluation["episodes"]
    if (evaluation["checkpoint"] != f"model_{iterations - 1}.pt" or
            [e["seed"] for e in episodes] != list(range(42, 52)) or
            evaluation["noise"] != 0 or evaluation["cube_x"] is not None or
            evaluation["cube_y"] is not None):
        raise ValueError(f"{name}: проверьте чекпоинт и параметры инференса")
    for e in episodes:
        d = e["distance_m"]
        if not (math.isfinite(d) and d >= 0 and e["success"] == (d < 0.05)):
            raise ValueError(f"{name}: неверное расстояние или признак успеха")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(through=None):
    curves, episodes, summary = [], [], []
    for name, (iterations, _) in EXPERIMENTS.items():
        folder = Path("logs") / name
        run = read_json(folder / "training.json")
        evaluation = read_json(folder / "episodes.json")
        validate(name, run, evaluation)
        series = read_curve(folder, iterations)
        curves.extend(dict(experiment=name, **point) for point in series)
        rows = evaluation["episodes"]
        episodes.extend(dict(experiment=name, **e) for e in rows)
        sr = sum(e["success"] for e in rows)
        reward = series[-1]["mean_reward"]
        if not summary:
            ref_sr, ref_reward = sr, reward
            setup = (run["device"], run["num_envs"])
        if (run["device"], run["num_envs"]) != setup:
            raise ValueError("Разные устройства или число сред")
        summary.append(dict(experiment=name, device=run["device"], num_envs=run["num_envs"],
                            iterations=iterations, **run["scales"], seconds=round(run["seconds"], 2),
                            mean_reward=round(reward, 4), successes=sr,
                            delta_reward=round(reward - ref_reward, 4), delta_sr_pp=10 * (sr - ref_sr),
                            reached=sum(e["reached"] for e in rows),
                            grasped=sum(e["grasped"] for e in rows)))
        if name == through:
            break
    RESULTS.mkdir(exist_ok=True)
    save_csv(RESULTS / "summary.csv", summary)
    save_csv(RESULTS / "episodes.csv", episodes)
    save_csv(RESULTS / "curves.csv", curves)
    if len(summary) == len(EXPERIMENTS):
        from plot import plot_results
        plot_results(RESULTS)
    return summary


def run(device, num_envs=None, through=None):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(".cache/jax").resolve()))
    for name, (iterations, _) in EXPERIMENTS.items():
        folder = Path("logs") / name
        if not (folder / "training.json").exists():
            if folder.exists() and any(folder.iterdir()):
                raise RuntimeError(f"В {folder} незавершённое обучение. Переместите папку перед перезапуском.")
            args = ["--max_iters", str(iterations)] if iterations != 1001 else []
            if num_envs is not None:
                args.extend(["--num_envs", str(num_envs)])
            subprocess.run([sys.executable, str(SOURCE / "train.py"), "--exp_name", name,
                            "--device", device, *args], check=True)
        trained = read_json(folder / "training.json")
        if trained["device"] != device or (num_envs is not None and trained["num_envs"] != num_envs):
            raise RuntimeError(f"{folder}: другое устройство или количество сред")
        checkpoint = folder / f"model_{iterations - 1}.pt"
        if not (folder / "episodes.json").exists():
            subprocess.run([sys.executable, str(SOURCE / "inference.py"), "--device", device,
                            "--checkpoint", str(checkpoint), "--episodes", "10",
                            "--headless"], check=True)
        if name == through:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--through", choices=list(EXPERIMENTS),
                        help="Выполнить серию до указанного опыта включительно")
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs должно быть положительным")
    args.work_dir.mkdir(exist_ok=True, parents=True)
    os.chdir(args.work_dir)
    if not args.export_only:
        run(args.device, args.num_envs, args.through)
    for row in export(args.through):
        print(f"{row['experiment']}: mean_reward = {row['mean_reward']:.2f}, SR = {row['successes']}/10")
