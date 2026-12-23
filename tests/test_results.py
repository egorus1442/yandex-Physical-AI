"""Сверка опубликованных данных без доступа к тяжёлым чекпоинтам."""

from csv import DictReader
from pathlib import Path

import pytest

from experiments import DEFAULTS, EXPERIMENTS


def rows(filename):
    with (Path(__file__).parents[1] / "results" / filename).open(encoding="utf-8") as file:
        return list(DictReader(file))


@pytest.mark.parametrize("folder,device,num_envs", [
    ("", "cpu", 64),
    ("gpu", "cuda:0", 4096),
])
def test_report(folder, device, num_envs):
    summary = rows(Path(folder) / "summary.csv")
    episodes = rows(Path(folder) / "episodes.csv")
    curves = rows(Path(folder) / "curves.csv")
    assert [r["experiment"] for r in summary] == list(EXPERIMENTS)
    assert len(episodes) == 10 * len(EXPERIMENTS)
    for run in summary:
        name = run["experiment"]
        assert run["device"] == device and int(run["num_envs"]) == num_envs
        iterations, changes = EXPERIMENTS[name]
        assert int(run["iterations"]) == iterations
        assert {k: float(run[k]) for k in DEFAULTS} == {**DEFAULTS, **changes}
        assert float(run["seconds"]) > 0
        trials = [r for r in episodes if r["experiment"] == name]
        assert [int(r["seed"]) for r in trials] == list(range(42, 52))
        for trial in trials:
            assert (float(trial["distance_m"]) < 0.05) == (trial["success"] == "True")
            assert (float(trial["max_height_m"]) > 0.2) == (trial["grasped"] == "True")
        for field, event in [("successes", "success"), ("grasped", "grasped"), ("reached", "reached")]:
            assert int(run[field]) == sum(r[event] == "True" for r in trials)
        assert int(run["delta_sr_pp"]) == 10 * (int(run["successes"]) - int(summary[0]["successes"]))
        series = [r for r in curves if r["experiment"] == name]
        first = int(series[0]["iteration"])
        assert [int(r["iteration"]) for r in series] == list(range(first, iterations))
        assert float(run["mean_reward"]) == round(float(series[-1]["mean_reward"]), 4)
        delta = float(run["mean_reward"]) - float(summary[0]["mean_reward"])
        assert float(run["delta_reward"]) == pytest.approx(delta, abs=0.00011)


def test_observation_table():
    measured = rows("gpu/summary.csv")
    report = rows("gpu/observations.csv")
    for data, row in zip(measured, report, strict=True):
        name = data["experiment"]
        iterations, changes = EXPERIMENTS[name]
        assert row["Эксперимент"] == name
        command = f"python3 train.py --device cuda:0 --num_envs 4096 --exp_name {name}"
        if iterations != 1001:
            command += f" --max_iters {iterations}"
        assert row["Команда запуска"] == command
        assignment = next((f"env_cfg.reward_config.scales.{k} = {v}" for k, v in changes.items()), "—")
        assert row["Изменения в коде"] == assignment
        assert row["mean_reward"] == data["mean_reward"]
        assert row["SR"] == data["successes"] + "/10"
        assert row["Δ mean_reward"] == data["delta_reward"]
        assert row["Δ SR, п. п."] == data["delta_sr_pp"]
        assert row["Время, с"] == data["seconds"]
        assert row["Поведение"].strip()
