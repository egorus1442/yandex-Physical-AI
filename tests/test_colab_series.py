from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest

from colab_series import bundle, run_series
from experiments import run


def test_partial_results(tmp_path, monkeypatch):
    folder = tmp_path / "logs/baseline"
    folder.mkdir(parents=True)
    (folder / "training.json").write_text('{"device":"cuda:0","num_envs":4096}')
    (folder / "episodes.json").write_text("{}")
    (folder / "model_1000.pt").touch()
    (tmp_path / "results").mkdir()
    (tmp_path / "results/summary.csv").write_text("experiment\nbaseline\n")
    monkeypatch.chdir(tmp_path)
    run("cuda:0", 4096, "baseline")
    with pytest.raises(RuntimeError):
        run("cuda:0", 2048, "baseline")
    with pytest.raises(RuntimeError):
        run("cpu", 4096, "baseline")
    bundle(tmp_path)
    with ZipFile(tmp_path / "panda_gpu.zip") as archive:
        assert set(archive.namelist()) == {"results/summary.csv", "logs/baseline/training.json",
                                         "logs/baseline/episodes.json"}


def test_colab_notebook():
    import json
    notebook = json.loads((Path(__file__).parents[1] / "train.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "train.ipynb", "exec")


def test_next_only_after_three_models(tmp_path, monkeypatch):
    completed = ["baseline", "max_iters_500", "box_target_strong"]
    for name in completed:
        folder = tmp_path / "logs" / name
        folder.mkdir(parents=True)
        (folder / "episodes.json").write_text("{}")
    (tmp_path / "results").mkdir()
    summary = tmp_path / "results/summary.csv"
    summary.write_text("experiment,mean_reward,successes\nqpos_strong,1,0\n")
    launch = MagicMock()
    process = launch.return_value.__enter__.return_value
    process.stdout = StringIO()
    process.returncode = 0
    monkeypatch.setattr("colab_series.subprocess.Popen", launch)
    run_series(tmp_path, 4096, next_only=True)
    launch.assert_called_once()
    assert launch.call_args.args[0][-2:] == ["--through", "qpos_strong"]
    with ZipFile(tmp_path / "panda_gpu.zip") as archive:
        for name in completed:
            assert f"logs/{name}/episodes.json" in archive.namelist()
