"""Проверки протокола сравнительного эксперимента."""

import pytest

from experiments import DEFAULTS, EXPERIMENTS, validate


def sample(name="baseline"):
    iterations, changes = EXPERIMENTS[name]
    run = dict(name=name, iterations=iterations, seed=1, resume=None, seconds=100,
               learning_rate=0.001, scales={**DEFAULTS, **changes})
    episodes = [dict(seed=i, distance_m=0.05, success=False) for i in range(42, 52)]
    evaluation = dict(checkpoint=f"model_{iterations - 1}.pt", episodes=episodes,
                      noise=0, cube_x=None, cube_y=None)
    return run, evaluation


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_settings(name):
    run, evaluation = sample(name)
    changes = int(run["iterations"] != 1001)
    changes += sum(run["scales"][key] != val for key, val in DEFAULTS.items())
    assert changes == int(name != "baseline")
    validate(name, run, evaluation)


def test_wrong_checkpoint():
    run, evaluation = sample("max_iters_500")
    evaluation["checkpoint"] = "model_450.pt"
    with pytest.raises(ValueError):
        validate("max_iters_500", run, evaluation)


def test_threshold_and_seed():
    run, evaluation = sample()
    first = evaluation["episodes"][0]
    first["success"] = True
    with pytest.raises(ValueError):
        validate("baseline", run, evaluation)
    first["distance_m"] = 0.049999
    validate("baseline", run, evaluation)
    first["seed"] = 43
    with pytest.raises(ValueError):
        validate("baseline", run, evaluation)


def test_two_changes():
    run, evaluation = sample("no_gripper_reward")
    run["scales"]["box_target"] = 40
    with pytest.raises(ValueError):
        validate("no_gripper_reward", run, evaluation)
