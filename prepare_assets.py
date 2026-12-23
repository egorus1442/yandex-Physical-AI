"""Загрузка только Franka Panda из версии Menagerie, указанной в Playground."""

from importlib.util import find_spec
from pathlib import Path
import subprocess

COMMIT = "1b86ece576591213e2b666ebf59508454200ca97"
URL = "https://github.com/google-deepmind/mujoco_menagerie.git"


def main():
    package = Path(find_spec("mujoco_playground").origin).parent
    target = package / "external_deps" / "mujoco_menagerie"
    robot = target / "franka_emika_panda" / "assets"
    if robot.is_dir():
        print(f"Модель уже установлена в {robot}")
        return
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"В {target} уже есть другие файлы. Проверьте установку Playground.")
    target.mkdir(parents=True, exist_ok=True)

    def git(*args):
        subprocess.run(["git", *args], cwd=target, check=True)

    git("init", "-q")
    git("remote", "add", "origin", URL)
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "franka_emika_panda")
    git("fetch", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("checkout", "--detach", "FETCH_HEAD")
    if not robot.is_dir():
        raise FileNotFoundError(robot)


if __name__ == "__main__":
    main()
