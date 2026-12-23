"""Снимки одной и той же сцены из десяти оценочных эпизодов каждой политики."""

from pathlib import Path

import mujoco
import numpy as np
from mujoco_playground import registry
from plot import NAMES, INK, GRAY, plt


def main():
    env = registry.load("PandaPickCube")
    model = env.mj_model
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = (.52, 0, .30)
    camera.distance = 1.15
    camera.azimuth = -60
    camera.elevation = -21
    names = [(k, v) for k, v in NAMES.items() if (Path("logs") / k / "trajectory.npz").exists()]
    if not names:
        raise FileNotFoundError("Не нашлось траекторий для рендера в logs/")
    height = 1.4 + 1.8 * len(names)
    fig, grid = plt.subplots(len(names), 4, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(left=.18, right=.985, bottom=.024, top=1 - 1.35 / height, wspace=.02, hspace=.03)
    fig.text(.024, 1 - .56 / height, "Поведение робота в одной и той же сцене", fontsize=20,
             weight="bold", color=INK)
    fig.text(.024, 1 - .94 / height, "Seed 42   /   Зелёный куб нужно переместить в полупрозрачную красную область.",
             color=GRAY, fontsize=12)
    with mujoco.Renderer(model, height=300, width=400) as renderer:
        for i, (name, label) in enumerate(names):
            with np.load(Path("logs") / name / "trajectory.npz") as trace:
                assert trace["seed"] == 42
                trajectory = trace["qpos"]
                data.mocap_pos[0] = trace["target"]
                steps = [0, 40, 85, 150]
                for j, (ax, step) in enumerate(zip(grid[i], steps)):
                    ax.axis("off")
                    if not i:
                        ax.set_title(f"{step * trace['dt']:.1f} с".replace(".", ","), color=INK)
                    if not j:
                        ax.text(-.06, .5, label.replace("за подход", "\nза подход").strip(),
                                ha="right", va="center", color=INK, fontsize=12, weight="bold",
                                transform=ax.transAxes)
                    if step >= len(trajectory):
                        ax.text(.5, .5, "Эпизод завершён", ha="center", color=GRAY)
                        continue
                    data.qpos[:] = trajectory[step]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera)
                    ax.imshow(renderer.render())
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/frames.jpg", dpi=155, pil_kwargs={"quality": 93})
    plt.close(fig)


if __name__ == "__main__":
    main()
