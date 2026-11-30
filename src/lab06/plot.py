"""Построение графиков обучения и валидации по исходным журналам."""

import json

import matplotlib

# Серверный режим записывает PNG без открытия графического окна.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .common import RESULTS  # noqa: E402


def plot():
    """Читает CSV обучения и JSON валидации и сохраняет сравнение в learning_curves.png."""
    # Общая шкала награды позволяет сопоставлять значения на обеих панелях.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for algo, color in [("ppo", "#2563eb"), ("dqn", "#d97706")]:
        # Первая строка Monitor содержит метаданные с символом #. Остальные строки — эпизоды.
        frame = pd.read_csv(RESULTS / algo / "train.monitor.csv", comment="#")
        # l — длина эпизода, r — награда. По X накапливаем длины завершённых эпизодов.
        # По Y берём среднее наград последних 100 эпизодов или всех доступных в начале.
        axes[0].plot(frame.l.cumsum(), frame.r.rolling(100, min_periods=1).mean(), label=algo.upper(), color=color)
        # Координата X справа берётся из журнала валидации и равна номеру шага замера.
        points = json.loads((RESULTS / algo / "validation.json").read_text())
        # Правая панель показывает среднее ± стандартное отклонение по 10 стартам.
        axes[1].errorbar(
            [p["timesteps"] for p in points],
            [p["mean_reward"] for p in points],
            yerr=[p["std_reward"] for p in points],
            label=algo.upper(),
            color=color,
            marker="o",
            capsize=2,
        )
    # Горизонтальный пунктир отмечает требуемую среднюю награду в 450 баллов.
    for ax in axes:
        ax.axhline(450, color="#64748b", ls="--", label="Lab threshold: 450")
        ax.set_xlabel("Environment steps")
        ax.grid(alpha=0.2)
        ax.set_ylim(0, 600)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Episode return")
    axes[0].set_title("Training: rolling mean, 100 episodes")
    axes[1].set_title("Validation: 10 fixed seeds, mean +/- std")
    fig.suptitle("CartPole-v1 | seed=42 | final budget=100,352 steps")
    # Зафиксированные параметры вывода сохраняют сравнение в общем PNG для отчёта.
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
