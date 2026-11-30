"""Оценка финальных моделей на одинаковых начальных состояниях среды."""

import argparse
import hashlib
import json

import gymnasium as gym
import numpy as np
import torch

from .common import ALGOS, MODELS, RESULTS


def rollout(model, env, n, seed):
    """Проводит n эпизодов текущей модели в переданной среде.

    Seed эпизода с номером i равен seed + i. На выходе — список записей
    с общей наградой, длиной и флагами завершения для каждого старта.
    """
    # Из пустого списка эпизодов нельзя получить минимум и максимум наград.
    if n < 1:
        raise ValueError("episodes must be positive")
    episodes = []
    for i in range(n):
        # Два агента с одинаковым seed получают одинаковое начальное наблюдение.
        obs, _ = env.reset(seed=seed + i)
        # Счётчики относятся к одному эпизоду. Обнуляем их после каждого сброса среды.
        total, length = 0.0, 0
        while True:
            # На проверке модель выбирает действие без случайного исследования.
            action, _ = model.predict(obs, deterministic=True)
            # predict возвращает действие NumPy. Среда CartPole принимает целое 0 или 1.
            # Новое obs передаётся модели на следующей итерации.
            obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
            # Учитываем награду за завершающий шаг до проверки флагов.
            total += float(reward)
            length += 1
            # В CartPole terminated означает падение или выезд, truncated — лимит шагов.
            if terminated or truncated:
                break
        # bool переводит флаги среды в обычный тип, который поддерживает JSON.
        episodes.append(
            {
                "seed": seed + i,
                "reward": total,
                "length": length,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
    return episodes


def evaluate(algo: str, env_id: str = "CartPole-v1", n: int = 20, seed: int = 2000) -> dict:
    """Оценивает архив algo.zip в среде env_id на n стартах начиная с seed.

    Возвращает словарь метрик и результатов отдельных эпизодов. Тот же словарь
    записывается в results/eval_<algo>.json. Веса при этом не обновляются.
    """
    torch.set_num_threads(1)
    # Загружается финальная модель эксперимента. Для обоих тестов используется CPU.
    path = MODELS / f"{algo}.zip"
    model = ALGOS[algo].load(path, device="cpu")
    env = gym.make(env_id)
    try:
        episodes = rollout(model, env, n, seed)
    finally:
        env.close()
    # Успех определяется средней наградой всех эпизодов. Лучший эпизод порог не заменяет.
    rewards = [e["reward"] for e in episodes]
    threshold = 450 if env_id == "CartPole-v1" else 200 if env_id == "LunarLander-v3" else None
    out = {
        "algo": algo,
        "env": env_id,
        "episodes": n,
        "seed_start": seed,
        "deterministic": True,
        "checkpoint": "final",
        # Средняя награда считается по эпизодам. Std равен sqrt(mean((r − среднее)²)).
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "threshold": threshold,
        "passed": threshold is not None and float(np.mean(rewards)) >= threshold,
        # Хеш архива позволяет сверить, какие именно веса использованы при оценке.
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "episode_results": episodes,
    }
    # Каждый повторный запуск обновляет итоговый JSON для своего алгоритма.
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_{algo}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{algo}: {out['mean_reward']:.2f} +/- {out['std_reward']:.2f}, passed={out['passed']}")
    return out


if __name__ == "__main__":
    # Значения по умолчанию дают 20 тестовых эпизодов CartPole с начальными числами 2000–2019.
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2000)
    a = ap.parse_args()
    evaluate(a.algo, a.env, a.episodes, a.seed)
