"""Обучение агента, отдельные замеры награды и сохранение финальных весов."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from .common import ALGOS, MODELS, RESULTS, RUNS, load_cfg
from .evaluate import rollout


class ValidationCallback(BaseCallback):
    """Вызывается библиотекой во время обучения и записывает оценки текущей модели."""

    def __init__(self, cfg, folder):
        """Сохраняет настройки проверки и путь к каталогу результатов алгоритма."""
        super().__init__()
        self.cfg, self.folder = cfg, folder
        self.rows = []
        # -1 позволяет записать первый замер при нуле выполненных шагов.
        self.last_step = -1

    def measure(self):
        """Проверяет модель на фиксированных стартах в отдельном экземпляре среды."""
        step = self.model.num_timesteps
        # Один и тот же шаг может быть последним плановым замером и концом обучения.
        if step == self.last_step:
            return
        # Отдельная среда сохраняет состояние обучающего эпизода при промежуточной проверке.
        env = gym.make(self.cfg["env"])
        try:
            episodes = rollout(self.model, env, self.cfg["validation_episodes"], self.cfg["validation_seed"])
        finally:
            env.close()
        # По наградам всех проверочных эпизодов считаются среднее и разброс для точки графика.
        rewards = [e["reward"] for e in episodes]
        row = {
            "timesteps": step,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "rewards": rewards,
        }
        # JSON хранит весь ряд замеров, а TensorBoard получает среднее для просмотра хода обучения.
        self.rows.append(row)
        (self.folder / "validation.json").write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        self.logger.record("validation/mean_reward", row["mean_reward"])
        self.last_step = step
        print(f"validation step={step} reward={row['mean_reward']:.1f}", flush=True)

    # Замеры на старте, через eval_freq шагов и после полного бюджета.
    def _on_training_start(self):
        self.measure()

    def _on_step(self):
        if self.num_timesteps % self.cfg["eval_freq"] == 0:
            self.measure()
        # True сообщает библиотеке, что после проверки обучение продолжается.
        return True

    def _on_training_end(self):
        self.measure()


def train(cfg: dict):
    """Обучает модель по cfg и возвращает экземпляр с финальными весами.

    cfg задаёт среду, алгоритм, начальное число, бюджет шагов и параметры
    обновления весов. В ходе запуска сохраняются журналы и архив модели.
    """
    folder = RESULTS / cfg["algo"]
    # Перед новым запуском предыдущие измерения нужно сохранить в другом каталоге.
    if (folder / "train.json").exists() or (folder / "validation.json").exists():
        raise FileExistsError(f"Archive existing experiment first: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["torch_threads"])
    # Monitor добавляет в CSV награду и длину каждого завершённого эпизода.
    env = Monitor(gym.make(cfg["env"]), str(folder / "train.monitor.csv"))
    started = time.perf_counter()
    try:
        # ALGOS выбирает класс PPO или DQN. Значения hyperparams из YAML передаются ему напрямую.
        model = ALGOS[cfg["algo"]](
            cfg["policy"],
            env,
            seed=cfg["seed"],
            verbose=0,
            device=cfg["device"],
            tensorboard_log=str(RUNS),
            **cfg.get("hyperparams", {}),
        )
        # Валидация записывает метрики. Для итога сохраняется модель после всех шагов.
        model.learn(
            total_timesteps=cfg["total_timesteps"], tb_log_name=cfg["algo"], callback=ValidationCallback(cfg, folder)
        )
        # В это время входят создание модели, обучение и все промежуточные проверки.
        elapsed = time.perf_counter() - started
        MODELS.mkdir(exist_ok=True)
        path = MODELS / f"{cfg['algo']}.zip"
        model.save(path)
        # Конфигурация и хеш файла связывают сохранённые веса с конкретным прогоном.
        meta = {
            "config": cfg,
            # Фактическое число шагов хранится отдельно от запрошенного бюджета.
            "actual_timesteps": model.num_timesteps,
            "wall_seconds_including_validation": elapsed,
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ["gymnasium", "stable-baselines3", "torch", "numpy"]},
        }
        (folder / "train.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{cfg['algo']}: {model.num_timesteps} steps, {elapsed:.1f}s", flush=True)
        return model
    finally:
        env.close()


if __name__ == "__main__":
    # Путь --config выбирает весь набор настроек прогона и каталог результатов по algo.
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    train(load_cfg(ap.parse_args().config))
