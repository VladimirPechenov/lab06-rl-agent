# Протокол выполнения лабораторной работы № 6

**Обучение с подкреплением в среде CartPole-v1**

Дисциплина «Игровой искусственный интеллект» · Печенов В. В., ИВТ‑465

Цель работы — обучить агента удерживать шест на движущейся тележке и сравнить два алгоритма при одинаковом числе взаимодействий со средой. Обучение с подкреплением (Reinforcement Learning, **RL**) использует награду за действия агента как обратную связь для обучения.

**Результат.** PPO набрал **500 баллов в каждом из 20 тестовых эпизодов** при требуемой средней награде **не менее 450**. DQN при том же бюджете в **100 352 шага среды** набрал в среднем **353,75 балла**. Для PPO также записаны пять полных эпизодов на отдельных начальных состояниях.

[Модель среды](#1-постановка-задачи-и-модель-среды) · [Динамика обучения](#3-динамика-обучения-и-валидации) · [Итоговая оценка](#4-итоговая-оценка) · [Структура реализации](#7-структура-реализации) · [Требования задания](../requirements.md) · [Отчёт PDF](../report.pdf)

## 1. Постановка задачи и модель среды

Среда `CartPole-v1` моделирует тележку с шарнирно закреплённым шестом. Задача агента — выбирать направление горизонтальной силы так, чтобы как можно дольше удерживать шест вертикально и тележку в пределах площадки. Одна попытка от начального состояния до остановки называется **эпизодом**.

Задача описана как **марковский процесс принятия решений** (MDP, Markov Decision Process). В каждый момент текущего состояния и выбранного действия достаточно, чтобы определить следующий шаг. Физику и правила начисления награды предоставляет Gymnasium. В проекте реализованы конфигурация среды, обучение агента, испытания и обработка результатов. [Описание модели среды в проекте](../mdp.md) · [Зависимости проекта][dependency-list] · [Создание среды][train-env]

| Элемент | Значение в работе | Реализация |
|---|---|---|
| Наблюдение `obs` | Четыре числа `[x, x_dot, theta, theta_dot]`. Положение и скорость тележки в метрах и метрах в секунду, угол и угловая скорость шеста в радианах и радианах в секунду. | [Получение начального наблюдения][episode-reset] |
| Начальное число `seed` | Определяет воспроизводимый случайный старт. При сбросе каждое из четырёх начальных значений выбирается из диапазона от −0,05 до +0,05. | [Инициализация серии эпизодов][episode-reset] |
| Действие `action` | `0` прикладывает силу 10 Н влево, `1` — 10 Н вправо. **Политика** — правило выбора действия по наблюдению. При `deterministic=True` используется выбор модели без случайного исследования. | [Выбор действия и переход среды][episode-step] |
| Награда `reward` и сумма `total` | На каждом шаге длительностью 0,02 с начисляется +1 балл, включая завершающий шаг. `total` — сумма баллов за эпизод, `length` — число шагов. В CartPole эти значения совпадают. | [Начисление награды и завершение][episode-step] · [Запись полей эпизода][episode-result] |
| Условия остановки | `terminated` означает завершение по физическим границам: тележка отошла от центра более чем на 2,4 м или шест отклонился более чем на 12°. `truncated` означает остановку по лимиту в 500 шагов. | [Обработка обоих флагов][episode-step] · [Тесты условий остановки][test-rollout] |

### Переход среды в первом тестовом эпизоде

Повторно запущена сохранённая модель PPO при `seed=2000`. Наблюдения округлены до пяти знаков. Порядок компонент соответствует таблице выше.

| Этап | Фактический результат |
|---|---|
| Сброс среды `env.reset(seed=2000)` | Начальное наблюдение `[0.00751, 0.01564, -0.04730, 0.00066]`. |
| Оценка наблюдения `model.predict(obs, deterministic=True)` | Выбрано `action=0`. К тележке приложена сила влево. |
| Переход `env.step(0)` | Новое наблюдение `[0.00783, -0.17877, -0.04728, 0.27805]`. Начислен 1 балл. Оба флага завершения ложны. |
| Итог эпизода | 500 шагов, 500 баллов, `terminated=False`, `truncated=True`. Достигнут лимит длины эпизода. |

[Последовательность действий среды и модели][episode-step] · [Сохранённый результат PPO при том же старте][episode-ppo] · [Результат DQN при том же старте][episode-dqn]

## 2. Обучение агентов

Модуль `train.py` получает путь к конфигурации через `--config`. Функция `load_cfg()` разбирает YAML, текстовый формат настроек, и возвращает словарь `cfg`. По ключу `algo` выбирается класс агента из библиотеки **Stable-Baselines3 (SB3)**. Среда создаётся с обёрткой `Monitor`, которая записывает длину и награду каждого завершённого эпизода в CSV. Вызов `model.learn()` передаёт библиотеке бюджет шагов и функцию периодической проверки. По завершении сохраняются архив модели, фактическое число шагов, настройки и контрольная сумма архива. [Точка входа обучения][train-cli] · [Разбор YAML][config-loader] · [Выбор класса агента][common-paths] · [Создание среды][train-env] · [Параметры модели][create-model] · [Обучение и сохранение][learn]

| Алгоритм | Принцип обучения | Выбор действия при испытании |
|---|---|---|
| **PPO** (Proximal Policy Optimization, оптимизация политики с ограничением размера обновления) | Собирает опыт по текущей политике. Критик оценивает ожидаемую награду состояния. Эта оценка помогает определить, какие действия дали результат лучше ожидаемого. Актор меняет вероятности действий, а целевая функция ограничивает пользу от слишком резкого изменения этих вероятностей. | Выбирается действие с наибольшей вероятностью по выученной политике. |
| **DQN** (Deep Q-Network, глубокая Q-сеть) | Сохраняет переходы между состояниями в буфере опыта и обучается на выборках из этого буфера. Сеть приближает `Q(s, a)` — ожидаемую будущую награду после действия `a` в состоянии `s`. Отдельная целевая сеть, параметры которой периодически обновляются, стабилизирует расчёт обучающей цели. | Выбирается действие с наибольшим значением `Q(s, a)`. |

В репозитории находятся вызовы PPO и DQN, параметры и код эксперимента. Обновление весов и внутренние операции этих алгоритмов выполняются библиотекой SB3. Параметр `MlpPolicy` задаёт полносвязную нейросеть, которая принимает четыре числа наблюдения. [Импорт и соответствие имён классам][common-paths] · [Передача настроек в модели][create-model] · [Версии зависимостей][dependency-list]

### Параметры эксперимента

| Параметр | PPO | DQN | Назначение |
|---|---:|---:|---|
| Бюджет `total_timesteps` | 100 352 | 100 352 | Число шагов взаимодействия со средой. Для PPO это 49 полных блоков по 2 048 шагов. |
| Начальное число `seed` | 42 | 42 | Начальное значение генератора случайных чисел обучающего запуска. |
| Скорость обучения `learning_rate` | 0,0003 | 0,001 | Размер шага при корректировке весов. |
| Коэффициент дисконтирования `gamma` | 0,99 | 0,99 | Уменьшает вклад отложенных наград в обучающую сумму. |
| Размер блока PPO `n_steps` | 2 048 | — | Число новых шагов, собираемых перед обновлением PPO. |
| Размер обучающей порции `batch_size` | 64 | 32 | Количество записей за одно обновление. Для DQN действует стандартное значение SB3. |
| Ёмкость буфера `buffer_size` | — | 50 000 | Максимальное число прошлых переходов в буфере DQN. |
| Доля исследования `exploration_fraction` | — | 0,2 | Доля бюджета, за которую вероятность случайного действия DQN снижается от 1 до 0,05. |

При обучении отложенные награды взвешиваются по формуле `r₀ + γ × r₁ + γ² × r₂ + …`. Здесь `r₀` — ближайшая награда, `r₁` — следующая, `γ` — коэффициент `gamma`. Три последовательных награды по единице дают `1 + 0,99 + 0,9801 = 2,9701` в обучающем расчёте. Итоговая метрика эпизода суммирует фактически начисленные баллы. Для этих трёх шагов она равна 3. [Конфигурация PPO][ppo-config] · [Конфигурация DQN][dqn-config] · [Учёт фактической награды][episode-step]

### Разделение эксперимента на серии

| Серия | Начальные числа | Назначение |
|---|---|---|
| Обучение | `42` для запуска | Сбор опыта и обновление весов. |
| Валидация | `1000–1009`, десять стартов на замер | Измерение качества текущей модели на отдельном экземпляре среды. |
| Итоговое тестирование | `2000–2019`, двадцать стартов на модель | Оценка сохранённых финальных весов при одинаковых начальных условиях для обоих алгоритмов. |
| Запись эпизодов | `3000–3004`, пять стартов | Получение видеозаписи работы финального PPO на дополнительной серии. |

`ValidationCallback` — блок, который библиотека вызывает на старте, каждые 10 000 шагов и в конце обучения. Он запускает детерминированные эпизоды в отдельной среде, рассчитывает среднее и разброс наград, сохраняет полную серию значений в JSON. Веса для итоговой оценки сохраняются после всего бюджета обучения. [Периодичность валидации][validation-schedule] · [Расчёт одной контрольной точки][validation-measure] · [Запись финальной модели][learn] · [Параметры фактического прогона PPO][ppo-train] · [Параметры фактического прогона DQN][dqn-train]

## 3. Динамика обучения и валидации

![Динамика награды CartPole. PPO обозначен синим, DQN оранжевым. Пунктир отмечает порог 450 баллов](../../results/learning_curves.png)

На рисунке по горизонтали отложены шаги взаимодействия со средой (`Environment steps`), по вертикали — суммарная награда за эпизод (`Episode return`). Синие линии относятся к PPO, оранжевые — к DQN. Пунктир соответствует порогу лабораторной работы **450 баллов**.

Левая панель построена по журналам обучения. Каждая точка усредняет награды последних 100 завершённых эпизодов. До набора 100 эпизодов используются все уже завершённые. Координата по горизонтали равна накопленной длине записанных эпизодов. Во время обучения DQN часть действий выбирается случайно для исследования. [Расчёт обучающей кривой][training-plot] · [Журнал обучения PPO][ppo-monitor] · [Журнал обучения DQN][dqn-monitor]

Правая панель построена по контрольным замерам. Точка — средняя награда на десяти одинаковых стартах, вертикальный отрезок — среднее плюс-минус одно стандартное отклонение отдельных наград. Две последние точки близки, поскольку соответствуют **100 000** и **100 352** шагам обучения. PPO достиг **470,4** на 20 000 шагах и **500** на 30 000, удерживая этот результат до конца. Последний контрольный замер DQN дал **384,7**. Эта величина относится к десяти валидационным стартам, а **353,75** в итоговой таблице — к двадцати тестовым. [Построение валидационной кривой][validation-plot] · [Настройки и сохранение рисунка][fig-output] · [Замеры PPO][ppo-validation] · [Замеры DQN][dqn-validation]

## 4. Итоговая оценка

Функция `evaluate()` загружает сохранённые веса и запускает по 20 эпизодов для каждой модели с одинаковыми началами `2000–2019`. В итоговый JSON включаются метрики, записи отдельных эпизодов и хеш весов. [Загрузка финальной модели и тестовая серия][evaluate-load] · [Расчёт показателей][evaluate-metrics] · [Сохранение и параметры команды][evaluate-output]

| Алгоритм | Шаги обучения | Средняя награда | Стандартное отклонение | Минимум / максимум | Порог 450 по среднему |
|---|---:|---:|---:|---:|---:|
| **PPO** | 100 352 | **500,00** | **0,00** | 500 / 500 | Выполнен |
| **DQN** | 100 352 | 353,75 | 66,96 | 211 / 465 | Ниже порога |

- **Средняя награда** (`mean_reward`) равна `Σ Rᵢ / N`, где `Rᵢ` — награда эпизода с номером `i`, `Σ` — сумма, `N = 20` — число эпизодов. Для PPO получено `(20 × 500) / 20 = 500`.
- **Стандартное отклонение** (`std_reward`, на графике `std`) измеряет разброс в баллах. Из каждой награды `Rᵢ` вычитается среднее, разность возводится в квадрат. Затем берётся квадратный корень из среднего этих квадратов. Для одинаковых наград PPO получен нулевой разброс.
- **Выполнение порога** (`passed`) определяется по средней награде всей серии. Максимум DQN составил 465, но требование предъявлено к среднему, которое составило 353,75. Вывод относится к этим конфигурациям и одному обучающему запуску каждого алгоритма.

[Тестовые результаты PPO по эпизодам][ppo-eval] · [Тестовые результаты DQN по эпизодам][dqn-eval]

## 5. Запись контрольных эпизодов

![Кадр первого эпизода PPO на шаге 250. Тележка удерживает шест почти вертикально, накопленная награда равна 250](../img/ppo_episode.png)

На кадре зафиксирован первый из пяти эпизодов (`Episode 1/5`) с начальным числом `seed=3000`. Значение `step=250/500` соответствует половине лимита шагов, `return=250` — сумме уже начисленных баллов. `record.py` получает кадр после каждого действия, добавляет счётчики и передаёт его в MP4. Отдельный PNG сохранён на 250-м шаге первого эпизода. [Подготовка среды и видеофайла][video-setup] · [Формирование кадра и скриншота][video-frame]

Все пять эпизодов достигли лимита, при этом `terminated=False` и `truncated=True`. Получено `5 × 500 = 2 500` кадров. При частоте `fps = 50` кадров в секунду длительность равна `2 500 / 50 = 50` секундам. Сводка содержит начальные числа, награды, длительность и контрольные суммы видео и модели. [Запись сводки][video-results] · [Параметры команды записи][video-cli] · [Сведения о пяти эпизодах][video-manifest] · [Видео в релизе проекта][video-release]

## 6. Проверки и итоговый вывод

Проверка `audit()` сопоставляет параметры обоих прогонов с конфигурациями, сверяет фактическое число шагов и заново рассчитывает среднее и стандартное отклонение из сохранённых наград. Для подтверждения происхождения результатов сравниваются **SHA-256** — контрольные цифровые отпечатки архивов модели. Дополнительно сверяется число кадров в видеозаписи с длинами пяти эпизодов. [Сверка обучения и валидации][audit-training] · [Пересчёт итоговой оценки][audit-test] · [Проверка записи][audit-video]

Автоматические тесты проверяют размер наблюдения, награду за шаг, повторяемость стартов, физическое завершение, остановку по лимиту, отказ для пустой серии и согласованность опубликованных результатов. [Тест среды][test-env] · [Тесты цикла оценки][test-rollout] · [Тест сохранённых результатов][test-results] · [Запуск проверок в GitHub Actions][ci]

При одинаковом бюджете шагов PPO выполнил критерий лабораторной работы. В двадцати тестовых эпизодах и пяти эпизодах видеозаписи агент достиг лимита 500 шагов. У DQN получена меньшая средняя награда и больший разброс. Повторная оценка сохранённых весов воспроизвела результаты всех 40 тестовых эпизодов.

## 7. Структура реализации

| Файл проекта | Назначение и участки кода |
|---|---|
| [`src/lab06/common.py`][common-paths] | Общие пути и соответствие имён классам моделей. [Загрузка конфигурации][config-loader] |
| [`src/lab06/train.py`][train-cli] | Обучение и сохранение финальных весов. [Создание среды][train-env] · [Валидация][validation-measure] · [Вызов обучения][learn] |
| [`src/lab06/evaluate.py`][evaluate-load] | Запуск финальной модели на тестовых стартах. [Цикл эпизода][episode-step] · [Расчёт метрик][evaluate-metrics] · [Сохранение результатов][evaluate-output] |
| [`src/lab06/plot.py`][training-plot] | Построение графиков из журналов. [Обучающая кривая][training-plot] · [Валидационная кривая][validation-plot] |
| [`src/lab06/record.py`][video-cli] | Видеозапись и сводка эпизодов. [Подготовка записи][video-setup] · [Формирование кадров][video-frame] · [Сводка][video-results] |
| [`src/lab06/audit.py`][audit-training] | Независимый пересчёт опубликованных метрик и сверка файлов модели. [Валидация и журналы][audit-training] · [Тест и веса][audit-test] · [Видеозапись][audit-video] |
| [`configs/ppo.yaml`][ppo-config], [`configs/dqn.yaml`][dqn-config] | Настройки среды, параметры обучения и расписание проверок для обоих алгоритмов. |
| [`tests/test_env.py`][test-env], [`tests/test_evaluation.py`][test-rollout], [`tests/test_results.py`][test-results] | Проверки среды, цикла оценки и опубликованных результатов. |
| [`tools/build_report.py`][report-build] | Сохранение полного отчёта в PDF и Markdown. |

## 8. Воспроизведение результатов

Установка зависимостей описана в [основном README](../../README.md#установка-и-проверка). Сохранённые веса находятся в архиве из [релиза v1.0][release]. После распаковки архива в корень проекта команды для PowerShell выглядят так:

```powershell
.\.venv\Scripts\python.exe -m lab06.audit --models
.\.venv\Scripts\python.exe -m lab06.evaluate --algo ppo
.\.venv\Scripts\python.exe -m lab06.evaluate --algo dqn
```

Первая команда сверяет сохранённые показатели и хеши весов. Две следующие повторно оценивают модели и обновляют `results/eval_ppo.json` и `results/eval_dqn.json`. При повторной проверке получен следующий вывод:

```text
ppo: 500.00 +/- 0.00, passed=True
dqn: 353.75 +/- 66.96, passed=False
```

[Точка входа сверки][audit-video] · [Параметры оценки и печать результатов][evaluate-output]

[common-paths]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/common.py#L6-L13
[config-loader]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/common.py#L16-L19
[episode-reset]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L14-L28
[episode-step]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L29-L40
[episode-result]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L41-L51
[episode-ppo]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/eval_ppo.json#L15-L21
[episode-dqn]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/eval_dqn.json#L15-L21
[train-cli]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L125-L129
[train-env]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L72-L86
[create-model]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L87-L97
[learn]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L98-L123
[ppo-config]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/configs/ppo.yaml#L1-L22
[dqn-config]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/configs/dqn.yaml#L1-L23
[validation-measure]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L20-L56
[validation-schedule]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/train.py#L58-L69
[ppo-monitor]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/ppo/train.monitor.csv?plain=1#L1-L5
[dqn-monitor]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/dqn/train.monitor.csv?plain=1#L1-L5
[ppo-train]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/ppo/train.json#L1-L31
[dqn-train]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/dqn/train.json#L1-L31
[ppo-validation]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/ppo/validation.json
[dqn-validation]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/dqn/validation.json
[training-plot]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/plot.py#L15-L24
[validation-plot]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/plot.py#L25-L36
[fig-output]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/plot.py#L37-L55
[evaluate-load]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L54-L68
[evaluate-metrics]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L69-L89
[evaluate-output]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/evaluate.py#L90-L105
[ppo-eval]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/eval_ppo.json
[dqn-eval]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/eval_dqn.json
[video-setup]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/record.py#L17-L47
[video-frame]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/record.py#L48-L74
[video-results]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/record.py#L75-L103
[video-cli]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/record.py#L106-L113
[video-manifest]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/results/video_ppo.json#L4-L51
[audit-training]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/audit.py#L13-L38
[audit-test]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/audit.py#L39-L52
[audit-video]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/src/lab06/audit.py#L53-L66
[test-env]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/tests/test_env.py#L4-L10
[test-rollout]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/tests/test_evaluation.py#L8-L37
[test-results]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/tests/test_results.py#L4-L6
[dependency-list]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/requirements.txt#L1-L8
[ci]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/.github/workflows/ci.yml#L14-L25
[report-build]: https://github.com/VladimirPechenov/lab06-rl-agent/blob/281692aa4d3ec3d99f6defd1b53ff0944d5cdeeb/tools/build_report.py#L255-L275
[video-release]: https://github.com/VladimirPechenov/lab06-rl-agent/releases/download/v1.0/ppo_5_episodes.mp4
[release]: https://github.com/VladimirPechenov/lab06-rl-agent/releases/tag/v1.0
