# Google Quantum AI — Verifiable Quantum Circuit Compilation

## Режим работы с 13.12.2026: чистый лист

* Строим **свою архитектуру с нуля** по открытым задачам блока 5 в `HANDOFF-2026-12-13.md`.
* Публичные схемы, генераторы и таблицы — только эталон стоимости, который надо побить. Их не патчим, не рефитим,
  не переэмитируем и не берём за основу.
* Каждое направление начинается с бумажного gate: своя схема, учёт живых кубитов и Toffoli, проверка против целевых
  чисел. Код пишем только после того, как gate пройден.

## Цель

* Выиграть Kaggle-соревнование: приз $150K, дедлайн 20 января 2027.
* Лучший проверенный набор: **33.632**. Цель: **35.0–36.0+**.
* **`HANDOFF-2026-12-13.md` читать первым.** Там:
  * точная постановка трёх треков и формулы скоринга;
  * рабочие инструменты;
  * реестр закрытых тупиков;
  * допущения, от которых надо отказаться;
  * три открытые задачи.
* Закрытые направления с цифрами лежат в `experiments/results/*-DO-NOT-REPEAT.md`. Без новой идеи их не повторять.

## Метрика

```
Overall = (REF_inv/cost_inv · REF_dqi/cost_dqi · REF_chem/cost_chem)^(1/3)
REF (стоимости sample submission): invsqrt 2,076,774.23 | DQI 24,439,463,583,672.93 | химия 3,355,599,588.3155365
invsqrt: score = Q · (Toffoli + T/4)       T поворотов = 0.56·log2(1/ε) + 5.3 на поворот
DQI:     score = R(ε) · Q² · T             R = 1.19126 при 0 провалах из 102,400 шотов
химия:   score = λ_eff · T_total · Q_total  λ_eff ≥ 46.786 (доказанная нижняя граница)
```

* Для 35.0 произведение стоимостей должно упасть на 11.3%, для 36.0 — на 18.5%.
* 1% стоимости одного трека ≈ +0.11 overall.

## Текущий лучший набор (33.632)

Файл: `/mnt/c/Users/user/Desktop/quantum_kaggle/submissions/submission_public_33.63202.zip`. Проверен локально, на
Kaggle не отправлялся.

| Трек | Файл | Стоимость | Фактор | Ресурсы |
| --- | --- | ---: | ---: | --- |
| invsqrt | `19ac00a3` | 60,127.79 | 34.54× | Q 36, Toffoli 1,433.25, C 1,670.2 |
| DQI | `d856de9b` | ≈305.03e9 | 80.12× | Q 900, T ≈316.2k |
| химия | `acbd480e` | 244,111,063.57 | 13.75× | 9×127×45, brot 7, J 5; λ_eff 46.862, T 12,862, Q 405 |

## Пути (WSL)

* Рабочая папка: `/mnt/c/Users/user/Desktop/quantum_kaggle/`.
* Репозиторий: `/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/` (GitHub: Yedman3585/Qkaggler, текущая ветка
  `loader-redundancy-analysis`).
* Данные соревнования: `/mnt/c/Users/user/Downloads/google-verifiable-quantum-circuit-compilation/`, условие задачи —
  `verifiable_circuit_compilation.pdf`.
* Python с kickmix: `/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python` (3.13) плюс
  `PYTHONPATH=Qkaggler/kickmix`.
  **`kickmix.so` работает локально в WSL**; старое утверждение «только на Kaggle» неверно.
* Машина: 16 потоков, 11 GB RAM в WSL, GTX 1650 4 GB.

### Проверка сабмишенов

```
cd Qkaggler/verifiers; export PYTHONPATH=../kickmix; PY=../../.venv-linux/bin/python
$PY invsqrt/verify_submission_invsqrt.py c.kmb [--shots-per-x N] [--salt S]
$PY dqi/verify_submission_dqi.py c.kmb [--salt S]
$PY dfthcsos/verify.py RUN_DIR/            # ~3 мин
```

Быстрые точные симуляторы: `tools/invsim.cpp`, `tools/dqisim.cpp`, `tools/dfthc_fastscore.py`. Команды запуска — в
шапках файлов и в `HANDOFF-2026-12-13.md`.

### На Kaggle

* Данные: `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/`.
* `kickmix.so`: `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix/kickmix.so`.
* Рабочая папка: `/kaggle/working/`; клон репозитория: `/kaggle/working/Qkaggler/`.

## Пайплайн химии (`optimizer/`)

* `run.py` — оркестратор по TOML-рецепту; `--start NPZ` пропускает обучение.
* `quantize.py` — округление углов до brot бит.
* `polish_words.py` — координатный спуск. **Принимает `--sweeps`, НЕ `--passes`!**
* `refine.py`, `refit_weights.py`, `experiments/refit_al.py` (augmented Lagrangian) — дообучение весов и углов.
* `build.py` — сборка схем: `--qrom reference|four|tensor`, `--tree`.
* Ловушка: `recipes/finish_shrunk.toml` содержит `passes = 3`, а должно быть `sweeps = 3`.

## Kaggle-аккаунт

* Username: altynkhan.
* Kaggle API token: в переменной окружения (не хранить в коде!).
  * Локальный CLI: `.venv-linux/bin/kaggle`, токен лежит в WSL `~/.kaggle/access_token`.

## Важно

* Не отправлять сабмишены на Kaggle без явного согласия пользователя.
* Каждый Kaggle запуск занимает ~1.5 часа. Не тратить запуски на непроверенные команды!
* Перед отправкой ячейки — проверять все CLI аргументы по исходникам.
* GitHub PAT нужно обновить (старый мог утечь) — проверить на https://github.com/settings/tokens.
  * URL git remote содержит PAT. В любом выводе маскировать его:
    `sed -E 's#(https?://)[^@/ ]+@#\1***@#g'`.
  * Не менять URL без согласия.
* Коммитить и пушить только по просьбе пользователя.

## Правила работы

* Отвечать по-русски.
* Не повторять закрытые направления из `*-DO-NOT-REPEAT.md` и не делать бесконечных мелких описей ради описей.
* Не писать «рычагов нет» и не предлагать «просто ждать паблик». Если вариант математически не сходится — показать
  точное противоречие и сразу переходить к следующему.
* Перед долгими прогонами называть критерии успеха и остановки.
* Убитые задачи без вопроса не перезапускать.
* Python на скачанных чужих файлах запускать с `-I`, из отдельной папки.
