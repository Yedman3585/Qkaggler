# Google Quantum AI — Verifiable Quantum Circuit Compilation

## Цель
Выиграть Kaggle соревнование. Приз $150K. Дедлайн: 20 января 2027.
Целевой overall score: **32×** (геометрическое среднее трёх треков).
Лидерборд топ: ~31.4×. Текущий best: **23.85×**.

## Метрика
```
Overall = (REF_invsqrt/cost_invsqrt × REF_dqi/cost_dqi × REF_dfthcsos/cost_dfthcsos)^(1/3)
```

## Текущие скоры по трекам
| Track     | Best Score        | Improvement | Ref Cost              | Source         |
|-----------|-------------------|-------------|-----------------------|----------------|
| invsqrt   | 97,921.63         | **21.21×**  | 2,076,774.23          | v34 ultra_v3   |
| dqi       | (wahyu hybrid6)   | **63.14×**  | 24,439,463,583,672.93 | wahyu          |
| dfthcsos  | 331,076,721.75    | **10.14×**  | 3,355,599,588.32      | ahoirg 9×143×42|

**Узкое место — dfthcsos (10.14×)**. Для overall 30× нужно dfthcsos ≈ 20×. Для 32× нужно dfthcsos ≈ 24.5×.

## Пути и файлы

### Локальные пути (WSL)
- **Рабочая папка**: `/mnt/c/Users/user/Desktop/quantum_kaggle/`
- **Репозиторий**: `/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/` (GitHub: Yedman3585/Qkaggler)
- **Optimizer**: `/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/optimizer/`
- **Competition data**: `/mnt/c/Users/user/Downloads/google-verifiable-quantum-circuit-compilation/`
- **Invsqrt ultra_v3**: `/mnt/c/Users/user/Desktop/quantum_kaggle/invsqrt_ultra_v3/`

### На Kaggle
- **Competition data**: `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/`
- **kickmix.so**: `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix/kickmix.so`
- **Working dir**: `/kaggle/working/`
- **Repo clone**: `/kaggle/working/Qkaggler/`

### Ключевые файлы optimizer/
- `run.py` — Оркестратор пайплайна, читает TOML рецепт. `--start NPZ` пропускает training
- `quantize.py` — Округление углов до brot бит
- `polish_words.py` — Coordinate descent. **Принимает `--sweeps`, НЕ `--passes`!**
- `refine.py` — Оптимизация angle_words + one-body
- `refit_weights.py` — L-BFGS refit (останавливается на kink E_gap)
- `build.py` — Строит схемы. `--qrom`: 'reference', 'four' (fourqrom.py), 'tensor' (tensorqrom.py)
- `experiments/quantize_rm.py` — RM-coded квантование (выход: words, w, codes, coded)
- `experiments/finish_rm.py` — RM пайплайн: refine → refit_al → rmcode.build_family → verify
- `experiments/refit_al.py` — Augmented Lagrangian (лучше чем refit_weights.py)
- `recipes/finish_shrunk.toml` — ⚠️ СОДЕРЖИТ БАГ: `passes = 3` должно быть `sweeps = 3`

## Ограничения и пороги (dfthcsos)
- **error_1 ≤ 0.020** (20 mHa)
- **error_2 ≤ 0.020** (20 mHa)
- **Lambda > 49.0**
- **E_gap > 3.914898**
- **lambda_eff_min = 19.19** (формула: `lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))`)
- **ANGLE circuits ≤ 128 qubits**
- **score = lambda_eff × T_total × Q_total** (меньше = лучше)
- **BASELINE_SCORE = 3,355,599,588.3155365**

## kickmix
**kickmix.so доступен ТОЛЬКО на Kaggle!** Локально (WSL) ultra_v3.py, fast_verify_invsqrt.py и всё что импортирует kickmix — не запустится. Любой код с kickmix надо тестировать на Kaggle.

## Что уже пробовали (dfthcsos) и результаты

### GPU Shrink (Kaggle)
Ужатые факторизации — все ПРОВАЛИЛИСЬ по error_2:
- 9×80×42: error_2 = 77.6 mHa >> 20 mHa → REJECTED
- 9×90×42: error_2 = 60.9 mHa → REJECTED
- 9×100×42: error_2 = 50.2 mHa → REJECTED
- 5×120×40, 5×110×35, 5×100×30: error_2 = 24-266 mHa → REJECTED

**Вывод**: ужатые шейпы не проходят порог. Нужен другой подход.

### Пайплайн баги
- `finish_shrunk.toml` имеет `passes = 3`, а polish_words.py принимает `--sweeps` → crash
- `finish_rm.py` ожидает выход `quantize_rm.py` (ключи: words, w, codes, coded), НЕ сырой NPZ

## Стратегия для 30×+

### Вариант 1: RM-пайплайн на оригинальном ahoirg
```bash
python quantize_rm.py ahoirg.npz rounded_rm.npz --brot 8
python finish_rm.py rounded_rm.npz output/ --target 19.98 --trials 6
```
RM-коды + refit_al + rmcode.build_family → потенциально 13-18× dfthcsos.

### Вариант 2: Новая факторизация (GPU training)
Полный `run.py` без `--start` — train с другим R, другими гиперпараметрами.
Если найти факторизацию с меньшим B×C при error_2 < 20 mHa → 20×+ dfthcsos.

### Вариант 3: Улучшение invsqrt
Текущий v34: 21.21×. Патченый gf2_lut.py (bilinear oversampling) может дать 22-23×.
Нужно протестировать на Kaggle (Numba + kickmix).
Команда сборки ultra_v3:
```bash
python ultra_v3.py ultra_v3_p_repro.kmb --wc2 8 --zgb 0 --mux-min 0 --nc0q1 16 --ntmpq1 3 --defer-c2ovf 1 --r1-blk 2blk --r1-anc 6 --cap-r1 0
```

## Kaggle аккаунт
- Username: altynkhan
- Kaggle API token: в переменной окружения (не хранить в коде!)

## Важно
- Каждый Kaggle запуск занимает ~1.5 часа. Не тратить запуски на непроверенные команды!
- Перед отправкой ячейки — проверять все CLI аргументы по исходникам
- GitHub PAT нужно обновить (старый мог утечь) — проверить на https://github.com/settings/tokens
