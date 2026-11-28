# Milestone 32.86114 reference

This directory holds an unmodified local copy of Cosmorin's public Kaggle
notebook, `qcc-32-86114-milestone-reproduction.ipynb`. It is a reproducibility
carrier, not an optimizer: it reads the public `rithvikredrouthu/qcc-milestone-set`
dataset, validates each carried file by SHA-256, creates `submission.zip`, and
optionally runs the official verifiers.

The notebook declares the following public-reference scores:

| Task | Cost (salt `""`) | Qubits |
| --- | ---: | ---: |
| invsqrt | 60,955.33 | 37 |
| dqi | 3.094490e11 | 890 |
| dfthcsos | 253,286,626.96 | 405 |
| Geometric score | 32.91138 | |

The public leaderboard result is 32.86114 under the host's salt.

## Fetching the carried artifacts

The project virtual environment contains the Kaggle CLI. Create a Kaggle API
token in your Kaggle account and save the downloaded `kaggle.json` as
`./.kaggle/kaggle.json` (this directory is ignored by Git). Then run from the
repository root:

```powershell
$env:KAGGLE_CONFIG_DIR = (Join-Path (Get-Location) '.kaggle')
.\.venv\Scripts\kaggle.exe datasets download rithvikredrouthu/qcc-milestone-set --unzip --path Qkaggler/reference/milestone_32_86114/data
```

The locally downloaded dataset may instead live at `Qkaggler/data/`; the
materializer below uses that as its default. Both dataset locations are ignored
by Git.

Do not replace the repository's current `submission/` with those files without
first checking the dataset `LICENSE` and `NOTICE`. The notebook itself performs
the authoritative SHA-256 validation before writing a submission archive.

## Local notebook run

Once the public dataset and the official competition data are present locally,
set `NB_INPUT_ROOT`, `NB_WORK`, and optionally `NB_COMP_ROOT` to their local
paths before running the notebook. Keep `RUN_VERIFY = True` when validating a
reference reproduction.

## Materialize the reference submission

After downloading the public dataset, run:

```powershell
.\.venv\Scripts\python.exe Qkaggler/reference/milestone_32_86114/install_reference.py
```

It checks every carried file and every selected circuit file against
`MANIFEST.sha256`, writes a Kaggle-ready `work/submission.zip`, and extracts
the compact `work/final/dfthcsos/` circuit family as the chemistry
optimisation seed. Add
`--label d` for the alternative DQI circuit, `--extract-all` to unpack every
circuit for inspection, or `--force` to regenerate the ignored artifacts.
