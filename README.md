# PCTQNet

PCTQNet is a multivariate time series forecasting model that combines phase-calibrated cross-variable attention (PCTQ-Attn) with a cycle-aware prediction residual.

## Setup

Use Python 3.10–3.12 and install the dependencies:

```sh
python -m pip install -r requirements.txt
```

## Data

Download the [benchmark datasets](https://drive.google.com/file/d/1bNbw1y8VYp-8pkRTqbjoW-TA-G8T0EQf/view) and place the data files directly in `dataset/`. The expected filenames are listed in the [dataset scripts](scripts/PCTQNet).

## Forecasting experiments

From the repository root, run the full suite or select a dataset:

```sh
sh run_main.sh
# Or run ETTh1 only.
sh scripts/PCTQNet/etth1.sh
```

On Windows, run the shell scripts from Git Bash or WSL. Test MSE and MAE are written to `result.txt`.

## PCTQ-Attn plugin

[PCTQPlugin.py](models/PCTQPlugin.py) provides reusable PCTQ-Attn and cycle prior modules. This repository includes integrations with DLinear, PatchTST, and iTransformer. Run the plugin experiments with:

```sh
bash scripts/Ablation/PluginGeneralization.sh
```

## License

Based on [TQNet](https://github.com/ACAT-SCUT/TQNet). See [LICENSE](LICENSE) for the Apache 2.0 license.
