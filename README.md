# Training

Starter GCN baseline for the 12-hour Δtemperature forecasting task.

## Setup

```bash
pip install -r requirements.txt
```

Assumes processed data exists at `data/processed/{train,val,test}.pt`.
If not, run `python download_and_process.py` first.

## Usage

```bash
python train.py
```

With options:

```bash
python train.py --epochs 50 --lr 1e-3 --batch_size 8 --hidden 256
python train.py --device cuda:0 --amp
```

## Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--data_dir` | `data/processed` | Directory with `train.pt`, `val.pt`, `test.pt` |
| `--out_dir` | `checkpoints` | Where `best_model.pt` is saved |
| `--device` | `cuda` if available else `cpu` | Training device |
| `--epochs` | `30` | Number of training epochs |
| `--batch_size` | `4` | Batch size |
| `--lr` | `3e-4` | AdamW learning rate |
| `--hidden` | `128` | Hidden channel width |
| `--num_layers` | `4` | Number of GCN layers |
| `--dropout` | `0.1` | Dropout rate |
| `--num_workers` | `2` | DataLoader workers |
| `--amp` | off | Mixed-precision training (CUDA only) |

## Model

`WeatherGNN` — linear encoder → stacked residual `GCNConv` layers with LayerNorm + GELU → MLP decoder.

- Input: `x [N=2048, 69]` normalised node features
- Output: `y [N=2048, 13]` predicted 12h Δtemperature at 13 pressure levels (Kelvin)

## Training loop

- Loss: MSE on unnormalised Kelvin targets
- Optimizer: AdamW (`weight_decay=1e-5`)
- Scheduler: CosineAnnealingLR over `--epochs`
- Grad clipping at 1.0
- Best checkpoint (by val RMSE) saved to `checkpoints/best_model.pt`

## Output

After training, the script reloads the best checkpoint and prints:

- Overall test RMSE (leaderboard metric, in Kelvin)
- Per-pressure-level RMSE breakdown (50–1000 hPa)
