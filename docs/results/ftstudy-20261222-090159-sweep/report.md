# LoRA sweep `ftstudy-20261222-090159-sweep`

Grid search over lr, r; 12 trials scored on the validation split (test splits untouched).

![Sweep](sweep.png)

| Trial | lr | r | Val accuracy | Epochs |
|---|---|---|---:|---:|
| 11 | 0.001 | 32 | 90.8% | 3 |
| 10 | 0.001 | 16 | 82.5% | 3 |
| 9 | 0.001 | 8 | 81.7% | 3 |
| 7 | 0.0003 | 16 | 27.5% | 3 |
| 8 | 0.0003 | 32 | 24.2% | 3 |
| 6 | 0.0003 | 8 | 20.0% | 3 |
| 5 | 0.0001 | 32 | 7.5% | 3 |
| 4 | 0.0001 | 16 | 6.7% | 3 |
| 3 | 0.0001 | 8 | 5.8% | 3 |
| 0 | 5e-05 | 8 | 4.2% | 3 |
| 1 | 5e-05 | 16 | 3.3% | 3 |
| 2 | 5e-05 | 32 | 3.3% | 3 |

Best: `{'lr': 0.001, 'r': 32}`. Use it with `ftstudy study -c <config> --lora-from ftstudy-20261222-090159-sweep`.
