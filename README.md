# AFGCL: Adaptive Fusion Graph Contrastive Learning for Recommendation

PyTorch implementation of **AFGCL** (Adaptive Fusion Graph Contrastive Learning) for collaborative filtering recommendation.

## Requirements

- Python 3.9+
- PyTorch 2.1+
- NumPy 1.24+
- SciPy 1.10+

## Quick Start

Train and evaluate AFGCL on each dataset:

```bash
# Yelp2018
python3 main.py --dataset yelp2018 --gpu 0 --seed 2023

# Amazon-book
python3 main.py --dataset amazon-book --gpu 0 --seed 2023
```

Optional CLI overrides:
- `--t`: contrastive temperature $\tau$
- `--ssl_lambda`: contrastive loss weight $\lambda_1$
- `--learn_rate`: base learning rate
- `--log`: custom log filename (saved under `log/AFGCL/<dataset>/`)
- `--cpu`: run on CPU
