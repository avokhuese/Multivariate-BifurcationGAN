# Multivariate BifurcationGAN

A GAN for **multivariate time-series augmentation** whose generator follows **Hopf-bifurcation dynamics**: a learnable bifurcation parameter lets the model represent both steady and oscillatory regimes. This repository benchmarks it against standard GAN baselines on 15 datasets from the [aeon](https://www.aeon-toolkit.org/) archive.

## Models

| Model | Role |
|---|---|
| **BifurcationGAN** | Proposed: Hopf-bifurcation dynamics in the generator |
| Vanilla GAN, WGAN, WGAN-GP | GAN baselines |
| TTS-GAN | Time-series GAN baseline |

Datasets: BasicMotions, EigenWorms, Epilepsy, ERing, FingerMovements, HandMovementDirection, Handwriting, Heartbeat, JapaneseVowels, Libras, Lightning7, LSST, MotorImagery, NATOPS, Plane.

## Quick start

```bash
git clone https://github.com/avokhuese/Multivariate-BifurcationGAN.git
cd Multivariate-BifurcationGAN
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python test_bifurcation_gan_minimal.py          # ~1 min smoke test on synthetic data
python run_multivariate.py --list                 # available datasets and models
python run_multivariate.py --mode train --dataset BasicMotions --model bifurcation_gan --epochs 100
python main_multivariate_pipeline.py           # full benchmark (hours)
```

`run_multivariate.py --help` lists the other modes (evaluation, ablation, visualisation, export).

## Repository layout

| File | Purpose |
|---|---|
| `config_multivariate.py` | Datasets, architecture and training settings |
| `models_multivariate.py`, `baseline_models_multivariate.py` | BifurcationGAN and baselines |
| `gan_framework_multivariate.py` | Training framework |
| `data_loader_multivariate*.py` | aeon loading, cleaning and windowing |
| `evaluation_multivariate.py` | FID, MMD, precision/recall and quality metrics |
| `main_multivariate_pipeline.py`, `run_multivariate.py` | Benchmark pipeline and CLI |

## Results

Mean of 5 runs per model and dataset, from `results/benchmark_summary.csv` (best per row in bold). FID and precision/recall are in the same file.

MMD (lower is better)

| Dataset | Vanilla GAN | WGAN | WGAN-GP | TTS-GAN | **BifurcationGAN** |
|---|---|---|---|---|---|
| BasicMotions | 0.101 | 0.094 | 0.085 | 0.061 | **0.010** |
| ERing | **0.036** | 0.581 | 0.303 | 0.175 | 0.042 |
| EigenWorms | **0.007** | 0.284 | 0.265 | 0.219 | 0.082 |
| Epilepsy | **0.013** | 0.336 | 0.043 | 0.144 | 0.020 |
| FingerMovements | **0.000** | 0.010 | 0.017 | 0.107 | 0.001 |
| HandMovementDirection | **0.028** | 0.401 | 0.092 | 0.213 | 0.119 |
| Handwriting | 0.022 | 0.060 | 0.100 | 0.094 | **0.000** |
| Heartbeat | 0.028 | **0.002** | 0.186 | 0.187 | 0.138 |
| JapaneseVowels | **0.000** | 0.000 | 0.065 | 0.000 | 0.000 |
| LSST | **0.051** | 0.451 | 0.351 | 0.258 | 0.371 |
| Libras | **0.004** | 0.267 | 0.090 | 0.173 | 0.110 |
| Lightning7 | 0.072 | 0.248 | 0.233 | 0.206 | **0.037** |
| MotorImagery | 0.037 | 0.345 | 0.056 | 0.088 | **0.004** |
| NATOPS | **0.000** | 0.000 | 0.000 | 0.000 | 0.000 |
| Plane | **0.000** | 0.000 | 0.040 | 0.055 | 0.000 |
| *Mean* | *0.027* | *0.205* | *0.128* | *0.132* | *0.062* |

Quality score (higher is better)

| Dataset | Vanilla GAN | WGAN | WGAN-GP | TTS-GAN | **BifurcationGAN** |
|---|---|---|---|---|---|
| BasicMotions | **0.647** | 0.622 | 0.640 | 0.643 | 0.646 |
| ERing | 0.618 | **0.664** | 0.657 | 0.656 | 0.654 |
| EigenWorms | 0.642 | 0.659 | **0.671** | 0.620 | 0.653 |
| Epilepsy | 0.593 | 0.644 | 0.627 | 0.656 | **0.658** |
| FingerMovements | 0.591 | 0.606 | 0.634 | **0.660** | 0.623 |
| HandMovementDirection | 0.598 | 0.629 | 0.640 | **0.649** | 0.644 |
| Handwriting | 0.600 | 0.621 | 0.634 | **0.654** | 0.644 |
| Heartbeat | 0.643 | 0.629 | 0.669 | **0.673** | 0.666 |
| JapaneseVowels | 0.609 | 0.604 | **0.644** | 0.634 | 0.635 |
| LSST | 0.655 | **0.681** | 0.660 | 0.620 | 0.655 |
| Libras | 0.553 | 0.628 | 0.623 | **0.673** | 0.671 |
| Lightning7 | 0.645 | 0.652 | 0.666 | **0.672** | 0.655 |
| MotorImagery | 0.603 | 0.660 | 0.633 | **0.667** | 0.614 |
| NATOPS | 0.580 | 0.593 | 0.633 | **0.636** | 0.632 |
| Plane | 0.594 | 0.611 | 0.632 | **0.665** | 0.601 |
| *Mean* | *0.611* | *0.634* | *0.644* | *0.652* | *0.643* |

## The BifurcationGAN family

| Repository | What it contains |
|---|---|
| [Oscillatory-BifurcationGAN](https://github.com/avokhuese/Oscillatory-BifurcationGAN) | OB-GAN (coupled oscillators + Hopf dynamics), 6 baselines, ablation and training-dynamics studies |
| [Univariate-BifurcationGAN](https://github.com/avokhuese/Univariate-BifurcationGAN) | BifurcationGAN benchmark on 15 univariate aeon datasets, incl. a Diffusion-TS comparison |
| [Multivariate-BifurcationGAN](https://github.com/avokhuese/Multivariate-BifurcationGAN) | BifurcationGAN benchmark on 15 multivariate aeon datasets |
| [bifurcationGAN](https://github.com/avokhuese/bifurcationGAN) | Original exploratory notebook and pretrained weights |

## Citation

```bibtex
@article{victor2025bifurcationgan,
  title  = {BifurcationGAN: Dynamical Systems-Inspired Generative Models for Robust Time-Series Augmentation},
  author = {Victor, Alexander Okhuese and Ali, Muhammad Intizar},
  year   = {2025}
}

@article{aeon24jmlr,
  author  = {Middlehurst, Matthew and others},
  title   = {aeon: a Python Toolkit for Learning from Time Series},
  journal = {Journal of Machine Learning Research},
  year    = {2024}, volume = {25}, number = {289}
}
```

## Commercial use

The code is released under the licence in this repository. For production use (hosted training, a maintained Python package, privacy/fidelity reporting, or a paid pilot on your own data), contact the author via the [GitHub profile](https://github.com/avokhuese).

Licence: MIT (see `Licence.txt`).
