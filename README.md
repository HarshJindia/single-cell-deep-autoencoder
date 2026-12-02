# Single-cell deep autoencoder

**Deep learning · representation learning · donor-aware validation · NumPy**

A fully connected autoencoder implemented from scratch to explore single-cell dimensionality reduction. The model uses a four-layer neural network, explicit backpropagation and mini-batch Adam. A deterministic synthetic count dataset makes the workflow reproducible without private data or external downloads.

![Autoencoder learning and held-out evaluation](examples/output/overview.svg)

## Design

```text
48 input features → 32 hidden units → 8 latent units → 32 hidden units → 48 reconstructed features
```

The hidden encoder and decoder layers use tanh activations; the bottleneck and reconstructed output are linear. The model minimizes mean squared reconstruction error in standardized log-normalized expression space. Training stops based on validation loss and restores the best validation checkpoint.

## Data and evaluation

Simulated count data include 1,440 synthetic cells, four arbitrary class labels, 48 features and 12 simulated donors. No real patient data, biomarker claims or experimental sequences are included.

| Split | Cells | Donors |
| --- | ---: | ---: |
| Train | 960 | 8 |
| Validation | 240 | 2 |
| Test | 240 | 2 |

The donor partitions are mutually exclusive. Feature standardization, PCA and the downstream logistic probe are fitted using training donors only; the validation donors select the autoencoder checkpoint, and test donors remain held out. The PCA baseline has the same latent dimensionality as the neural network.

## Recorded results

| Model | Latent dimensions | Held-out reconstruction MSE ↓ | Held-out probe balanced accuracy ↑ |
| --- | ---: | ---: | ---: |
| Deep autoencoder | 8 | 0.7159 | 0.7737 |
| PCA | 8 | 0.7118 | 0.8125 |

The autoencoder learned a compressed nonlinear representation, but PCA slightly outperformed it on reconstruction MSE and downstream balanced accuracy in this simulated example. This is why the project retains an equivalent-dimensional linear baseline rather than assuming that a neural network will always improve the result. The two held-out simulated donors do not establish generalization to real biological cohorts.

## Quick start

```bash
git clone https://github.com/HarshJindia/single-cell-deep-autoencoder.git
cd single-cell-deep-autoencoder
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_demo.py --out results
```

- `autoencoder.py`: forward passes, analytic gradients, Adam updates and validation-based early stopping.
- `run_demo.py`: synthetic count generation, donor split, training and PCA comparison.
- `tests/`: finite-difference gradient check, donor split validation, loss reduction and zero-library QC.
- `examples/output/`: actual training history, quantitative evaluation, split summary and overview figure.

All four unit tests passed and the demonstration completed in the local Python environment. No deep-learning framework is required; this implementation is NumPy-based rather than PyTorch or TensorFlow.
