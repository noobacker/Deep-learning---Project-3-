# Small-scale SimCLR: label efficiency and augmentation robustness

NYU CS-GY 6953, Deep Learning Project 3, Fall 2026

Team: Sakshi Sawant (Sakshi3003), Harshal Pimpalshende (Noobacker). Team-declared contribution share: 50% each.

### Team contributions

- Sakshi Sawant (50%): literature review, coding and review of the noise, translation and masking augmentation pipeline, ablation and robustness analysis, and preparation of figures and result interpretation.
- Harshal Pimpalshende (50%): research question and experimental design, coding and review of the SimCLR encoder, projection head, NT-Xent loss and supervised baseline, data partitioning, evaluation protocol and reproducibility checks.
- Shared contributions: code review, result verification and final report.

## Research question

Can a small contrastive encoder learn useful digit representations with limited labels, and does local patch masking change the trade-off between clean accuracy and robustness to image perturbations?

This is a CPU-scale adaptation of SimCLR, not a reproduction of ImageNet accuracy. The project uses the packaged scikit-learn digits dataset (1,797 grayscale 8 x 8 images) and a manually differentiated two-layer MLP. No external dataset download, pretrained weights, GPU, API key or paid service is required.

## Reproduce everything

Use Python 3.12. The exact tested package versions are in requirements.txt.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py
python analyze_results.py
```

On Windows replace the activation command with `.venv\Scripts\activate`. Training and analysis write to the included results, checkpoints and figures directories. Reruns overwrite existing outputs. Accuracy and loss may differ slightly across BLAS implementations. The project's CPU run used one BLAS thread, no GPU, Python 3.12.16, NumPy 2.3.5 and scikit-learn 1.8.0. Runtime values are machine-dependent.

## Experiment protocol

- Fixed stratified split: 1,078 training, 359 validation, 360 test images. Random state 2026. The source dataset is the subset distributed by scikit-learn, not the original official UCI train/test protocol.
- Three seeds: 11, 22, 33. Label subsets are nested and class-stratified: 109, 269, 538 and 1,078 labels.
- Encoder: 64 -> 128 (ReLU) -> 64; projection: 64 -> 64 (ReLU) -> 32. The projector is discarded for evaluation. NT-Xent temperature 0.2.
- Independent Gaussian noise (standard deviation 0.08), integer shifts (-1 to +1 pixels, zero padding), and the proposed 2 x 2 mask.
- Three contrastive configurations, two supervised augmentation controls and a random frozen encoder control. All SSL runs use the same training images without class labels. A regularized multinomial logistic regression with C=1 is fitted on frozen features. Supervised models use the same encoder with a 10-class head trained jointly.
- Adam, learning rate 0.001, 100 epochs in both regimes, batch size at most 128. No hyperparameter or checkpoint selection on the test set. Validation results are reported; the final epoch is evaluated.
- Clean accuracy, macro F1 and per-seed results are saved. An additional held-out corruption test compares the same transformed images across methods. Errors are shown for seed 11 at a 25% label budget.

The regimes have equal encoder size and labeled training sets, but SSL uses additional unlabeled training images and additional optimization steps. This compares the practical label-limited settings, not a compute-matched training protocol.

## Main result

At a 25% label budget, accuracy under the strongest held-out corruption was 31.7% with noise-only SSL, 46.1% with shift + noise, and 48.1% with shift + noise + masking. Most of the 16.5 percentage point gain was attributable to translation (about 14.4 points); masking added only about 2.0 points. Clean accuracy decreased from 93.2% to 92.1% when masking was added. The paired improvements were 2.8, 3.3 and 0.0 points across seeds 11, 22 and 33. These are descriptive means from three seeds, not a statistically established improvement.

## Repository contents

| Path | Purpose |
|---|---|
| run_experiments.py | Data split, augmentation, model and optimizer, contrastive and supervised training, evaluation |
| analyze_results.py | Summary tables, checkpoint verification, robustness evaluation and figure creation |
| tests/test_math.py | Numerical gradient, split, subset and augmentation checks |
| results/metrics.csv | 72 main results, validation and test metrics |
| results/predictions.csv | Per-sample clean test predictions |
| results/robustness.csv | 288 evaluation rows across clean and three corruption conditions |
| results/summary.csv | Means, standard deviations and macro F1 by condition |
| results/ssl_history.csv | Pretraining loss by epoch and seed |
| results/config.json | Exact configuration and environment |
| results/*indices.npz, labels_*.npy | Split and label-subset indices |
| results/error_examples.csv | Sample-level errors used in the report |
| checkpoints/ | Actual trained encoder, projector, classifier and probe parameters |
| figures/ | Reproducible plots |
| Project3_Report.pdf | Written report |

Data are loaded from the installed scikit-learn package rather than redistributed.

## References

1. Chen, T., Kornblith, S., Norouzi, M., Hinton, G. (2020). A Simple Framework for Contrastive Learning of Visual Representations. ICML, PMLR 119, 1597-1607. https://proceedings.mlr.press/v119/chen20j.html
2. scikit-learn documentation, load_digits. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## Acknowledgment

Coding LLM assistance was used in preparing the implementation, running the experiments and drafting the report. The recorded results are from executed experiments, not illustrative numbers. No external SimCLR implementation was copied.
