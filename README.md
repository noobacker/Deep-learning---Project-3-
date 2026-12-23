# Small-scale SimCLR: label efficiency and augmentation robustness

NYU CS-GY 6953, Deep Learning Project 3, Fall 2026

Team: Sakshi Sawant (sakshi03sawant), Harshal Pimpalshende (Noobacker). Team-declared contribution share: 50% each.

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
python make_report.py
```

On Windows replace the activation command with `.venv\Scripts\activate`. Training and analysis write to the included results, checkpoints and figures directories. Reruns overwrite existing outputs. Accuracy and loss may differ slightly across BLAS implementations. The committed run used an Apple M4 Mac (CPU only, one BLAS thread), Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. Runtime values are machine-dependent. The full run takes about a minute or two on that machine. `make_report.py` also needs `reportlab`, listed in requirements.txt.

## Experiment protocol

- Fixed stratified split: 1,078 training, 359 validation, 360 test images. Random state 2026. The source dataset is the subset distributed by scikit-learn, not the original official UCI train/test protocol.
- Three seeds: 11, 22, 33. Label subsets are nested and class-stratified: 109, 269, 538 and 1,078 labels.
- Encoder: 64 -> 128 (ReLU) -> 64; projection: 64 -> 64 (ReLU) -> 32. The projector is discarded for evaluation. NT-Xent temperature 0.2.
- Independent Gaussian noise (standard deviation 0.08), integer shifts (-1 to +1 pixels, zero padding), and the proposed 2 x 2 mask.
- Three contrastive configurations, three supervised augmentation controls and a random frozen encoder control. All SSL runs use the same training images without class labels. A regularized multinomial logistic regression with C=1 is fitted on frozen features. Supervised models use the same encoder with a 10-class head trained jointly.
- Adam, learning rate 0.001, 100 epochs in both regimes, batch size at most 128. No hyperparameter or checkpoint selection on the test set. Validation results are reported; the final epoch is evaluated.
- Clean accuracy, macro F1 and per-seed results are saved. An additional held-out corruption test compares the same transformed images across methods. The confusion matrices and per-digit error rates pool all three seeds at a 25% label budget; example images are from seed 11.
- Projection head ablation (a partial reproduction of SimCLR): no head, linear head and nonlinear head, using the shift + noise + mask policy.

The regimes have equal encoder size and labeled training sets, but SSL uses additional unlabeled training images and additional optimization steps. This compares the practical label-limited settings, not a compute-matched training protocol.

## Main results

- **Projection head (SimCLR reproduction, partial):** having a head raised mean probe accuracy by 2.2 to 4.3 points over no head. A nonlinear head was not clearly better than a linear one (gaps under 0.5 points).
- **Label efficiency:** every contrastive policy beat random frozen features, but noise-augmented supervised training stayed ahead on clean images at all four label budgets.
- **Masking extension (25% labels, strongest corruption):** 31.9% with noise-only SSL, 46.4% with shift + noise, 48.2% with shift + noise + mask. The mask's paired gains were 2.2, 3.1 and 0.3 points across seeds, and clean accuracy fell from 93.3% to 91.9%.
- **Supervised augmentation** was far more robust than any contrastive model (72.5% under the strongest corruption).

## Repository contents

| Path | Purpose |
|---|---|
| run_experiments.py | Data split, augmentation, model and optimizer, contrastive and supervised training, evaluation |
| analyze_results.py | Summary tables, checkpoint verification, robustness evaluation and figure creation |
| make_report.py | Builds the PDF report from the saved tables and figures |
| tests/test_math.py | Numerical gradient, split, subset and augmentation checks |
| results/projection_head.csv | Projection head ablation |
| results/per_digit_errors.csv | Error rate by digit |
| results/metrics.csv | 84 main results, validation and test metrics |
| results/predictions.csv | Per-sample clean test predictions |
| results/robustness.csv | 336 evaluation rows across clean and three corruption conditions |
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
2. He, K. et al. (2020). Momentum Contrast for Unsupervised Visual Representation Learning. CVPR. https://arxiv.org/abs/1911.05722
3. DeVries, T., Taylor, G. W. (2017). Improved Regularization of Convolutional Neural Networks with Cutout. https://arxiv.org/abs/1708.04552
4. Zhong, Z. et al. (2020). Random Erasing Data Augmentation. AAAI. https://arxiv.org/abs/1708.04896
5. Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. https://arxiv.org/abs/1610.01644
6. scikit-learn documentation, load_digits. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## Acknowledgment

Coding LLM assistance was used in preparing the implementation, running the experiments and drafting the report. The recorded results are from executed experiments, not illustrative numbers. No external SimCLR implementation was copied.
