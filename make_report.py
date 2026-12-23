"""Build Project3_Report.pdf from the saved tables and figures.

    python make_report.py     # after run_experiments.py and analyze_results.py

Table values are read from results/*.csv. The discussion text quotes the
committed run, so update it if the experiments are changed.
"""

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph,
                                SimpleDocTemplate, Table, TableStyle)

from analyze_results import CONDITIONS, NAMES
from run_experiments import FRACTIONS, HEADS, ROOT

NAVY = colors.HexColor("#22344f")
TEAL = colors.HexColor("#12807a")
GREY = colors.HexColor("#6b7686")
WIDTH = letter[0] - 1.5 * inch
REPO = "https://github.com/noobacker/Deep-learning---Project-3-"


def style(name, size, leading, font="Helvetica", color=colors.black, **extra):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
                          textColor=color, **extra)


TITLE = style("title", 21, 25, "Helvetica-Bold", NAVY, spaceAfter=8)
H1 = style("h1", 13.5, 17, "Helvetica-Bold", TEAL, spaceBefore=9, spaceAfter=4)
H2 = style("h2", 11, 14, "Helvetica-Bold", TEAL, spaceBefore=5, spaceAfter=3)
BODY = style("body", 10, 13.6, spaceAfter=6)
SMALL = style("small", 8.3, 10.6, color=GREY, spaceAfter=8)
CELL = style("cell", 8.3, 10.2)
HEAD = style("head", 8.3, 10.2, "Helvetica-Bold", colors.white)

story = []


def heading(text, level=H1):
    story.append(CondPageBreak(1.1 * inch))
    story.append(Paragraph(text, level))


def para(text, kind=BODY):
    story.append(Paragraph(text, kind))


def table(rows, widths, caption):
    cells = [[Paragraph(str(v), HEAD if i == 0 else CELL) for v in row]
             for i, row in enumerate(rows)]
    t = Table(cells, colWidths=[w * WIDTH for w in widths])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#eef2f6")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(KeepTogether([t, Paragraph(caption, SMALL)]))


def figure(name, fraction, caption):
    path = ROOT / "figures" / name
    w, h = ImageReader(str(path)).getSize()
    width = fraction * WIDTH
    story.append(KeepTogether([Image(str(path), width, width * h / w),
                               Paragraph(caption, SMALL)]))


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(0.75 * inch, 0.45 * inch, "CS-GY 6953 | Project 3 | Fall 2026")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, str(doc.page))


def mean_sd(values):
    return f"{100 * values.mean():.1f} &plusmn; {100 * values.std():.1f}"


summary = pd.read_csv(ROOT / "results" / "summary.csv")
heads = pd.read_csv(ROOT / "results" / "projection_head.csv")
robust = pd.read_csv(ROOT / "results" / "robustness.csv")
percent = [f"{int(100 * f)}%" for f in FRACTIONS]

# ------------------------------------------------------------------ title
para("NYU TANDON SCHOOL OF ENGINEERING | CS-GY 6953 | FALL 2026", SMALL)
para("Label Efficiency and Augmentation Robustness in Small-Scale "
     "Self-Supervised Learning", TITLE)
para("<b>Sakshi Sawant</b> (sakshi03sawant) &nbsp;&nbsp; "
     "<b>Harshal Pimpalshende</b> (Noobacker)")
para("Deep Learning Project 3 | December 22, 2026", SMALL)
para(f'<b>Code repository:</b> <link href="{REPO}" color="#12807a">{REPO}</link>')

heading("Abstract")
para("We study whether a small contrastive model learns useful representations of "
     "handwritten digits when few labels are available. A SimCLR-style encoder, "
     "implemented from scratch in NumPy, is compared with supervised networks and a "
     "frozen random encoder over three seeds. We reproduce, in part, SimCLR's "
     "projection head finding: a head raised probe accuracy by 2.2 to 4.3 points over "
     "no head, but a nonlinear head was not clearly better than a linear one. "
     "Contrastive features beat random features at every label budget but never beat "
     "noise-augmented supervised training on clean images. Adding a local mask to "
     "contrastive views gave a small, seed-dependent robustness gain (46.4% to 48.2% "
     "under the strongest corruption). Supervised training with the same "
     "augmentations was far more robust (72.5%) than any contrastive model.")

heading("1. Research question and motivation")
para("Can contrastive learning reduce dependence on class labels, and does local "
     "masking improve the robustness of the learned representation? We hypothesized "
     "that (a) pretraining on all training images without labels helps when labels "
     "are scarce, (b) a projection head improves the representation beneath it, as "
     "reported for SimCLR, and (c) erasing a small patch makes the representation "
     "rely less on individual pixels, at some risk of removing informative strokes. "
     "The extension is the local mask.")

heading("2. Related work")
para("Chen et al. [1] introduced SimCLR, which matches two augmented views of an "
     "image while separating views of other images. They found that the composition "
     "of augmentations matters and that, on ImageNet, a nonlinear projection head "
     "beat a linear head by about 3 points and no head by more than 10. He et al. "
     "[2] proposed MoCo, a contrastive method that keeps a queue of negatives and so "
     "does not depend on large batches. Our negatives come from the batch, as in "
     "SimCLR.")
para("DeVries and Taylor [3] (Cutout) and Zhong et al. [4] (Random Erasing) showed "
     "that hiding image regions can regularize supervised networks and improve "
     "robustness to occlusion. We test the idea inside contrastive view generation "
     "at 8 x 8 resolution, where a 2 x 2 patch covers 6% of the image. To judge "
     "representations we follow linear probing [5]: the encoder is frozen and only a "
     "linear classifier is fitted.")

heading("3. Methodology and experimental setup")
para("The scikit-learn digits dataset [6] has 1,797 grayscale 8 x 8 images in ten "
     "classes, scaled to [0, 1]. A fixed stratified split gives 1,078 training, 359 "
     "validation and 360 test images. Only training images are used for fitting. "
     "Labelled subsets of 10%, 25%, 50% and 100% (109, 269, 538 and 1,078 images) are "
     "class balanced and nested within each seed. Validation accuracy is recorded "
     "but not used for tuning; no checkpoint or hyperparameter is chosen on test "
     "data.")
heading("3.1 Model and loss", H2)
para("The encoder maps 64 pixels to 128 ReLU units and then a 64-dimensional "
     "representation h. The default projection head maps h through 64 ReLU units to "
     "32 dimensions and is discarded after pretraining. A batch of B images gives 2B "
     "views. For view i with positive partner j, NT-Xent is the negative log of "
     "exp(sim(i,j)/T) divided by the sum of exp(sim(i,k)/T) over all k other than i, "
     "with cosine similarity and T = 0.2. Gradients are derived by hand and checked "
     "by finite differences.")
heading("3.2 Methods and training", H2)
table([["Method", "Training and evaluation"],
       ["Random frozen", "Untrained encoder + logistic regression"],
       ["SSL (3 policies)", "Contrastive pretraining on all training images; frozen "
        "encoder + logistic regression (C = 1)"],
       ["Supervised (3 policies)", "Encoder and 10-class head trained jointly on the "
        "labelled subset"],
       ["Head ablation", "SSL with shift + noise + mask using no head (loss on h), a "
        "linear head (64 to 32) or the nonlinear head"]], [.25, .75],
      "Table 1. Compared methods. SSL and supervised training use the same three "
      "augmentation policies.")
para("Policies are: Gaussian noise (standard deviation 0.08); a shift of up to one "
     "pixel (zero padded) plus noise; and shift, noise and a random 2 x 2 erasure. "
     "Neural training uses Adam (learning rate 0.001), 100 epochs and batches of at "
     "most 128. Seeds 11, 22 and 33 vary initialization and the labelled subset.")
figure("views.png", .8, "Figure 1. One training digit under each augmentation policy.")

heading("4. Experiment 1: Label efficiency")
rows = [["Method"] + percent]
for name, label in NAMES.items():
    s = summary[summary.method == name].sort_values("labeled_fraction")
    rows.append([label] + [f"{100 * m:.1f} &plusmn; {100 * d:.1f}"
                           for m, d in zip(s.test_mean, s.test_sd)])
table(rows, [.36, .16, .16, .16, .16],
      "Table 2. Clean test accuracy (%), mean &plusmn; sample standard deviation over "
      "three seeds.")
figure("label_budget.png", .82,
       "Figure 2. Label budget against clean test accuracy.")
para("At 10% labels, noise-only SSL reached 90.1% against 86.8% for random features, "
     "a 3.3 point gain, and every SSL policy beat random features at every budget. "
     "Noise-only supervised training was still ahead of all SSL models at all four "
     "budgets (91.5% at 10%, 97.1% at 100%). The hypothesis that SSL helps is "
     "therefore supported only relative to untrained features, not relative to "
     "supervised training.")
para("The added shift + noise supervised control shows where the supervised clean "
     "accuracy cost comes from. Below 100% labels, adding translation alone already "
     "dropped accuracy to about the level of the full policy (86.9% against 88.5% at "
     "25%), so translation, not masking, explains most of the loss. At 100% labels "
     "masking cost a further 1.7 points (93.1% to 91.4%).")

heading("5. Experiment 2: Projection head (reproduction)")
rows = [["Projection head"] + percent]
for head in HEADS:
    rows.append([head.capitalize()] + [
        mean_sd(heads[(heads["head"] == head)
                      & (heads.labeled_fraction == f)].test_accuracy)
        for f in FRACTIONS])
table(rows, [.36, .16, .16, .16, .16],
      "Table 3. Probe accuracy on h (%) after SSL with shift + noise + mask.")
figure("projection_head.png", .8,
       "Figure 3. Effect of the projection head at each label budget.")
para("Removing the head lowered mean accuracy at every budget, by 2.2 to 4.3 points, "
     "which agrees in direction with SimCLR, although the effect is far smaller than "
     "the more than 10 points reported on ImageNet. The second part of the finding "
     "did not reproduce clearly: linear and nonlinear heads differed by less than 0.5 "
     "points, within seed variation; the largest gap, 0.46 points, was at 100% "
     "labels. Possible reasons are the very small images, encoder and class "
     "count; we did not test these explanations, and T was not tuned separately for "
     "each head.")

heading("6. Experiment 3: Augmentation ablation and robustness")
figure("loss.png", .8,
       "Figure 4. Training NT-Xent loss, mean and standard deviation over seeds.")
para("All three objectives decreased: noise-only from 3.65 to 1.51, shift + noise "
     "from 5.35 to 2.53 and the masked policy from 5.40 to 3.24 (epoch 1 to 100). "
     "Losses are not comparable as quality measures because the positive pairs differ "
     "in difficulty. Saved models were then tested, without updates, on corrupted "
     "copies of the test images; every method sees the same copy for a given seed.")
rows = [["Method (25% labels)"] + list(CONDITIONS.values())]
at25 = robust[robust.labeled_fraction == .25]
for name, label in NAMES.items():
    rows.append([label] + [
        f"{100 * at25[(at25.method == name) & (at25.test_condition == c)].accuracy.mean():.1f}"
        for c in CONDITIONS])
table(rows, [.36, .14, .14, .16, .20],
      "Table 4. Mean test accuracy (%) on clean and corrupted images, 25% labels.")
figure("robustness.png", .85,
       "Figure 5. Corruption comparison at 25% labels; bars show one standard "
       "deviation.")
para("<b>Contrastive models.</b> Under the strongest corruption, accuracy rose from "
     "31.9% (noise only) to 46.4% with translation and 48.2% with masking added. "
     "Translation therefore gives most of the gain (14.5 of 16.3 points). The mask's "
     "paired gains over shift + noise for seeds 11, 22 and 33 were 2.2, 3.1 and 0.3 "
     "points, and it lowered clean accuracy from 93.3% to 91.9%. With three seeds "
     "this is a description, not a statistically established effect.")
para("<b>Supervised models.</b> Supervised training with shift augmentation reached "
     "81.9% under shift + noise, against 54.0% for the best SSL model. Masking during "
     "training raised accuracy on masked test images from 69.5% to 72.5%. A linear "
     "probe on frozen contrastive features did not turn the invariance encouraged by "
     "the loss into comparable classification robustness.")

heading("7. Failure analysis")
para("We compare the masked SSL model with the noise-only supervised model at 25% "
     "labels, pooling clean test predictions over all three seeds.")
figure("confusion.png", .95,
       "Figure 6. Confusion counts summed over three seeds (105 to 111 predictions "
       "per digit).")
para("Digit 8 is the hardest class for both models, with an error rate of 31.4% for "
     "SSL and 19.0% for supervised training. Digit 1 comes next for SSL (15.3% "
     "against 8.1%). These two classes account for much of the clean accuracy gap. "
     "At 8 x 8 resolution the loops of an 8 and the single stroke of a 1 leave "
     "little detail, and random erasure or shifts during pretraining may remove it, "
     "but we did not run a per-class ablation to establish the cause.")
figure("errors.png", .8,
       "Figure 7. Seed 11 disagreements, first four in test order. Top: SSL wrong, "
       "supervised right. Bottom: the reverse.")

heading("8. Discussion")
para("Hypothesis (a) was supported against random features only. Hypothesis (b) was "
     "supported for having a head, but not for preferring a nonlinear one. "
     "Hypothesis (c) received weak support: the mask added about 1.8 points of "
     "robustness, cost 1.4 points of clean accuracy at 25% labels and did almost "
     "nothing for one seed. The clearest practical lesson is that, on this dataset, "
     "augmenting the supervised objective directly bought much more robustness than "
     "building the same augmentations into contrastive pretraining.")
heading("Limitations", H2)
para("The data are tiny digits, not natural images, and the network has no "
     "convolutions, batch normalization or large-scale training. SSL uses extra "
     "unlabelled images and optimization steps, so compute is not matched. Supervised "
     "runs at small budgets also take fewer gradient steps. There is one data split "
     "and three seeds. Temperature, learning rate and epochs were not tuned. The test "
     "corruptions mirror the training augmentations, so the results say nothing about "
     "other kinds of corruption.")
heading("Reproducibility", H2)
para("Results were produced with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0 on "
     "the CPU of an Apple M4 Mac. The repository holds the code, split indices, "
     "saved models, per-image predictions, result tables and this report's build "
     "script. The analysis reloads all 84 main models and checks that they reproduce "
     "their recorded test predictions. Accuracy can differ by a test image or two "
     "across operating systems and linear algebra libraries.")

heading("Team contributions")
para("Sakshi Sawant (50%): literature review, coding and review of the noise, "
     "translation and masking augmentation pipeline, ablation and robustness "
     "analysis, and preparation of figures and result interpretation. Harshal "
     "Pimpalshende (50%): research question and experimental design, coding and "
     "review of the SimCLR encoder, projection head, NT-Xent loss and supervised "
     "baseline, data partitioning, evaluation protocol and reproducibility checks. "
     "Both contributed to code review, result verification and the final report.")
para("<b>Acknowledgment:</b> Coding LLM assistance was used for implementation, "
     "execution of experiments, and report drafting. The reported values were "
     "obtained from actual program runs.")

heading("References")
for ref in [
    "[1] Chen, T., Kornblith, S., Norouzi, M., Hinton, G. (2020). A Simple Framework "
    "for Contrastive Learning of Visual Representations. ICML. arXiv:2002.05709.",
    "[2] He, K., Fan, H., Wu, Y., Xie, S., Girshick, R. (2020). Momentum Contrast for "
    "Unsupervised Visual Representation Learning. CVPR. arXiv:1911.05722.",
    "[3] DeVries, T., Taylor, G. W. (2017). Improved Regularization of Convolutional "
    "Neural Networks with Cutout. arXiv:1708.04552.",
    "[4] Zhong, Z., Zheng, L., Kang, G., Li, S., Yang, Y. (2020). Random Erasing Data "
    "Augmentation. AAAI. arXiv:1708.04896.",
    "[5] Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear "
    "classifier probes. arXiv:1610.01644.",
    "[6] scikit-learn documentation, load_digits. scikit-learn.org/stable/modules/"
    "generated/sklearn.datasets.load_digits.html.",
]:
    para(ref, SMALL)

SimpleDocTemplate(
    str(ROOT / "Project3_Report.pdf"), pagesize=letter,
    leftMargin=.75 * inch, rightMargin=.75 * inch,
    topMargin=.7 * inch, bottomMargin=.7 * inch,
    title="Label Efficiency and Augmentation Robustness in Small-Scale SSL",
    author="Sakshi Sawant; Harshal Pimpalshende",
).build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote Project3_Report.pdf")
