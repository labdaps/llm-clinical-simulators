"""Knowledge-only simulator of breast-mass fine-needle aspirates (digitised nuclear features).

Usage:  python simulador.py N saida.csv

Generative structure (all parameters come from clinical/cytopathology knowledge only):

  patient age  ->  latent lesion class  ->  latent atypia (continuous, within class)
                                     |               |
                                     v               v
        latent nuclear factors: SIZE, SHAPE (contour irregularity), CHROMATIN, PLEOMORPHISM
        technical latents:      number of nuclei outlined, stain/contrast, focus
                                     |
                                     v
        per-image "mean" features -> "error" (SE over nuclei) -> "worst" (mean of 3 largest)

  outcome (1 = malignant) ~ Bernoulli( sigmoid( class logit + slope * atypia ) )

Lesion classes:
  0 fibroadenoma, 1 fibrocystic change / other non-proliferative benign,
  2 proliferative benign (papilloma, hyperplasia, atypia; a minority prove malignant),
  3 low/intermediate-grade carcinoma (incl. lobular, tubular: small, fairly uniform nuclei),
  4 high-grade carcinoma (large, pleomorphic, irregular nuclei).
"""

import csv
import math
import sys

import numpy as np

SEED = 20261017

COLUMNS = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
    "mean fractal dimension", "radius error", "texture error", "perimeter error", "area error",
    "smoothness error", "compactness error", "concavity error", "concave points error",
    "symmetry error", "fractal dimension error", "worst radius", "worst texture",
    "worst perimeter", "worst area", "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension", "outcome",
]

# --- latent lesion class -------------------------------------------------------------------
# baseline multinomial logits at age 50 and per-decade age slopes (fibroadenoma: young women;
# carcinoma: rises with age; fibrocystic change: peri-menopausal)
CLASS_LOGIT0 = np.array([0.00, -0.25, -1.00, -0.42, -0.50])
CLASS_AGE_SLOPE = np.array([-0.55, -0.10, 0.05, 0.30, 0.30])  # per 10 years

# class means of the latent nuclear factors [size, shape, chromatin, pleomorphism]
CLASS_FACTOR_MEAN = np.array([
    [-0.55, -0.55, -0.50, -0.50],   # fibroadenoma
    [-0.70, -0.70, -0.60, -0.60],   # fibrocystic / non-proliferative
    [-0.10, -0.20, -0.10, 0.00],    # proliferative benign
    [0.55, 0.70, 0.50, 0.40],       # low/intermediate-grade carcinoma
    [1.60, 1.45, 0.90, 1.30],       # high-grade carcinoma
])
# outcome logit by class at atypia = 0, and slope on atypia
CLASS_OUTCOME_LOGIT = np.array([-5.5, -5.0, -1.4, 3.6, 5.5])
OUTCOME_ATYPIA_SLOPE = 1.6
ATYPIA_LOADING = np.array([0.30, 0.30, 0.25, 0.30])  # atypia pushes every factor up

# within-class correlation among the nuclear factors
FACTOR_CORR = np.array([
    [1.00, 0.35, 0.25, 0.45],
    [0.35, 1.00, 0.20, 0.35],
    [0.25, 0.20, 1.00, 0.25],
    [0.45, 0.35, 0.25, 1.00],
])
FACTOR_SD = 0.62


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, rng):
    # ---- patient characteristic -----------------------------------------------------------
    age = np.clip(rng.normal(49.0, 13.0, n), 18.0, 90.0)

    # ---- latent lesion class -------------------------------------------------------------
    logits = CLASS_LOGIT0[None, :] + CLASS_AGE_SLOPE[None, :] * ((age[:, None] - 50.0) / 10.0)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(n)
    cls = (u[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    cls = np.minimum(cls, 4)

    # ---- latent atypia and outcome -------------------------------------------------------
    atypia = rng.normal(0.0, 1.0, n)
    p_mal = sigmoid(CLASS_OUTCOME_LOGIT[cls] + OUTCOME_ATYPIA_SLOPE * atypia)
    y = (rng.random(n) < p_mal).astype(int)

    # ---- latent nuclear factors ----------------------------------------------------------
    chol = np.linalg.cholesky(FACTOR_CORR)
    eps = rng.normal(0.0, 1.0, (n, 4)) @ chol.T * FACTOR_SD
    F = CLASS_FACTOR_MEAN[cls] + ATYPIA_LOADING[None, :] * atypia[:, None] + eps
    size, shape, chrom, pleo = F[:, 0], F[:, 1], F[:, 2], F[:, 3]

    # ---- technical latents ----------------------------------------------------------------
    n_nuc = np.clip(np.round(np.exp(rng.normal(math.log(22.0), 0.35, n))), 6, 80)
    lnn = np.log(n_nuc / 22.0)
    stain = rng.normal(0.0, 1.0, n)        # stain intensity / image contrast
    focus = rng.normal(0.0, 1.0, n)        # focus / edge sharpness

    N = lambda s: rng.normal(0.0, s, n)

    # ---- mean features -------------------------------------------------------------------
    log_r = math.log(13.6) + 0.215 * size + N(0.04)
    radius = np.exp(log_r)

    log_tex = math.log(19.4) + 0.15 * chrom + 0.14 * stain + N(0.08)
    texture = np.exp(log_tex)

    d_smooth = 0.065 * shape + 0.05 * focus + N(0.11)
    smooth = 0.096 * np.exp(d_smooth)

    d_comp = 0.25 * shape + 1.5 * d_smooth + 0.10 * pleo + N(0.20)
    compact = 0.094 * np.exp(d_comp)

    # perimeter ~ circumference inflated by contour irregularity; area ~ pi r^2
    p_ratio = 2.0 * math.pi * np.exp(0.018 + 0.06 * (compact - 0.09) / 0.09 * 0.25 + N(0.012))
    perimeter = radius * p_ratio
    a_ratio = np.exp(-0.005 + 0.03 * pleo * 0.3 + N(0.025))
    area = math.pi * radius ** 2 * a_ratio

    d_conc = 1.40 * d_comp + 0.22 * shape + N(0.30)
    concav = 0.060 * np.exp(d_conc)

    log_cp = 0.82 * np.log(concav) - 1.05 + 0.08 * shape + N(0.17)
    cpts = np.exp(log_cp)

    d_sym = 0.035 * shape + 0.03 * pleo + N(0.125)
    symm = 0.181 * np.exp(d_sym)

    d_fd = 0.28 * d_comp - 0.45 * (log_r - math.log(13.6)) + 0.03 * focus + N(0.05)
    fdim = 0.0625 * np.exp(d_fd)

    # very smooth benign nuclei: the software finds no concave portion at all
    zero_conc = concav < 0.0045
    concav[zero_conc] = 0.0
    cpts[zero_conc] = 0.0

    # ---- standard errors over the nuclei ---------------------------------------------------
    cv_r = np.exp(math.log(0.145) + 0.33 * pleo + N(0.22))   # nucleus-to-nucleus CV of radius
    r_err = radius * cv_r / np.sqrt(n_nuc) * np.exp(N(0.10))
    p_err = r_err * 2.0 * math.pi * np.exp(0.10 + 0.08 * shape + N(0.12))
    a_err = 2.0 * math.pi * radius * r_err * np.exp(-0.02 + 0.25 * (cv_r - 0.15) + N(0.15))

    t_err = np.exp(math.log(1.15) + 0.30 * (log_tex - math.log(19.4)) + 0.10 * stain
                   - 0.35 * lnn + N(0.33))
    s_err = np.exp(math.log(0.0066) + 0.5 * d_smooth - 0.25 * (log_r - math.log(13.6))
                   - 0.45 * lnn + N(0.33))
    c_err = np.exp(math.log(0.022) + 0.65 * d_comp + 0.12 * pleo - 0.45 * lnn + N(0.42))
    conc_pos = np.where(zero_conc, 1.0, concav)
    k_err = np.exp(math.log(0.026) + 0.50 * np.log(conc_pos / 0.062) + 0.12 * pleo
                   - 0.45 * lnn + N(0.50))
    cp_pos = np.where(zero_conc, 1.0, cpts)
    cp_err = np.exp(math.log(0.0115) + 0.38 * np.log(cp_pos / 0.045) - 0.40 * lnn + N(0.38))
    k_err[zero_conc] = 0.0
    cp_err[zero_conc] = 0.0
    sy_err = np.exp(math.log(0.0195) + 0.4 * d_sym - 0.35 * lnn + N(0.32))
    fd_err = np.exp(math.log(0.0034) + 0.75 * (np.log(c_err) - math.log(0.022))
                    + 0.3 * d_fd + N(0.28))

    # ---- worst (mean of three largest) ---------------------------------------------------
    kappa = (0.35 + 0.22 * np.log(n_nuc)) * np.exp(N(0.10))   # order-statistic factor
    w_radius = radius * (1.0 + kappa * cv_r)
    w_perim = w_radius * p_ratio * np.exp(0.02 + 0.06 * shape * 0.2 + N(0.015))
    w_area = math.pi * w_radius ** 2 * a_ratio * np.exp(0.01 + N(0.035))
    w_tex = texture * np.exp(0.27 + 0.03 * pleo + 0.06 * (np.log(t_err) - math.log(1.15))
                             + N(0.06))
    w_smooth = smooth * np.exp(0.30 + 0.025 * pleo + 0.12 * (np.log(s_err) - math.log(0.0066))
                               + N(0.065))
    w_comp = compact * np.exp(0.86 + 0.08 * pleo + 0.10 * (np.log(c_err) - math.log(0.022))
                              + N(0.17))
    w_conc = np.exp(0.74 * np.log(conc_pos) + 0.48 + 0.06 * pleo + N(0.22))
    w_cp = np.exp(0.66 * np.log(cp_pos) - 0.18 + 0.04 * pleo + N(0.16))
    w_conc[zero_conc] = 0.0
    w_cp[zero_conc] = 0.0
    w_sym = symm * np.exp(0.43 + 0.05 * pleo + 0.15 * (np.log(sy_err) - math.log(0.0195))
                          + N(0.09))
    w_fd = fdim * np.exp(0.25 + 0.20 * (np.log(w_comp) - math.log(0.21)) + N(0.065))

    # ---- plausible physical / technical bounds ---------------------------------------------
    def b(x, lo, hi):
        # soft saturation near the bounds on the log scale (no pile-up at the limits);
        # exact zeros (no concavity detected) are kept as zeros
        pos = x > 0
        lx = np.log(np.where(pos, x, 1.0))
        l_hi = math.log(hi)
        k_hi = l_hi - 0.30
        lx = np.where(lx > k_hi, k_hi + (l_hi - k_hi) * np.tanh((lx - k_hi) / (l_hi - k_hi)), lx)
        if lo > 0:
            l_lo = math.log(lo)
            k_lo = l_lo + 0.12
            lx = np.where(lx < k_lo, k_lo - (k_lo - l_lo) * np.tanh((k_lo - lx) / (k_lo - l_lo)), lx)
        x = np.where(pos, np.exp(lx), 0.0)
        return np.clip(x, lo, hi * 0.999)

    radius = b(radius, 6.0, 30.0)
    texture = b(texture, 9.0, 40.0)
    perimeter = b(perimeter, 40.0, 195.0)
    area = b(area, 120.0, 2700.0)
    smooth = b(smooth, 0.050, 0.170)
    compact = b(compact, 0.018, 0.36)
    concav = b(concav, 0.0, 0.45)
    cpts = b(cpts, 0.0, 0.21)
    symm = b(symm, 0.10, 0.31)
    fdim = b(fdim, 0.048, 0.100)
    r_err = b(r_err, 0.10, 3.0)
    t_err = b(t_err, 0.35, 5.0)
    p_err = b(p_err, 0.70, 22.0)
    a_err = b(a_err, 6.0, 560.0)
    s_err = b(s_err, 0.0016, 0.032)
    c_err = b(c_err, 0.0020, 0.14)
    k_err = b(k_err, 0.0, 0.40)
    cp_err = b(cp_err, 0.0, 0.055)
    sy_err = b(sy_err, 0.0075, 0.080)
    fd_err = b(fd_err, 0.0008, 0.030)
    w_radius = np.maximum(b(w_radius, 7.5, 37.0), radius)
    w_tex = np.maximum(b(w_tex, 11.5, 50.0), texture)
    w_perim = np.maximum(b(w_perim, 48.0, 255.0), perimeter)
    w_area = np.maximum(b(w_area, 180.0, 4300.0), area)
    w_smooth = np.maximum(b(w_smooth, 0.070, 0.225), smooth)
    w_comp = np.maximum(b(w_comp, 0.027, 1.06), compact)
    w_conc = np.maximum(b(w_conc, 0.0, 1.25), concav)
    w_cp = np.maximum(b(w_cp, 0.0, 0.295), cpts)
    w_sym = np.maximum(b(w_sym, 0.15, 0.66), symm)
    w_fd = np.maximum(b(w_fd, 0.055, 0.21), fdim)

    cols = [
        (radius, 3), (texture, 2), (perimeter, 2), (area, 1), (smooth, 5), (compact, 5),
        (concav, 5), (cpts, 5), (symm, 4), (fdim, 5),
        (r_err, 4), (t_err, 4), (p_err, 3), (a_err, 2), (s_err, 6), (c_err, 5),
        (k_err, 5), (cp_err, 5), (sy_err, 5), (fd_err, 6),
        (w_radius, 2), (w_tex, 2), (w_perim, 2), (w_area, 1), (w_smooth, 4), (w_comp, 4),
        (w_conc, 4), (w_cp, 4), (w_sym, 4), (w_fd, 5),
    ]
    data = [np.round(c, d) for c, d in cols]
    return data, y, cols


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    rng = np.random.default_rng(SEED)
    data, y, cols = simulate(n, rng)
    decimals = [d for _, d in cols]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [f"{data[j][i]:.{decimals[j]}f}" for j in range(30)]
            row.append(str(int(y[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
