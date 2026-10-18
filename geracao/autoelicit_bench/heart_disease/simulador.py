"""Knowledge-only simulator: patients referred for coronary angiography (Cleveland-type
cohort, early 1980s), with clinical evaluation, resting ECG and exercise test.

Usage: python simulador.py N saida.csv

Generative structure (latent -> measured -> outcome):
  1. Demographics: sex, age.
  2. Latent patient factors: vascular/metabolic risk (z_vasc), cardiorespiratory
     fitness (z_fit), beta-blocker use at the time of the test.
  3. Measured risk factors conditional on latents: resting SBP, total cholesterol,
     fasting glucose > 120 (diabetes).
  4. Latent coronary disease: atherosclerotic burden (continuous) -> maximal
     diameter stenosis (%) and number of diseased vessels (0-3); prior MI.
  5. Latent inducible ischemia from stenosis severity and extent.
  6. Test variables conditional on the latents: resting ECG, max heart rate,
     exercise angina, ST depression, fluoroscopic vessel calcification count.
  7. Outcome: angiographic CAD = read maximal stenosis > 50% (reading noise).
"""
import csv
import sys

import numpy as np

SEED = 20261017

HEADER = [
    "age",
    "sex (1 = male, 0 = female)",
    "resting blood pressure (on admission to the hospital)",
    "serum cholestoral in mg/dl",
    "fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "resting electrocardiographic results (1 = abnormal, 0 = normal)",
    "maximum heart rate achieved",
    "exercise induced angina",
    "ST depression induced by exercise relative to rest",
    "number of major vessels (0 - 3) colored by flourosopy",
    "outcome",
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)

    # ---------------- 1. demographics ----------------
    # Referral cohorts for angiography in that era were mostly men.
    male = (rng.random(n) < 0.68).astype(int)
    # women referred somewhat older (post-menopausal)
    age = rng.normal(53.5 + 3.0 * (1 - male), 9.0)
    age = np.clip(np.round(age), 29, 77).astype(int)
    a = (age - 54.0) / 9.0  # standardized age

    # ---------------- 2. latent patient factors ----------------
    z_vasc = rng.normal(0, 1, n)  # metabolic / vascular risk (obesity, smoking, family hx)
    z_fit = rng.normal(0, 1, n) - 0.25 * z_vasc - 0.2 * a  # fitness

    # ---------------- 3. measured risk factors ----------------
    # Resting SBP: rises with age and vascular risk, right-skewed.
    sbp_core = 127.0 + 5.5 * a + 5.0 * z_vasc + 2.0 * male
    sbp = sbp_core + rng.gamma(4.0, 3.6, n) - 4.0 * 3.6 + rng.normal(0, 11.0, n)
    sbp = np.clip(sbp, 94, 200)
    # digit preference: half rounded to nearest 10, rest to nearest 2
    r10 = rng.random(n) < 0.45
    sbp = np.where(r10, np.round(sbp / 10.0) * 10.0, np.round(sbp / 2.0) * 2.0)
    sbp = np.clip(sbp, 94, 200).astype(int)

    # Total cholesterol (untreated era, high): log-normal, women rise after menopause.
    log_chol = (np.log(238.0) + 0.035 * a + 0.045 * (1 - male) * np.clip(a + 0.5, 0, None)
                + 0.06 * z_vasc + rng.normal(0, 0.19, n))
    chol = np.clip(np.round(np.exp(log_chol)), 120, 570).astype(int)

    # Diabetes / fasting glucose > 120: ~15%.
    p_dm = sigmoid(-2.0 + 0.35 * a + 0.75 * z_vasc + 0.006 * (sbp - 130))
    fbs = (rng.random(n) < p_dm).astype(int)

    # Beta-blocker use: common in the referral population with angina.
    # (decided after disease, below)

    # ---------------- 4. latent coronary atherosclerosis ----------------
    chol_s = (chol - 245.0) / 50.0
    sbp_s = (sbp - 131.0) / 17.0
    burden = (-1.0 + 0.55 * a + 1.25 * male + 0.12 * chol_s + 0.12 * sbp_s
              + 0.30 * fbs + 0.30 * z_vasc + rng.normal(0, 1.2, n))
    # maximal diameter stenosis (%) -- sigmoid map of burden, spread
    max_sten = 100.0 * sigmoid(1.45 * burden + rng.normal(0, 0.35, n))
    max_sten = np.clip(max_sten, 0, 100)
    # number of diseased vessels among those with significant disease
    excess = np.clip(burden, 0, None)
    vessels_lat = excess * 1.1 + 0.25 * fbs + 0.2 * a + rng.normal(0, 0.6, n)
    nves = np.where(max_sten > 50,
                    1 + (vessels_lat > 1.0).astype(int) + (vessels_lat > 1.9).astype(int),
                    0)

    # ---------------- 7. outcome: angiographic reading ----------------
    read_sten = max_sten + rng.normal(0, 6.0, n)
    outcome = (read_sten > 50.0).astype(int)

    # prior MI: among those with significant disease
    p_mi = sigmoid(-2.2 + 0.7 * (nves - 1) + 0.3 * male) * (nves > 0)
    prior_mi = (rng.random(n) < p_mi).astype(int)

    # beta-blockers: given to many with established CAD/angina
    p_bb = np.where(nves > 0, 0.25 + 0.1 * prior_mi, 0.08)
    bb = (rng.random(n) < p_bb).astype(int)

    # ---------------- 5. latent inducible ischemia ----------------
    sten_eff = np.clip((max_sten - 45.0) / 45.0, 0, 1.2)
    ischemia = (1.1 * sten_eff + 0.30 * np.clip(nves - 1, 0, None) + 0.2 * prior_mi
                + rng.normal(0, 0.40, n))
    # some significant lesions have good collaterals / single small vessel: blunted
    ischemia = np.where(rng.random(n) < 0.15, ischemia * 0.3, ischemia)
    isch = np.clip(ischemia, 0, None)

    # ---------------- 6. measured test variables ----------------
    # Resting ECG abnormal: LVH (hypertension, age) or ST-T changes (ischemia, prior MI).
    p_ecg = sigmoid(-0.25 + 0.30 * a + 0.55 * sbp_s + 0.7 * prior_mi + 0.15 * isch
                    + 0.2 * (1 - male) + 0.15 * fbs)
    restecg = (rng.random(n) < p_ecg).astype(int)

    # Max heart rate: age-predicted max, reduced by ischemia (early stop), beta-blockers,
    # low fitness; positive skew near cap removed.
    hr_pred = 208.0 - 0.7 * age
    frac = (0.925 + 0.035 * z_fit - 0.065 * isch - 0.08 * bb - 0.03 * prior_mi
            + rng.normal(0, 0.07, n))
    frac = np.clip(frac, 0.45, 1.12)
    thalach = np.clip(np.round(hr_pred * frac), 71, 202).astype(int)

    # Exercise angina: driven by ischemia, some non-cardiac chest pain in the negative.
    p_ang = sigmoid(-2.05 + 1.9 * isch - 0.3 * bb + 0.15 * (1 - male))
    exang = (rng.random(n) < p_ang).astype(int)

    # ST depression: zero-inflated, right-skewed. False-positive ST more common in
    # women and with LVH/repolarization abnormality; digoxin etc. absorbed in noise.
    p_st = sigmoid(-0.6 + 1.7 * isch + 0.35 * restecg + 0.35 * (1 - male)
                   + 0.15 * a)
    has_st = rng.random(n) < p_st
    st_mag = rng.gamma(1.6, 0.35 + 0.45 * isch + 0.08 * restecg)
    st_mag = np.where(exang == 1, st_mag * 1.15, st_mag)
    oldpeak = np.where(has_st, 0.1 + st_mag, 0.0)
    oldpeak = np.clip(np.round(oldpeak, 1), 0.0, 6.2)

    # Vessels colored by fluoroscopy (coronary calcification, 0-3): ordinal latent
    # driven by atherosclerotic burden, extent and age.
    calc = (0.75 * burden + 0.35 * nves + 0.45 * a + 0.2 * male + 0.2 * fbs
            + rng.logistic(0, 0.6, n))
    ca = np.digitize(calc, [1.2, 2.2, 3.25]).astype(int)

    cols = [age, male, sbp, chol, fbs, restecg, thalach, exang, oldpeak, ca, outcome]
    return cols


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    cols = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i in range(n):
            row = []
            for j, c in enumerate(cols):
                v = c[i]
                row.append(f"{v:.1f}" if j == 8 else str(int(v)))
            w.writerow(row)


if __name__ == "__main__":
    main()
