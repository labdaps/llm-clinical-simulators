"""Knowledge-only simulator: ICU patients with cirrhosis (first ICU stay, still in ICU at 30 h).

Usage: python simulador.py N saida.csv

Generative structure
  1. Latents: etiology (alcohol vs non-alcohol), reason for ICU admission (variceal/GI bleed,
     infection/sepsis incl. SBP, hepatic encephalopathy, alcoholic hepatitis, AKI/HRS, other),
     comorbidities (diabetes, CKD), and continuous severity latents: hepatic failure (H),
     circulatory failure/shock (S), renal dysfunction (R), brain/respiratory failure (B).
  2. Labs = "most abnormal value in first 24 h", conditional on the latents, log-normal or
     bounded normal, sharing latents (and a few explicit links) so they correlate.
  3. Outcome (in-hospital death) = Bernoulli(logistic(MELD-Na + organ failures + age + ...)).
  4. Test ordering: separate RNG stream; panels drawn together go missing together; lactate,
     LDH and lipase ordered on suspicion, more often in sicker patients.
Only Python stdlib + numpy. Fixed seed, deterministic.
"""
import csv
import sys

import numpy as np

SEED = 20261017

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max", "creatinine_max",
    "glucose_max", "calcium_min", "sodium_min", "potassium_max", "bicarbonate_min",
    "aniongap_max", "lactate_max", "ast_max", "alt_max", "bilirubin_max", "albumin_min",
    "ldh_max", "inr_max", "lipase_max", "outcome",
]

DECIMALS = {
    "age": 0, "male": 0, "outcome": 0,
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
    "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0,
}

# admission reasons
BLEED, SEPSIS, HE, AH, HRS, OTHER = range(6)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, log_median, sd, n):
    return np.exp(log_median + rng.normal(0.0, sd, n))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_clin, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_clin)      # clinical / outcome stream
    rng_o = np.random.default_rng(s_order)   # test-ordering stream (separate)

    # ------------------------------------------------------------------ 1. latents
    alc = rng.random(n) < 0.58                     # alcohol-associated cirrhosis
    age = np.where(alc, rng.normal(55, 10.5, n), rng.normal(63, 11, n))
    age = np.clip(np.round(age), 18, 95)
    male = (rng.random(n) < np.where(alc, 0.72, 0.52)).astype(int)

    # reason for ICU admission (alcoholic hepatitis only in alcohol etiology)
    p_alc = np.array([0.26, 0.24, 0.17, 0.13, 0.09, 0.11])
    p_non = np.array([0.27, 0.30, 0.20, 0.00, 0.11, 0.12])
    u = rng.random(n)
    cum_alc, cum_non = np.cumsum(p_alc), np.cumsum(p_non)
    reason = np.where(alc, np.searchsorted(cum_alc, u * cum_alc[-1]),
                      np.searchsorted(cum_non, u * cum_non[-1]))
    is_ = {k: reason == k for k in range(6)}

    diabetes = rng.random(n) < np.where(alc, 0.22, 0.48)
    ckd = rng.random(n) < (0.06 + 0.004 * np.clip(age - 50, 0, None) + 0.06 * diabetes)
    # infection present at ICU admission (all of SEPSIS, part of the others)
    infection = is_[SEPSIS] | (rng.random(n) < np.where(is_[AH], 0.25, 0.14))

    # continuous severity latents (standard-normal-ish)
    H = (rng.normal(0, 1, n) + 0.9 * is_[AH] + 0.35 * is_[HE] + 0.45 * is_[HRS]
         - 0.25 * is_[BLEED] + 0.1 * alc)                                  # hepatic failure
    S = (rng.normal(0, 1, n) + 0.9 * is_[SEPSIS] + 0.35 * infection * (~is_[SEPSIS])
         + 0.55 * is_[BLEED] + 0.25 * H - 0.4)                             # circulatory
    R = (rng.normal(0, 1, n) + 1.5 * is_[HRS] + 0.45 * H + 0.45 * S
         + 0.35 * is_[SEPSIS] + 0.2 * is_[AH] - 0.5)                       # renal
    B = (rng.normal(0, 1, n) + 1.0 * is_[HE] + 0.3 * H + 0.35 * S
         + 0.3 * is_[BLEED] - 0.4)                                         # brain / resp
    # ischemic hepatitis ("shock liver"): rare, driven by shock
    ischemic = rng.random(n) < sigmoid(-4.3 + 1.3 * S)
    # pancreatitis/abdominal process: rare, more with alcohol
    pancreatitis = rng.random(n) < np.where(alc, 0.035, 0.012)
    hemolysis = rng.random(n) < 0.03 + 0.03 * is_[AH]   # spur-cell anaemia etc.

    # ------------------------------------------------------------------ 2. labs
    lab = {}
    # bilirubin (MELD driver)
    lab["bilirubin_max"] = np.clip(lognorm(rng, np.log(2.6) + 0.85 * H + 0.9 * is_[AH]
                                           + 0.25 * hemolysis + 0.15 * infection, 0.55, n),
                                   0.2, 60)
    # INR
    lab["inr_max"] = np.clip(0.95 + lognorm(rng, np.log(0.55) + 0.42 * H + 0.15 * S
                                            + 0.15 * is_[AH], 0.42, n), 0.9, 12)
    # albumin (lower with liver failure, inflammation, dilution after bleeding resuscitation)
    lab["albumin_min"] = np.clip(rng.normal(2.75 - 0.22 * H - 0.12 * S - 0.18 * infection
                                            - 0.1 * is_[BLEED], 0.5, n), 1.0, 4.9)
    # platelets (hypersplenism; lower with sepsis/DIC and bleeding)
    plt_ = lognorm(rng, np.log(88) - 0.18 * H - 0.12 * S - 0.15 * is_[BLEED]
                   + 0.35 * is_[AH] - 0.1 * alc, 0.55, n)
    lab["platelets_min"] = np.clip(plt_, 4, 700)
    # WBC (leukocytosis with infection, alcoholic hepatitis; leukopenia from hypersplenism)
    lab["wbc_max"] = np.clip(lognorm(rng, np.log(8.0) + 0.45 * infection + 0.55 * is_[AH]
                                     + 0.15 * S + 0.12 * is_[BLEED] + 0.25 * np.log(plt_ / 88),
                                     0.45, n), 0.4, 90)
    # hematocrit (bleeding, chronic anaemia)
    lab["hematocrit_min"] = np.clip(rng.normal(29.5 - 6.0 * is_[BLEED] - 0.9 * S - 0.6 * H
                                               - 2.0 * hemolysis - 1.0 * ckd, 4.5, n), 10, 52)
    # creatinine (renal latent; women lower muscle mass)
    lab["creatinine_max"] = np.clip(lognorm(rng, np.log(1.05) + 0.5 * R + 0.55 * ckd
                                            - 0.18 * (1 - male), 0.28, n), 0.2, 14)
    # BUN (tracks creatinine; upper-GI blood protein load raises BUN)
    lab["bun_max"] = np.clip(lognorm(rng, np.log(17) + 0.85 * np.log(lab["creatinine_max"] / 1.05)
                                     + 0.5 * is_[BLEED] + 0.05 * (age - 58) / 10, 0.35, n),
                             2, 280)
    # sodium (dilutional hyponatraemia with advanced cirrhosis/HRS)
    lab["sodium_min"] = np.clip(np.round(rng.normal(134.5 - 2.2 * H - 1.5 * is_[HRS]
                                                    - 0.6 * R, 4.6, n)), 105, 165)
    # potassium max (renal failure, acidosis; diuretics push both ways)
    lab["potassium_max"] = np.clip(3.4 + lognorm(rng, np.log(0.9) + 0.18 * R + 0.08 * S
                                                 + 0.12 * ckd, 0.38, n), 2.3, 8.8)
    # lactate (shock, liver clearance, bleeding)
    lab["lactate_max"] = np.clip(lognorm(rng, np.log(2.0) + 0.42 * S + 0.18 * H
                                         + 0.15 * is_[BLEED] + 0.6 * ischemic, 0.45, n),
                                 0.3, 28)
    # glucose max (diabetes, stress; severe liver failure blunts)
    lab["glucose_max"] = np.clip(lognorm(rng, np.log(135) + 0.38 * diabetes + 0.08 * S
                                         + 0.06 * infection - 0.04 * H, 0.3, n), 45, 1200)
    # anion gap (lactate, uraemia; hypoalbuminaemia lowers the gap)
    ag = (11.5 + 0.9 * (lab["lactate_max"] - 1.5) + 1.3 * np.log(lab["creatinine_max"] / 0.9)
          + 2.5 * (lab["albumin_min"] - 2.75) + rng.normal(0, 2.6, n))
    lab["aniongap_max"] = np.clip(np.round(ag), 3, 45)
    # bicarbonate min (metabolic acidosis from AG + hyperchloraemic/renal; chronic resp alkalosis)
    hco3 = (23.0 - 0.75 * (ag - 11.5) - 1.0 * R - 0.4 * S + rng.normal(0, 3.0, n))
    lab["bicarbonate_min"] = np.clip(np.round(hco3), 4, 42)
    # total calcium follows albumin
    lab["calcium_min"] = np.clip(rng.normal(8.15 + 0.6 * (lab["albumin_min"] - 2.75)
                                            - 0.15 * S - 0.15 * R, 0.5, n), 4.5, 12.5)
    # AST/ALT: alcohol AST:ALT > 2, ischemic hepatitis thousands
    ast = lognorm(rng, np.log(70) + 0.25 * H + 0.55 * is_[AH] + 0.2 * alc + 0.15 * S
                  + 2.6 * ischemic, 0.7, n)
    lab["ast_max"] = np.clip(ast, 8, 15000)
    ratio = np.where(ischemic, 1.3, np.where(alc, 2.2, 1.4))
    lab["alt_max"] = np.clip(np.exp(np.log(lab["ast_max"] / ratio) + rng.normal(0, 0.42, n)), 4, 12000)
    # LDH (ischaemia, haemolysis, tissue injury)
    lab["ldh_max"] = np.clip(lognorm(rng, np.log(250) + 0.22 * np.log(lab["ast_max"] / 70)
                                     + 0.12 * S + 0.6 * hemolysis + 0.9 * ischemic, 0.35, n),
                             90, 12000)
    # lipase (reduced renal clearance; pancreatitis rare)
    lab["lipase_max"] = np.clip(lognorm(rng, np.log(42) + 0.25 * R + 0.15 * alc
                                        + 2.3 * pancreatitis, 0.75, n), 3, 15000)

    # ------------------------------------------------------------------ 3. outcome
    cr_m = np.clip(lab["creatinine_max"], 1.0, 4.0)
    bili_m = np.clip(lab["bilirubin_max"], 1.0, None)
    inr_m = np.clip(lab["inr_max"], 1.0, None)
    meld = 3.78 * np.log(bili_m) + 11.2 * np.log(inr_m) + 9.57 * np.log(cr_m) + 6.43
    na = np.clip(lab["sodium_min"], 125, 137)
    meld_na = np.where(meld > 11, meld + 1.32 * (137 - na) - 0.033 * meld * (137 - na), meld)
    lin = (-1.45
           + 0.10 * (meld_na - 24)
           + 0.55 * np.log(lab["lactate_max"] / 2.0)
           + 0.45 * np.clip(S, -1, None)
           + 0.40 * np.clip(B, -1, None)
           + 0.25 * np.clip(R - 1, 0, None)
           + 0.022 * (age - 58)
           + 0.35 * infection
           - 0.30 * (lab["albumin_min"] - 2.75)
           + 0.20 * np.log(lab["wbc_max"] / 8.0)
           + 0.25 * is_[AH]
           - 0.35 * is_[BLEED]
           + 0.12 * diabetes
           + rng.normal(0, 0.5, n))   # unmeasured: goals of care, transplant listing, etc.
    outcome = (rng.random(n) < sigmoid(lin)).astype(int)

    # ------------------------------------------------------------------ 4. test ordering
    # (uses rng_o only; probabilities depend on latent state)
    sick = 0.5 * S + 0.3 * H + 0.3 * R + 0.2 * B
    measured = {}
    # labs drawn in ED/ward just before transfer may fall outside the ICU window
    cbc = rng_o.random(n) < sigmoid(4.0 + 0.6 * sick + 0.6 * is_[BLEED])
    bmp = rng_o.random(n) < sigmoid(4.0 + 0.6 * sick)
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[c] = cbc
    measured["hematocrit_min"] = cbc | (rng_o.random(n) < 0.6 * is_[BLEED])  # serial Hct
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        measured[c] = bmp & (rng_o.random(n) > 0.003)
    measured["aniongap_max"] = measured["sodium_min"] & measured["bicarbonate_min"] & (rng_o.random(n) > 0.01)
    measured["glucose_max"] = measured["glucose_max"] | (rng_o.random(n) < 0.3)  # POC/whole blood
    measured["calcium_min"] = bmp & (rng_o.random(n) < 0.95)
    # hepatic panel: routinely ordered in known cirrhosis, more when sicker/jaundiced
    lft = rng_o.random(n) < sigmoid(2.0 + 0.5 * H + 0.3 * sick + 1.0 * is_[AH])
    for c in ("ast_max", "alt_max", "bilirubin_max"):
        measured[c] = lft & (rng_o.random(n) > 0.004)
    measured["albumin_min"] = lft & (rng_o.random(n) < 0.90)
    measured["albumin_min"] |= (~lft) & (rng_o.random(n) < 0.25)   # albumin w/ infusion decision
    # coagulation: bleeding, procedures (paracentesis, lines), liver failure
    measured["inr_max"] = rng_o.random(n) < sigmoid(2.0 + 0.4 * H + 0.3 * sick + 1.5 * is_[BLEED])
    # lactate: ordered on suspicion of sepsis/shock/hypoperfusion
    measured["lactate_max"] = rng_o.random(n) < sigmoid(0.1 + 1.1 * S + 1.0 * infection
                                                         + 0.6 * is_[BLEED] + 0.3 * B)
    # LDH: suspected haemolysis, ischaemic hepatitis, or as part of liver work-up
    ast_hi = lab["ast_max"] > 400
    measured["ldh_max"] = rng_o.random(n) < sigmoid(-1.7 + 0.35 * S + 0.25 * H + 1.5 * ast_hi
                                                     + 1.2 * hemolysis + 0.3 * is_[AH])
    # lipase: abdominal pain / alcohol / suspected pancreatitis
    abd_pain = rng_o.random(n) < (0.15 + 0.6 * pancreatitis + 0.1 * is_[SEPSIS])
    measured["lipase_max"] = rng_o.random(n) < sigmoid(-1.9 + 0.7 * alc + 0.9 * is_[AH]
                                                       + 2.0 * abd_pain + 0.15 * sick)

    rows = []
    for i in range(n):
        row = [int(age[i]), int(male[i])]
        for c in COLUMNS[2:-1]:
            if measured[c][i]:
                d = DECIMALS[c]
                v = round(float(lab[c][i]), d)
                row.append(str(int(v)) if d == 0 else f"{v:.{d}f}")
            else:
                row.append("")
        row.append(int(outcome[i]))
        rows.append(row)
    return rows


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    rows = simulate(n)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


if __name__ == "__main__":
    main()
