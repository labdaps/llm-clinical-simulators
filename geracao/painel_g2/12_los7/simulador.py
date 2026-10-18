"""Knowledge-only simulator of an adult ICU cohort (still in ICU at 30 h).

Outcome: ICU length of stay > 7 days.
Labs: most abnormal value in the first 24 h after ICU admission.

Structure
  1. Latents: admission category (case mix), continuous severity, organ
     dysfunctions (shock, mechanical ventilation, AKI, hepatic dysfunction,
     coagulopathy) and comorbid state (CKD, cirrhosis, diabetes, warfarin,
     malignancy, COPD).
  2. Labs conditional on latents, log-normal where right skewed, with shared
     terms that induce correlation (BUN~creatinine, AST~ALT~LDH, lactate~anion
     gap~bicarbonate, albumin~calcium).
  3. Outcome: logistic long-stay propensity from latents and labs, with
     competing early ICU death (death before day 7 means outcome 0).
  4. Ordering model on a separate random stream: routine panels (CBC, BMP)
     drawn together, hepatic panel drawn together, suspicion-driven tests
     (lactate, LDH, lipase, INR, albumin) depend on category and severity.

Usage: python simulador.py N out.csv
Only the standard library and numpy are used. Deterministic (fixed seeds).
"""
import csv
import sys

import numpy as np

SEED_STATE = 20261016
SEED_ORDER = 777013

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

CATS = [
    "sepsis", "resp", "cardsurg", "cardmed", "neuro", "gibleed", "liver",
    "gensurg", "trauma", "metabtox", "pancreat", "other",
]
CAT_P = np.array([0.16, 0.10, 0.14, 0.13, 0.12, 0.06, 0.04,
                  0.09, 0.07, 0.06, 0.02, 0.01])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_STATE)
    cat = rng.choice(len(CATS), size=n, p=CAT_P / CAT_P.sum())
    is_ = {c: (cat == i) for i, c in enumerate(CATS)}
    f = {c: v.astype(float) for c, v in is_.items()}

    # ---------------- demographics ----------------
    age_mean = (64 + 4 * f["cardmed"] + 3 * f["cardsurg"] + 3 * f["sepsis"]
                - 18 * f["trauma"] - 16 * f["metabtox"] - 8 * f["liver"]
                - 10 * f["pancreat"] + 2 * f["neuro"])
    age = np.clip(rng.normal(age_mean, 15.5), 18, 91)
    p_male = (0.56 + 0.14 * f["cardsurg"] + 0.08 * f["cardmed"]
              + 0.16 * f["trauma"] + 0.08 * f["liver"] - 0.04 * f["sepsis"])
    male = (rng.random(n) < p_male).astype(int)
    agez = (age - 64) / 15.0

    # ---------------- comorbid state ----------------
    ckd = rng.random(n) < sigmoid(-2.3 + 0.5 * agez + 0.4 * f["cardmed"] + 0.3 * f["sepsis"])
    cirrh = rng.random(n) < (0.03 + 0.72 * f["liver"] + 0.25 * f["gibleed"] + 0.02 * f["sepsis"])
    diab = rng.random(n) < sigmoid(-1.2 + 0.25 * agez + 0.4 * f["cardsurg"] + 0.4 * f["cardmed"]
                                   + 1.25 * f["metabtox"])
    warf = rng.random(n) < sigmoid(-2.6 + 0.4 * agez + 0.8 * f["cardmed"] + 0.6 * f["neuro"])
    malig = rng.random(n) < (0.08 + 0.10 * f["sepsis"] + 0.10 * f["gensurg"] + 0.06 * f["resp"])
    copd = rng.random(n) < (0.06 + 0.30 * f["resp"])
    dka = f["metabtox"] * (rng.random(n) < 0.45)            # DKA/HHS subgroup
    arrest = f["cardmed"] * (rng.random(n) < 0.18)          # post cardiac arrest
    alf = f["liver"] * (rng.random(n) < 0.15)               # acute liver failure / hepatitis

    # ---------------- severity ----------------
    sev_shift = (0.55 * f["sepsis"] + 0.35 * f["resp"] - 0.35 * f["cardsurg"]
                 + 0.0 * f["cardmed"] + 0.0 * f["neuro"] + 0.1 * f["gibleed"]
                 + 0.55 * f["liver"] + 0.15 * f["gensurg"] + 0.2 * f["trauma"]
                 - 0.45 * f["metabtox"] + 0.4 * f["pancreat"] + 1.0 * arrest)
    sev = rng.normal(sev_shift + 0.15 * agez + 0.15 * ckd + 0.2 * cirrh, 1.0)

    # ---------------- organ dysfunctions ----------------
    shock = rng.random(n) < sigmoid(-1.6 + 1.1 * sev + 1.0 * f["sepsis"] + 0.6 * f["cardsurg"]
                                    + 0.2 * f["cardmed"] - 1.0 * f["neuro"] - 1.0 * f["metabtox"])
    vent = rng.random(n) < sigmoid(-0.8 + 1.0 * sev + 1.6 * f["resp"] + 1.0 * f["neuro"]
                                   + 1.3 * f["cardsurg"] + 0.6 * f["trauma"]
                                   + 0.4 * f["metabtox"] - 0.8 * f["gibleed"]
                                   - 0.4 * f["cardmed"] + 1.5 * arrest - 0.6 * dka)
    aki = rng.random(n) < sigmoid(-1.7 + 0.9 * sev + 0.8 * shock + 0.6 * ckd + 0.5 * f["sepsis"]
                                  + 0.4 * dka + 0.3 * f["liver"])
    hepd = rng.random(n) < sigmoid(-3.0 + 0.7 * sev + 1.0 * shock + 2.5 * f["liver"]
                                   + 1.5 * arrest + 0.5 * f["sepsis"] + 4.0 * alf)
    coag = rng.random(n) < sigmoid(-3.0 + 0.8 * sev + 0.8 * shock + 1.0 * cirrh
                                   + 0.7 * f["sepsis"] + 0.5 * f["trauma"] + 2.0 * alf)
    shock_f, vent_f, aki_f, hepd_f, coag_f = [x.astype(float) for x in (shock, vent, aki, hepd, coag)]

    # ---------------- labs (true values) ----------------
    z = lambda: rng.standard_normal(n)

    # inflammation latent shared by WBC, platelets, albumin
    infl = 0.9 * f["sepsis"] + 0.5 * f["pancreat"] + 0.3 * f["resp"] + 0.25 * sev + 0.5 * z()

    wbc = np.exp(np.log(10.0) + 0.28 * infl + 0.15 * f["trauma"] + 0.12 * f["cardsurg"]
                 + 0.12 * dka + 0.30 * z())
    neutrop = (rng.random(n) < 0.02 + 0.03 * malig)
    wbc = np.where(neutrop, np.exp(np.log(1.2) + 0.6 * z()), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = (32.5 - 5.5 * f["gibleed"] - 6.0 * f["cardsurg"] - 4.0 * f["trauma"] - 2.5 * ckd
           - 2.5 * cirrh - 1.2 * sev - 1.5 * malig + 3.0 * dka + 1.5 * copd
           + 1.0 * male + 4.0 * z())
    hct = np.clip(hct, 12, 58)

    plt = np.exp(np.log(200) - 0.28 * f["sepsis"] - 0.75 * cirrh - 0.38 * f["cardsurg"]
                 - 0.9 * coag_f - 0.12 * sev - 0.15 * f["trauma"] + 0.08 * infl * f["pancreat"]
                 + 0.40 * z())
    plt = np.clip(plt, 3, 1100)

    base_cr = np.exp(np.log(0.85) + 0.18 * male + 0.08 * agez + 0.9 * ckd + 0.12 * z())
    cr = base_cr * np.exp(0.75 * aki_f * np.abs(1 + 0.6 * z()) + 0.07 * sev + 0.10 * z())
    esrd = ckd & (rng.random(n) < 0.18)
    cr = np.where(esrd, np.exp(np.log(6.0) + 0.35 * z()), cr)
    cr = np.clip(cr, 0.2, 18)

    bun = np.exp(np.log(17) + 0.75 * np.log(cr / 0.9) + 0.45 * f["gibleed"] + 0.10 * agez
                 + 0.10 * sev + 0.15 * dka + 0.25 * z())
    bun = np.clip(bun, 2, 250)

    glu = np.exp(np.log(140) + 0.30 * diab + 0.07 * sev + 0.18 * f["cardsurg"]
                 + 0.08 * f["neuro"] + 0.25 * z())
    glu = np.where(dka > 0, np.exp(np.log(520) + 0.35 * z()), glu)
    glu = np.clip(glu, 35, 1800)

    lact = np.exp(np.log(1.4) + 0.55 * shock_f + 0.18 * sev + 0.35 * f["cardsurg"]
                  + 0.35 * cirrh + 0.9 * arrest + 0.4 * alf + 0.2 * dka + 0.35 * z())
    lact = np.clip(lact, 0.3, 28)

    alb = (3.4 - 0.25 * sev - 0.25 * f["sepsis"] - 0.55 * cirrh - 0.10 * agez - 0.2 * malig
           - 0.15 * infl + 0.45 * z())
    alb = np.clip(alb, 1.0, 5.3)

    ca = (8.3 + 0.75 * (alb - 3.4) - 0.6 * f["pancreat"] - 0.2 * aki_f
          - 0.15 * sev - 0.25 * f["cardsurg"] + 0.45 * z())
    hypercal = rng.random(n) < 0.01 + 0.03 * malig
    ca = np.where(hypercal, 11.5 + 1.2 * np.abs(z()), ca)
    ca = np.clip(ca, 4.5, 15.5)

    na = (137.5 - 3.0 * cirrh - 3.5 * (dka > 0) - 1.0 * f["cardmed"] - 0.7 * f["sepsis"]
          + 1.0 * f["neuro"] - 0.4 * sev + 3.6 * z())
    hypona = rng.random(n) < 0.04
    na = np.where(hypona, 124 - 4.0 * np.abs(z()), na)
    na = np.clip(na, 105, 172)

    k = (4.35 + 0.55 * aki_f + 0.45 * ckd + 0.9 * esrd + 1.0 * dka + 0.15 * sev
         + 0.15 * f["cardsurg"] + 0.45 * z())
    k = np.clip(k, 2.0, 9.0)

    hco3 = (23.0 - 4.0 * np.log(lact / 1.4) - 2.0 * aki_f - 1.5 * ckd - 12.0 * dka
            + 4.0 * copd * f["resp"] - 0.6 * sev + 2.0 * z())
    hco3 = np.clip(hco3, 3, 48)

    ag = (12.5 + 0.9 * (lact - 1.4) + 11.0 * dka + 1.8 * aki_f + 1.0 * ckd
          - 0.8 * (3.4 - alb) + 1.8 * z())
    ag = np.clip(ag, 3, 45)

    ast = np.exp(np.log(32) + 1.4 * hepd_f * np.abs(1 + 0.6 * z()) + 0.35 * shock_f + 0.15 * sev
                 + 0.25 * f["cardsurg"] + 0.4 * f["trauma"] + 0.3 * cirrh + 2.5 * alf + 0.55 * z())
    ast = np.clip(ast, 6, 25000)
    alt = np.exp(0.85 * np.log(ast) + 0.45 - 0.15 * cirrh + 0.6 * alf + 0.40 * z())
    alt = np.clip(alt, 4, 15000)

    bili = np.exp(np.log(0.7) + 1.2 * cirrh + 0.8 * hepd_f + 0.25 * f["sepsis"] + 0.08 * sev
                  + 0.9 * alf + 0.55 * z())
    bili = np.clip(bili, 0.1, 50)

    hemol = rng.random(n) < 0.02
    ldh = np.exp(np.log(240) + 0.40 * np.log(ast / 32) + 0.10 * sev + 0.25 * malig
                 + 1.0 * hemol + 0.25 * f["cardsurg"] + 0.30 * z())
    ldh = np.clip(ldh, 80, 15000)

    inr = np.exp(np.log(1.15) + 0.60 * warf + 0.35 * cirrh + 0.30 * coag_f + 0.20 * hepd_f
                 + 0.15 * f["cardsurg"] + 0.04 * sev + 0.9 * alf + 0.10 * z())
    inr = np.where(warf, inr * np.exp(0.25 * z()), inr)
    inr = np.clip(inr, 0.8, 15)

    lip = np.exp(np.log(30) + 2.6 * f["pancreat"] + 0.40 * aki_f + 0.3 * ckd + 0.1 * sev
                 + 0.4 * dka + 0.75 * z())
    lip = np.clip(lip, 3, 12000)

    # ---------------- outcome ----------------
    cat_eff = (0.30 * f["sepsis"] + 0.55 * f["resp"] - 1.10 * f["cardsurg"] - 0.35 * f["cardmed"]
               + 0.35 * f["neuro"] - 0.55 * f["gibleed"] + 0.10 * f["liver"] + 0.10 * f["gensurg"]
               + 0.55 * f["trauma"] - 1.10 * f["metabtox"] + 0.70 * f["pancreat"])
    lp = (-2.90 + cat_eff + 1.35 * vent_f + 0.45 * shock_f + 0.40 * sev + 0.25 * aki_f
          + 0.15 * copd + 0.05 * agez - 0.6 * dka
          + 0.30 * np.log(wbc / 10.0)
          - 0.025 * (hct - 32)
          - 0.25 * (np.log(plt / 200.0) < -0.7)
          + 0.20 * np.log(bun / 17.0)
          - 0.35 * (alb - 3.4)
          + 0.15 * np.log(bili / 0.7)
          - 0.04 * (hco3 - 23)
          + 0.12 * np.log(lact / 1.4)
          + 0.12 * np.log(inr / 1.15)
          + 0.06 * (np.abs(na - 139) > 8)
          + 0.08 * np.log(glu / 140.0))
    long_stay = rng.random(n) < sigmoid(lp)
    # competing risk: ICU death before day 7 -> LOS <= 7
    p_early_death = sigmoid(-4.2 + 0.85 * sev + 0.7 * shock_f + 0.25 * agez + 0.4 * np.log(lact / 1.4)
                            + 1.0 * arrest)
    early_death = rng.random(n) < p_early_death
    outcome = (long_stay & ~early_death).astype(int)

    labs = {
        "wbc_max": (wbc, 1), "hematocrit_min": (hct, 1), "platelets_min": (plt, 0),
        "bun_max": (bun, 0), "creatinine_max": (cr, 1), "glucose_max": (glu, 0),
        "calcium_min": (ca, 1), "sodium_min": (na, 0), "potassium_max": (k, 1),
        "bicarbonate_min": (hco3, 0), "aniongap_max": (ag, 0), "lactate_max": (lact, 1),
        "ast_max": (ast, 0), "alt_max": (alt, 0), "bilirubin_max": (bili, 1),
        "albumin_min": (alb, 1), "ldh_max": (ldh, 0), "inr_max": (inr, 1),
        "lipase_max": (lip, 0),
    }

    # ---------------- ordering model (separate stream) ----------------
    ro = np.random.default_rng(SEED_ORDER)
    u = lambda: ro.random(n)

    # routine morning/admission labs: CBC and BMP almost always drawn
    any_labs = u() < 0.985
    cbc = any_labs & (u() < 0.995)
    bmp = any_labs & (u() < 0.995)
    calcium_m = bmp & (u() < sigmoid(2.4 + 0.4 * sev))
    ag_m = bmp & (u() < 0.995)            # computed when Cl drawn with BMP

    def base(d):
        return sum(d.get(c, d["_"]) * f[c] for c in CATS)

    p_lact = sigmoid(base({"sepsis": 1.3, "resp": 0.2, "cardsurg": 1.6, "cardmed": -0.3,
                           "neuro": -1.0, "gibleed": 0.0, "liver": 0.6, "gensurg": 0.4,
                           "trauma": 0.6, "metabtox": 0.1, "pancreat": 0.2, "_": -0.6})
                     - 0.4 + 0.6 * sev + 1.4 * shock_f + 0.6 * vent_f + 1.0 * arrest)
    lact_m = any_labs & (u() < p_lact)

    p_lft = sigmoid(base({"sepsis": 0.9, "resp": -0.1, "cardsurg": -1.3, "cardmed": -0.2,
                          "neuro": -0.8, "gibleed": 0.8, "liver": 3.5, "gensurg": 0.3,
                          "trauma": 0.0, "metabtox": 0.5, "pancreat": 3.0, "_": 0.0})
                    + 0.45 * sev + 0.5 * shock_f + 0.8 * cirrh + 0.4 * malig)
    lft = any_labs & (u() < p_lft)
    ast_m = lft & (u() < 0.99)
    alt_m = ast_m & (u() < 0.995)
    bili_m = (lft & (u() < 0.97)) | (any_labs & ~lft & (u() < 0.04))
    alb_m = (lft & (u() < 0.72)) | (any_labs & ~lft & (u() < 0.06 + 0.04 * sev.clip(0)))

    p_inr = sigmoid(base({"sepsis": 0.8, "resp": 0.2, "cardsurg": 3.5, "cardmed": 0.5,
                          "neuro": 1.2, "gibleed": 2.8, "liver": 3.5, "gensurg": 0.8,
                          "trauma": 2.2, "metabtox": -0.2, "pancreat": 1.0, "_": 0.3})
                    + 0.4 * sev + 0.6 * shock_f + 2.0 * warf + 0.6 * lft)
    inr_m = any_labs & (u() < p_inr)

    p_ldh = sigmoid(-2.4 + 1.2 * lft + 0.7 * malig + 0.6 * f["liver"] + 0.8 * f["pancreat"]
                    + 0.5 * f["resp"] + 0.25 * sev + 0.8 * (plt < 80) - 0.8 * f["cardsurg"])
    ldh_m = any_labs & (u() < p_ldh)

    p_lip = sigmoid(-2.8 + 1.3 * lft + 5.0 * f["pancreat"] + 1.0 * f["gensurg"]
                    + 0.6 * f["liver"] + 0.6 * f["gibleed"] + 1.0 * dka + 0.2 * sev
                    - 1.5 * f["cardsurg"] - 0.5 * f["neuro"])
    lip_m = any_labs & (u() < p_lip)

    measured = {
        "wbc_max": cbc, "hematocrit_min": cbc, "platelets_min": cbc,
        "bun_max": bmp, "creatinine_max": bmp, "glucose_max": bmp,
        "calcium_min": calcium_m, "sodium_min": bmp, "potassium_max": bmp,
        "bicarbonate_min": bmp, "aniongap_max": ag_m, "lactate_max": lact_m,
        "ast_max": ast_m, "alt_max": alt_m, "bilirubin_max": bili_m,
        "albumin_min": alb_m, "ldh_max": ldh_m, "inr_max": inr_m, "lipase_max": lip_m,
    }

    rows_age = np.round(age).astype(int)
    out = {"age": rows_age, "male": male, "outcome": outcome}
    for name, (vals, dec) in labs.items():
        out[name] = (np.round(vals, dec), dec, measured[name])
    return out, n


def write_csv(out, n, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for c in COLUMNS:
                if c in ("age", "male", "outcome"):
                    row.append(str(int(out[c][i])))
                else:
                    vals, dec, m = out[c]
                    if not m[i]:
                        row.append("")
                    elif dec == 0:
                        row.append(str(int(vals[i])))
                    else:
                        row.append(f"{vals[i]:.{dec}f}")
            w.writerow(row)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    out, n = simulate(n)
    write_csv(out, n, path)


if __name__ == "__main__":
    main()
