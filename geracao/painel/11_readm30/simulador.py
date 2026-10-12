"""Knowledge-only synthetic simulator: ICU survivors (>=30 h in ICU), first-24h labs,
outcome = 30-day readmission to the same hospital.

Usage: python simulador.py 20000 saida.csv

Structure
  1. latents  : admission category, chronic comorbidity, frailty, acute severity,
                organ dysfunctions (hypoperfusion, AKI, liver, inflammation, bleeding)
  2. labs     : conditional on latents (log-normal / normal, shared latents -> correlation)
  3. outcome  : logistic in chronic burden + case mix + a few labs
  4. ordering : separate random stream; panels go missing together, tests ordered on
                suspicion depend on the latent state
No patient data were used; every number is a prior from clinical knowledge.
"""
import csv
import sys

import numpy as np

SEED_CLINICAL = 20261011
SEED_ORDERING = 77110311

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
           "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
           "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1,
            "ldh_max": 0, "inr_max": 1, "lipase_max": 0}

# admission categories
CS, CM, SEP, RESP, NEURO, TRAUMA, GIB, HEP, RENMET, SURG = range(10)
CAT_P = np.array([0.14, 0.13, 0.16, 0.12, 0.12, 0.08, 0.06, 0.04, 0.06, 0.09])
AGE_MU = np.array([67, 69, 66, 65, 63, 50, 64, 54, 52, 64], float)
AGE_SD = np.array([11, 14, 16, 16, 18, 21, 16, 14, 18, 15], float)
MALE_P = np.array([0.68, 0.60, 0.54, 0.52, 0.52, 0.66, 0.60, 0.62, 0.52, 0.56])
SEV_MU = np.array([-0.3, 0.0, 0.6, 0.3, -0.2, 0.0, 0.1, 0.5, 0.2, 0.0])
HCT_BASE = np.array([28.5, 35.0, 31.5, 35.0, 36.5, 31.5, 26.0, 31.0, 34.0, 30.5])

# outcome intercept (calibrated once on the simulator itself to ~13% readmission)
B0 = -2.50


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def catvec(cat, mapping):
    """per-category additive term from a {category: value} dict"""
    v = np.zeros(10)
    for k, val in mapping.items():
        v[k] = val
    return v[cat]


def simulate(n):
    rng = np.random.default_rng(SEED_CLINICAL)   # clinical state, labs, outcome
    rgo = np.random.default_rng(SEED_ORDERING)   # test-ordering model only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    N = lambda sd=1.0: rng.normal(0.0, sd, n)

    # ------------------------------------------------------------------ latents
    cat = rng.choice(10, size=n, p=CAT_P)
    is_ = lambda c: (cat == c).astype(float)
    age = np.clip(rng.normal(AGE_MU[cat], AGE_SD[cat]), 18, 97)
    a60 = age - 60.0
    male = bern(MALE_P[cat])

    dka = is_(RENMET) * bern(0.25 * np.where(age < 55, 1.4, 0.5))
    panc = np.where(cat == HEP, bern(0.40), bern(0.004))

    dm = bern(expit(-1.25 + 0.018 * a60 + catvec(cat, {CS: 0.4, CM: 0.4, RENMET: 0.3})))
    dm = np.maximum(dm, dka)
    ckd = bern(expit(-2.2 + 0.035 * a60 + 0.7 * dm + catvec(cat, {CM: 0.4, RENMET: 0.8, TRAUMA: -0.6})))
    esrd = ckd * bern(0.22)
    chf = bern(expit(-2.0 + 0.04 * a60 + 0.6 * ckd + catvec(cat, {CM: 1.3, CS: 0.4, TRAUMA: -0.8})))
    cirr = bern(expit(-3.4 - 0.01 * a60 + catvec(cat, {GIB: 1.8, HEP: 3.0, SEP: 0.5, CS: -2.0})))
    malig = bern(expit(-2.2 + 0.015 * a60 + catvec(cat, {SEP: 0.6, SURG: 0.8, RESP: 0.4, TRAUMA: -1.0, CS: -1.5})))
    heme = malig * bern(0.20)
    copd = bern(expit(-2.2 + 0.02 * a60 + catvec(cat, {RESP: 1.5})))
    warf = bern(expit(-2.7 + 0.03 * a60 + 0.8 * chf + catvec(cat, {CM: 0.5})))

    ncomorb = dm + ckd + chf + cirr + malig + copd
    # frailty / chronic burden (nutrition, function, prior utilisation)
    frail = N() + 0.30 * ncomorb + 0.02 * (age - 65)
    frail = frail - 0.45  # roughly centre

    sev = SEV_MU[cat] + 0.15 * frail + N()                      # acute severity
    hypo = 0.7 * sev + catvec(cat, {SEP: 0.5, CS: 0.3, HEP: 0.3}) + N(0.7)  # hypoperfusion
    hpos = np.maximum(hypo, 0.0)
    aki = bern(expit(-1.7 + 0.8 * sev + 0.5 * ckd + 0.4 * chf + 0.5 * cirr
                     + catvec(cat, {SEP: 0.5, RENMET: 0.8, NEURO: -0.5}))) * (1 - esrd)
    aki_sev = aki * rng.gamma(2.0, 0.30, n)                    # log-fold creatinine rise
    infl = 0.6 * sev + catvec(cat, {SEP: 0.8, RESP: 0.4, SURG: 0.4, TRAUMA: 0.4, CS: 0.4, HEP: 0.3}) + N(0.8)
    liver = (0.45 * hypo + 0.9 * cirr + 1.6 * is_(HEP) * (1 - panc) + 0.6 * panc
             + catvec(cat, {CS: 0.3, TRAUMA: 0.3}) + 0.3 * chf + N())
    lpos = np.maximum(liver, 0.0)
    shock_liver = ((hypo > 1.8) & (rng.random(n) < 0.25)).astype(float)
    bleed = catvec(cat, {GIB: 1.5, TRAUMA: 0.6, SURG: 0.5, CS: 0.5}) + 0.4 * N()

    # --------------------------------------------------------------------- labs
    L = {}
    # renal
    cr0 = np.exp(np.log(0.82 + 0.14 * male) + 0.003 * a60 + N(0.22))
    cr = cr0 * np.exp(ckd * (1 - esrd) * rng.normal(0.70, 0.35, n))
    cr = np.where(esrd == 1, np.exp(rng.normal(np.log(5.6), 0.38, n)), cr)
    cr = cr * np.exp(aki_sev)
    L["creatinine_max"] = np.clip(cr, 0.2, 20)
    ratio = np.exp(np.where(esrd == 1, np.log(8.5), np.log(17.0)) + 0.25 * is_(GIB)
                   + 0.15 * chf + 0.08 * sev + 0.004 * a60 + N(0.33))
    L["bun_max"] = np.clip(cr * ratio, 2, 250)

    # haematology
    wbc = np.exp(np.log(10.3) + 0.22 * infl - 0.15 * cirr + N(0.34))
    u = rng.random(n)
    wbc = np.where((heme == 1) & (u < 0.30), wbc * 0.15, wbc)
    wbc = np.where((heme == 1) & (u > 0.85), wbc * 4.0, wbc)
    L["wbc_max"] = np.clip(wbc, 0.1, 150)
    hct = (HCT_BASE[cat] + 1.5 * male - 2.0 * ckd - 1.5 * esrd - 1.2 * frail - 1.5 * malig
           - 2.0 * heme - 2.0 * cirr - 1.0 * sev + 1.5 * copd - 2.0 * (bleed - catvec(cat, {GIB: 1.5, TRAUMA: 0.6, SURG: 0.5, CS: 0.5}))
           + N(4.2))
    L["hematocrit_min"] = np.clip(hct, 10, 58)
    plt_ = np.exp(np.log(215) - 0.13 * sev + np.log(0.65) * is_(CS) - 0.70 * cirr
                  - 0.15 * (bleed > 0.4) + 0.05 * frail + N(0.37))
    plt_ = np.where((heme == 1) & (rng.random(n) < 0.5), plt_ * 0.3, plt_)
    L["platelets_min"] = np.clip(plt_, 3, 1200)

    # albumin first (calcium and anion gap depend on it)
    alb = (3.45 - 0.28 * frail - 0.28 * sev - 0.20 * (infl - 0.6 * sev) - 0.55 * cirr - 0.30 * malig
           - 0.15 * esrd - 0.006 * a60 + catvec(cat, {NEURO: 0.3, CM: 0.2, TRAUMA: 0.1, RENMET: 0.2}) + N(0.42))
    alb = np.clip(alb, 1.0, 5.3)
    L["albumin_min"] = alb

    # lactate
    lac = np.exp(np.log(1.65) + 0.38 * hypo + 0.25 * cirr + 0.3 * dka + 0.6 * shock_liver
                 + 0.15 * is_(CS) + N(0.40))
    lac = np.clip(lac, 0.3, 25)
    L["lactate_max"] = lac

    # chemistry
    glu = np.exp(np.log(136) + 0.33 * dm + 0.08 * sev + 0.10 * is_(CS) + N(0.26))
    glu = np.where(dka == 1, np.exp(rng.normal(np.log(520), 0.30, n)), glu)
    L["glucose_max"] = np.clip(glu, 50, 1500)
    siadh = bern(0.04 + 0.03 * is_(NEURO) + 0.03 * malig)
    na = (137.6 - 1.6 * cirr - 1.0 * chf - 0.6 * frail - 0.5 * sev - 0.6 * ckd + 1.0 * is_(NEURO)
          - 4.0 * dka - 7.0 * siadh + N(3.4))
    L["sodium_min"] = np.clip(na, 105, 165)
    k = (4.25 + 0.30 * ckd + 0.45 * esrd + 0.30 * aki + 0.35 * aki_sev + 0.10 * hpos + 0.6 * dka
         + 0.25 * is_(CS) + N(0.48) + rng.exponential(0.15, n))
    L["potassium_max"] = np.clip(k, 2.5, 9.0)
    hco3 = (24.0 - 1.5 * hpos - 2.5 * aki_sev - 1.5 * ckd - 1.0 * esrd + 1.2 * copd
            + 3.0 * copd * is_(RESP) - 12.0 * dka - 0.8 * (lac > 4) + N(3.0))
    hco3 = np.clip(hco3, 3, 48)
    L["bicarbonate_min"] = hco3
    ag = (13.2 + 0.9 * (lac - 1.5) + 2.2 * np.log(np.clip(cr, 0.2, 20) / 0.9) + 11.0 * dka
          - 1.5 * (3.4 - alb) * 0.6 - 0.15 * (hco3 - 24) + N(2.2))
    L["aniongap_max"] = np.clip(ag, 4, 45)
    hyperca = malig * bern(0.06)
    ca = (8.35 + 0.65 * (alb - 3.2) - 0.18 * sev - 0.25 * aki - 0.6 * panc - 0.25 * np.maximum(bleed, 0)
          - 0.2 * esrd + 2.3 * hyperca + N(0.55))
    L["calcium_min"] = np.clip(ca, 4.5, 15)

    # liver / pancreas / haemolysis-tissue
    hep_noise = N(0.40)
    ast = np.exp(np.log(31) + 0.55 * lpos + 0.25 * is_(TRAUMA) + 0.35 * is_(CS) + 0.25 * (cat == CM)
                 + hep_noise + N(0.30) + shock_liver * rng.normal(2.5, 0.8, n))
    alt = np.exp(np.log(25) + 0.45 * lpos - 0.25 * cirr + 0.9 * hep_noise + N(0.32)
                 + shock_liver * rng.normal(2.1, 0.8, n) - 0.004 * a60)
    L["ast_max"] = np.clip(ast, 5, 20000)
    L["alt_max"] = np.clip(alt, 4, 15000)
    bili = np.exp(np.log(0.55) + 0.28 * lpos + 0.95 * cirr + 0.5 * is_(HEP) + 0.12 * hpos
                  + 0.2 * heme + N(0.50))
    L["bilirubin_max"] = np.clip(bili, 0.1, 50)
    ldh = np.exp(np.log(225) + 0.22 * lpos + 0.20 * hpos + 0.35 * malig + 0.55 * heme + 0.12 * infl
                 + 0.2 * is_(RESP) + 0.5 * hep_noise + 0.8 * shock_liver + N(0.33))
    L["ldh_max"] = np.clip(ldh, 80, 15000)
    inr = 1.08 * np.exp(0.06 * sev + 0.28 * cirr + 0.10 * lpos + 0.12 * is_(CS) + 0.05 * np.maximum(bleed, 0)
                        + 0.5 * shock_liver + N(0.09) + warf * rng.normal(0.75, 0.30, n))
    L["inr_max"] = np.clip(inr, 0.8, 15)
    lip = np.exp(np.log(30) + 0.35 * ckd + 0.25 * aki + 0.15 * sev + N(0.60))
    lip = np.where(panc == 1, np.exp(rng.normal(np.log(900), 0.9, n)), lip)
    L["lipase_max"] = np.clip(lip, 3, 20000)

    # ------------------------------------------------------------------ outcome
    # Readmission after an ICU stay is driven by chronic disease burden and
    # vulnerability much more than by the acute physiology of day 1.
    lin = (B0 + 0.35 * frail + 0.40 * ckd + 0.45 * esrd + 0.60 * cirr + 0.55 * malig + 0.30 * heme
           + 0.40 * chf + 0.20 * dm + 0.25 * copd + 0.006 * a60 - 0.0004 * np.maximum(age - 80, 0) ** 2
           + catvec(cat, {CS: -0.5, TRAUMA: -0.5, NEURO: -0.25, GIB: 0.10, HEP: 0.20, SEP: 0.10,
                          RESP: 0.10, RENMET: 0.25})
           + 0.25 * dka + 0.2 * panc + 0.06 * sev
           - 0.25 * (alb - 3.3) - 0.030 * (L["hematocrit_min"] - 32)
           + 0.15 * np.log(L["bun_max"] / 20.0) - 0.025 * (L["sodium_min"] - 138)
           + 0.10 * np.log(L["bilirubin_max"] / 0.6))
    outcome = (rng.random(n) < expit(lin)).astype(int)

    # ---------------------------------------------------- ordering (own stream)
    def ob(p):
        return rgo.random(n) < p

    w = rgo.normal(0, 1, n) + 0.4 * sev      # work-up intensity (team, service, acuity)
    any_labs = ob(0.993)                     # essentially everyone gets routine bloods
    cbc = any_labs & ob(0.994)
    chem = any_labs & ob(0.994)
    M = {}
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        M[c] = cbc & ob(0.998)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        M[c] = chem & ob(0.997)
    M["aniongap_max"] &= M["sodium_min"] & M["bicarbonate_min"]   # computed value
    # Ca/Mg/Phos add-on: very common in ICU, not universal
    M["calcium_min"] = chem & ob(expit(1.9 + 0.5 * sev + 0.3 * w + catvec(cat, {RENMET: 0.6, CS: 0.5, HEP: 0.5})))
    # lactate: blood gas / suspicion of hypoperfusion; routine after cardiac surgery
    M["lactate_max"] = ob(expit(-0.35 + 0.8 * sev + 0.5 * hypo + 0.4 * w
                                + catvec(cat, {CS: 1.8, SEP: 1.0, TRAUMA: 0.8, SURG: 0.6, HEP: 0.6,
                                               GIB: 0.3, NEURO: -0.6, CM: -0.2}) + 0.8 * dka))
    # liver panel: AST/ALT/bilirubin drawn together
    lft = any_labs & ob(expit(-0.75 + 0.45 * sev + 0.5 * w + 0.3 * liver + 1.3 * cirr + 0.4 * malig
                              + catvec(cat, {HEP: 2.5, SEP: 0.8, GIB: 0.7, CS: -0.9, CM: 0.2,
                                             TRAUMA: -0.2, NEURO: -0.2, RENMET: 0.3})))
    M["ast_max"] = lft & ob(0.985)
    M["alt_max"] = lft & ob(0.985)
    M["bilirubin_max"] = lft & ob(0.975)
    # albumin: mostly rides on the liver panel, occasionally alone (nutrition, low Ca)
    M["albumin_min"] = any_labs & np.where(lft, ob(expit(0.75 + 0.3 * frail + 0.3 * w + 0.5 * cirr)),
                                           ob(expit(-2.7 + 0.3 * frail + 0.3 * w)))
    # LDH: haemolysis / lymphoma / PJP / tumour lysis work-up only
    M["ldh_max"] = any_labs & np.where(lft, ob(expit(-1.5 + 1.5 * heme + 0.5 * malig + 0.5 * is_(RESP) + 0.4 * w
                                                     + 0.3 * sev)),
                                       ob(expit(-3.6 + 1.0 * heme + 0.4 * w)))
    # coagulation: routine peri-operatively, with bleeding, liver disease, anticoagulation
    M["inr_max"] = any_labs & ob(expit(0.9 + 0.4 * sev + 0.3 * w + 1.5 * cirr + 2.0 * warf
                                       + catvec(cat, {CS: 2.5, SURG: 1.0, GIB: 1.5, TRAUMA: 1.0, NEURO: 0.8,
                                                      CM: 0.6, HEP: 1.2, SEP: 0.4})))
    # lipase: abdominal pain / suspected pancreatitis only
    M["lipase_max"] = any_labs & ob(expit(-3.6 + 6.0 * panc + 1.2 * lft + 0.3 * w + 0.6 * dka
                                          + catvec(cat, {HEP: 1.0, GIB: 0.6, SURG: 0.3, CS: -1.0, NEURO: -0.5})))

    return age, male, L, M, outcome


def write_csv(n, path):
    age, male, L, M, outcome = simulate(n)
    labs = COLUMNS[2:-1]
    cols = {c: np.round(L[c], DECIMALS[c]) for c in labs}
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(round(age[i]))), str(int(male[i]))]
            for c in labs:
                if M[c][i]:
                    d = DECIMALS[c]
                    row.append(str(int(cols[c][i])) if d == 0 else f"{cols[c][i]:.{d}f}")
                else:
                    row.append("")
            row.append(str(int(outcome[i])))
            wr.writerow(row)


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_rows, out)
