"""Knowledge-only simulator: adult ICU patients with principal diagnosis of
pulmonary embolism, still in ICU at 30 h. Labs = most abnormal value in the
first 24 h. Outcome = in-hospital death.

Usage: python simulador.py 20000 saida.csv

Structure: latents -> labs -> outcome ; separate random stream -> test ordering.
Only numpy + standard library. Fixed seeds, deterministic.
"""
import csv
import sys

import numpy as np

SEED_STATE = 20260611   # patient state, labs, outcome
SEED_ORDER = 77120611   # test-ordering model (independent stream)

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
        "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
        "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
        "inr_max", "lipase_max", "outcome"]

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0,
            "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
            "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1,
            "lipase_max": 0}

OUTCOME_INTERCEPT = -3.90


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    r = np.random.default_rng(SEED_STATE)

    def bern(p):
        return (r.random(n) < p).astype(float)

    def norm(sd=1.0):
        return r.normal(0.0, sd, n)

    # ------------------------------------------------------------------ latents
    # Demographics: mixture of a younger provoked group and an older group.
    young = r.random(n) < 0.22
    age = np.where(young, r.normal(42, 11, n), r.normal(67, 13, n))
    age = np.clip(np.rint(age), 18, 97)
    a = age - 62.0
    male = bern(0.51)

    # Provoking context / comorbid state
    cancer = bern(sig(-1.45 + 0.022 * a))
    metast = cancer * bern(0.55)
    chemo = cancer * bern(0.35)
    postop = bern(np.where(cancer == 1, 0.14, 0.22))        # surgery/trauma/immobility
    ckd = bern(sig(-2.5 + 0.040 * a))
    esrd = ckd * bern(0.14)
    liver = bern(0.04)                                       # chronic liver disease
    cardpulm = bern(sig(-1.6 + 0.030 * a))                   # heart failure / COPD
    dm = bern(sig(-1.4 + 0.015 * a))
    warfarin = bern(0.07)                                    # already on VKA / bridging

    # PE haemodynamic class: 0 lower-risk monitored, 1 submassive, 2 massive
    u = r.random(n)
    p_mass = 0.13 + 0.03 * cardpulm
    p_low = 0.30
    klass = np.where(u < p_mass, 2, np.where(u < p_mass + p_low, 0, 1))
    massive = (klass == 2).astype(float)
    arrest = massive * bern(0.12)                            # resuscitated arrest
    base = np.array([-0.6, 0.2, 1.7])[klass]
    sev = base + norm(0.65) + 0.25 * cardpulm + 0.8 * arrest  # hypoperfusion severity
    sp = np.maximum(sev, 0.0)

    # Secondary states / organ dysfunction
    sepsis = bern(sig(-2.5 + 0.5 * cancer + 0.35 * sev + 0.3 * postop))
    aki = bern(sig(-2.3 + 0.8 * sev + 0.9 * ckd + 0.02 * a + 0.6 * sepsis)) * (1 - esrd)
    shockliver = bern(sig(-4.0 + 1.3 * sev + 1.0 * arrest + 0.5 * cardpulm))
    bleed = bern(sig(-3.1 + 0.6 * postop + 0.6 * massive + 0.3 * cancer))
    frail = (norm(1.0) + 0.6 * cancer + 0.5 * metast + 0.4 * liver + 0.02 * a
             + 0.4 * sepsis + 0.2 * postop)

    # --------------------------------------------------------------------- labs
    L = {}

    wbc = np.exp(np.log(10.8) + 0.10 * sev + 0.30 * sepsis + 0.10 * postop
                 + 0.05 * cancer + norm(0.34))
    neutropenic = chemo * bern(0.22)
    wbc = np.where(neutropenic == 1, wbc * r.uniform(0.08, 0.45, n), wbc)
    L["wbc_max"] = np.clip(wbc, 0.2, 90)

    hct = (33.5 + 1.8 * male - 2.8 * cancer - 1.2 * chemo - 5.0 * bleed
           - 2.2 * postop - 2.0 * ckd - 1.5 * esrd - 1.0 * frail
           - 1.5 * liver + 1.5 * cardpulm * (r.random(n) < 0.3) + norm(4.8))
    L["hematocrit_min"] = np.clip(hct, 13, 56)

    plt = np.exp(np.log(210) - 0.25 * chemo - 0.55 * liver - 0.22 * sepsis
                 - 0.07 * sp - 0.15 * bleed + 0.10 * postop - 0.35 * shockliver
                 + norm(0.40))
    L["platelets_min"] = np.clip(plt, 5, 950)

    lcr = (np.log(0.88) + 0.13 * male + 0.55 * ckd + 1.45 * esrd + 0.62 * aki
           + 0.08 * sp + 0.003 * a - 0.06 * frail * 0.5 + norm(0.23))
    creat = np.clip(np.exp(lcr), 0.3, 16)
    L["creatinine_max"] = creat

    bun = np.exp(np.log(17) + 0.85 * (lcr - np.log(0.88)) + 0.008 * a
                 + 0.12 * sp + 0.25 * bleed + 0.10 * cardpulm - 0.25 * esrd
                 + norm(0.30))
    L["bun_max"] = np.clip(bun, 3, 220)

    glu = np.exp(np.log(134) + 0.32 * dm + 0.07 * sp + 0.18 * arrest
                 + 0.06 * sepsis + norm(0.27) + 0.25 * dm * norm(1.0) * 0.6)
    L["glucose_max"] = np.clip(glu, 62, 900)

    lact = np.exp(np.log(1.45) + 0.36 * sp + 0.08 * np.minimum(sev, 0)
                  + 0.55 * arrest + 0.45 * shockliver + 0.25 * liver
                  + 0.22 * sepsis + norm(0.38))
    lact = np.clip(lact, 0.4, 26)
    L["lactate_max"] = lact

    alb = (3.65 - 0.38 * frail - 0.12 * sp - 0.30 * liver - 0.15 * sepsis
           + norm(0.42))
    alb = np.clip(alb, 1.2, 5.2)
    L["albumin_min"] = alb

    bic = (24.3 - 1.25 * (lact - 1.45) - 1.6 * aki - 1.0 * ckd - 1.0 * esrd
           + 2.2 * cardpulm * (r.random(n) < 0.45) - 0.8 * sepsis + norm(2.9))
    L["bicarbonate_min"] = np.clip(bic, 5, 45)

    ag = (13.3 + 0.95 * (lact - 1.45) + 1.8 * (lcr - np.log(0.88))
          + 0.8 * aki + 1.5 * esrd + 0.9 * (alb - 3.5) + 0.004 * (glu - 134)
          + norm(2.3))
    L["aniongap_max"] = np.clip(ag, 5, 42)

    hyperca = cancer * bern(0.04)
    ca = (8.55 + 0.65 * (alb - 3.5) - 0.18 * sp - 0.25 * aki - 0.30 * esrd
          - 0.35 * bleed + 2.6 * hyperca + norm(0.52))
    L["calcium_min"] = np.clip(ca, 5.0, 15.5)

    na = (138.2 - 1.1 * cancer - 1.8 * liver - 1.2 * cardpulm - 0.5 * frail
          - 0.5 * sp + 0.6 * postop + norm(3.7))
    L["sodium_min"] = np.clip(na, 110, 168)

    k = (4.25 + 0.45 * aki + 0.30 * ckd + 0.55 * esrd + 0.07 * (lact - 1.45)
         + 0.20 * arrest + norm(0.52))
    L["potassium_max"] = np.clip(k, 2.6, 8.8)

    livmet = metast * bern(0.35)
    last = (np.log(31) + 0.22 * sp + 2.3 * shockliver + 0.55 * liver
            + 0.50 * livmet + 0.60 * arrest + 0.20 * postop + norm(0.50))
    L["ast_max"] = np.clip(np.exp(last), 6, 20000)
    lalt = (np.log(27) + 0.80 * (last - np.log(31)) - 0.30 * liver
            - 0.004 * a + norm(0.42))
    L["alt_max"] = np.clip(np.exp(lalt), 4, 15000)

    bili = np.exp(np.log(0.58) + 0.16 * sp + 0.55 * shockliver + 1.05 * liver
                  + 0.50 * livmet + 0.20 * sepsis + norm(0.48))
    L["bilirubin_max"] = np.clip(bili, 0.1, 45)

    ldh = np.exp(np.log(270) + 0.16 * sp + 0.95 * shockliver + 0.35 * metast
                 + 0.15 * cancer + 0.15 * sepsis + 0.3 * arrest + norm(0.36))
    L["ldh_max"] = np.clip(ldh, 90, 15000)

    inr = np.exp(np.log(1.18) + 0.05 * sp + 0.42 * shockliver + 0.33 * liver
                 + 0.04 * np.maximum(frail, 0) + 0.10 * sepsis
                 + warfarin * r.uniform(0.3, 1.0, n) + norm(0.13))
    L["inr_max"] = np.clip(inr, 0.8, 14)

    pancr = bern(0.015)
    lip = np.exp(np.log(30) + 0.30 * aki + 0.35 * esrd + 0.10 * sp
                 + pancr * r.uniform(1.6, 3.5, n) + norm(0.60))
    L["lipase_max"] = np.clip(lip, 3, 6000)

    # ------------------------------------------------------------------ outcome
    # Latent state + true lab values (whether or not they end up being measured).
    logit = (OUTCOME_INTERCEPT
             + 0.036 * a
             + 0.85 * cancer + 0.75 * metast
             + 0.45 * sp + 0.90 * arrest
             + 0.50 * np.log(lact / 1.45)
             + 0.45 * aki + 0.25 * esrd + 0.30 * np.log(bun / 17.0)
             + 0.60 * shockliver + 0.60 * liver + 0.25 * np.log(bili / 0.58)
             + 0.65 * sepsis + 0.45 * bleed
             - 0.50 * (alb - 3.5)
             + 0.25 * cardpulm
             - 0.30 * postop * (1 - cancer)
             - 0.04 * (na - 138) * (na < 138)
             - 0.20 * np.log(plt / 210.0)
             + 0.06 * male)
    outcome = (r.random(n) < sig(logit)).astype(int)

    # ------------------------------------------------- test ordering (own stream)
    o = np.random.default_rng(SEED_ORDER)

    def ob(p):
        return o.random(n) < p

    work = o.normal(0.0, 1.0, n)        # clinician/unit propensity to work up broadly

    cbc = ob(0.993)
    chem = ob(0.993)
    m = {}
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        m[c] = cbc
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        m[c] = chem
    m["glucose_max"] = chem & ob(0.995)
    # Ca/Mg/Phos add-on: routine in most ICU order sets, more consistent if sicker
    m["calcium_min"] = chem & ob(sig(2.2 + 0.45 * sev + 0.5 * work + 0.6 * aki))
    # Coagulation panel: near-universal with heparin / thrombolysis decisions
    m["inr_max"] = ob(sig(2.5 + 0.35 * sev + 1.5 * warfarin + 0.8 * liver
                          + 0.7 * bleed + 0.3 * work))
    # Lactate: on suspicion of hypoperfusion (blood gas)
    m["lactate_max"] = ob(sig(-0.75 + 1.05 * sev + 0.9 * sepsis + 2.0 * arrest
                              + 0.6 * shockliver + 0.4 * liver + 0.5 * work))
    # Hepatic panel: AST/ALT/bilirubin drawn together
    lft = ob(sig(-0.55 + 0.45 * sev + 1.2 * liver + 0.55 * cancer + 0.5 * sepsis
                 + 1.0 * shockliver + 0.3 * frail * 0.5 + 0.75 * work))
    m["ast_max"] = lft
    m["alt_max"] = lft
    m["bilirubin_max"] = lft & ob(0.985)
    # Albumin: mostly rides with the hepatic panel, more if malnourished/cancer
    m["albumin_min"] = np.where(lft, ob(sig(0.55 + 0.25 * frail + 0.3 * liver)),
                                ob(sig(-3.0 + 0.3 * frail)))
    # LDH: targeted (malignancy, haemolysis, tissue injury)
    m["ldh_max"] = ob(sig(-2.75 + 0.7 * cancer + 0.35 * sev + 0.8 * lft
                          + 0.5 * shockliver + 0.5 * work))
    # Lipase: abdominal complaint work-up, usually alongside the hepatic panel
    m["lipase_max"] = ob(sig(-3.3 + 1.2 * lft + 1.5 * pancr + 0.2 * sev
                             + 0.4 * work))

    return age.astype(int), male.astype(int), L, m, outcome


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, L, m, outcome = simulate(n)
    labs = COLS[2:-1]
    txt = {}
    for c in labs:
        d = DECIMALS[c]
        v = np.round(L[c], d)
        meas = np.asarray(m[c], dtype=bool)
        fmt = "%d" if d == 0 else "%." + str(d) + "f"
        txt[c] = [(fmt % x) if ok else "" for x, ok in zip(v, meas)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([age[i], male[i]] + [txt[c][i] for c in labs] + [outcome[i]])


if __name__ == "__main__":
    main()
