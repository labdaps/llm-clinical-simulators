"""Knowledge-only simulator: adult ICU patients with traumatic intracranial injury
(still in ICU at 30 h), first-24h worst labs, in-hospital death.

Usage: python simulador.py 20000 saida.csv

Structure
  1. latents   : subtype, age/sex, comorbid state, brain-injury severity,
                 extracranial injury / shock, coagulopathy
  2. labs      : conditional on latents (log-normal / bounded normal, shared noise)
  3. outcome   : logistic in latents + true labs
  4. ordering  : separate random stream; panels go missing together
No data were used: every number below is a clinical prior.
"""
import csv
import sys

import numpy as np

SEED_PHYS = 20261011
SEED_ORDER = 77110426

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


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    r = np.random.default_rng(SEED_PHYS)

    # ------------------------------------------------------------ 1. latents
    # subtype: 0 elderly ground-level fall (SDH), 1 high-energy polytrauma,
    #          2 isolated TBI mid-age (fall/assault/bike), 3 alcohol-related
    sub = r.choice(4, size=n, p=[0.46, 0.22, 0.20, 0.12])
    age = np.where(sub == 0, r.normal(78, 9, n),
          np.where(sub == 1, 18 + r.gamma(2.2, 10.5, n),
          np.where(sub == 2, r.normal(52, 14, n), r.normal(51, 12, n))))
    age = np.clip(np.rint(age), 18, 98)
    p_male = np.array([0.52, 0.74, 0.66, 0.82])[sub]
    male = (r.random(n) < p_male).astype(int)
    a60 = (age - 60.0) / 10.0
    old = np.clip((age - 65) / 10.0, 0, None)

    # comorbid state
    ckd = r.random(n) < sig(-3.3 + 0.55 * old + 0.3 * (sub == 0))
    esrd = ckd & (r.random(n) < 0.12)
    diab = r.random(n) < sig(-2.2 + 0.35 * np.clip(a60 + 1, 0, 3))
    cirr = r.random(n) < np.where(sub == 3, 0.16, 0.025)
    alcohol = (sub == 3) | (r.random(n) < 0.06)
    p_warf = sig(-4.2 + 1.0 * np.clip((age - 55) / 10.0, 0, 3))
    warf = r.random(n) < p_warf            # vitamin K antagonist on admission
    frail = r.random(n) < sig(-2.5 + 0.9 * old)

    # brain-injury severity (GCS / mass-lesion axis), standardised-ish
    brain = r.normal(0, 1, n) + np.array([-0.05, 0.35, -0.15, -0.10])[sub] \
        + 0.25 * warf
    # extracranial injury / haemorrhagic shock: mostly polytrauma, right-skewed
    shock = np.where(sub == 1, r.gamma(1.6, 0.75, n), r.gamma(0.7, 0.35, n))
    shock = np.clip(shock, 0, 5)
    sick = 0.6 * brain + 0.8 * shock        # global acuity, used by ordering

    # ---------------------------------------------------------------- 2. labs
    z = lambda s=1.0: r.normal(0, s, n)
    L = {}

    # trauma-induced coagulopathy (tissue factor release from brain + shock)
    tic = np.clip(0.10 * np.clip(brain, 0, None) + 0.14 * shock + z(0.06), 0, None)

    L["wbc_max"] = np.clip(11.8 * np.exp(0.10 * brain + 0.13 * shock - 0.03 * a60
                                         + z(0.36)), 0.6, 70)
    hct = 35.0 + 2.2 * male - 3.3 * shock - 0.7 * old - 3.0 * ckd - 3.0 * cirr \
        - 1.5 * frail - 0.6 * np.clip(brain, 0, None) + z(4.3)
    L["hematocrit_min"] = np.clip(hct, 12, 56)
    L["platelets_min"] = np.clip(200 * np.exp(-0.16 * shock - 0.07 * brain
                                              - 0.55 * cirr - 0.18 * alcohol
                                              - 0.03 * a60 + z(0.34)), 8, 900)

    # kidney axis
    aki = np.clip(0.20 * shock + 0.10 * old * (r.random(n) < 0.3) + z(0.10), 0, None)
    lcr = np.log(0.78 + 0.17 * male) + 0.035 * a60 + 0.80 * ckd + 1.0 * esrd \
        + aki + z(0.22)
    creat = np.clip(np.exp(lcr), 0.3, 15)
    L["creatinine_max"] = creat
    L["bun_max"] = np.clip(15.5 * (creat / 0.9) ** 0.75 * np.exp(0.07 * a60
                           + 0.10 * frail + z(0.30)), 3, 180)

    L["glucose_max"] = np.clip(138 * np.exp(0.10 * brain + 0.07 * shock
                                            + 0.33 * diab + 0.02 * a60
                                            + z(0.23)), 55, 900)

    alb = 3.65 - 0.28 * shock - 0.10 * old - 0.65 * cirr - 0.30 * frail \
        - 0.08 * np.clip(brain, 0, None) + z(0.48)
    alb = np.clip(alb, 1.2, 5.2)
    L["albumin_min"] = alb

    lac = 1.75 * np.exp(0.33 * shock + 0.13 * brain + 0.28 * alcohol + 0.30 * cirr
                        + z(0.42))
    lac = np.clip(lac, 0.4, 22)
    L["lactate_max"] = lac

    # hypertonic saline / mannitol / DI push sodium up with brain severity;
    # elderly (thiazides, SIADH) and alcohol users sit lower
    na = 138.6 + 1.1 * brain + 0.9 * np.clip(brain - 1, 0, None) - 0.5 * old \
        - 1.6 * alcohol - 1.5 * cirr + z(3.1)
    L["sodium_min"] = np.clip(na, 112, 165)

    L["potassium_max"] = np.clip(4.15 + 0.38 * np.log(creat / 0.9) + 0.14 * shock
                                 + 0.5 * esrd + np.abs(z(0.30)) * 0.9 + z(0.30),
                                 2.6, 8.0)
    ab = z(1.0)                                   # shared acid-base noise
    bic = 24.0 - 1.1 * (lac - 1.75) * 0.9 - 0.9 * shock - 1.8 * ckd - 1.5 * esrd \
        - 0.4 * np.clip(brain, 0, None) + 1.6 * ab + z(1.9)
    L["bicarbonate_min"] = np.clip(bic, 5, 40)
    ag = 13.2 + 0.85 * (lac - 1.75) + 2.2 * np.log(creat / 0.9) + 1.2 * alcohol \
        + 0.5 * (alb - 3.6) - 0.7 * ab + z(2.0)
    L["aniongap_max"] = np.clip(ag, 4, 40)

    L["calcium_min"] = np.clip(8.45 - 0.30 * shock - 0.12 * np.clip(brain, 0, None)
                               + 0.45 * (alb - 3.6) - 0.3 * esrd + z(0.48),
                               5.0, 11.5)

    # liver / tissue injury (shared hepatocellular noise)
    hz = z(0.50)
    L["ast_max"] = np.clip(34 * np.exp(0.42 * shock + 0.60 * alcohol + 0.55 * cirr
                                       + 0.05 * brain + hz + z(0.35)), 8, 12000)
    L["alt_max"] = np.clip(26 * np.exp(0.36 * shock + 0.25 * alcohol + 0.20 * cirr
                                       - 0.05 * a60 + hz + z(0.33)), 5, 9000)
    L["bilirubin_max"] = np.clip(0.60 * np.exp(0.95 * cirr + 0.12 * shock
                                               + 0.15 * alcohol + z(0.48)), 0.1, 35)
    L["ldh_max"] = np.clip(255 * np.exp(0.28 * shock + 0.10 * brain + 0.15 * cirr
                                        + 0.3 * hz + z(0.33)), 90, 6000)
    inr = 1.08 * np.exp(z(0.07)) + tic + 0.45 * cirr * np.exp(z(0.3))
    inr = np.where(warf, inr + np.clip(1.3 * np.exp(z(0.40)), 0.2, 8), inr)
    L["inr_max"] = np.clip(inr, 0.8, 12)
    L["lipase_max"] = np.clip(30 * np.exp(0.35 * alcohol + 0.22 * shock
                                          + 0.25 * np.log(creat / 0.9)
                                          + z(0.65)), 4, 5000)

    # ------------------------------------------------------------- 3. outcome
    # IMPACT-like: age, brain severity, hypotension/shock, glucose, anaemia,
    # coagulopathy; plus anticoagulation, renal and hepatic reserve.
    lp = (-3.40
          + 0.48 * a60
          + 1.10 * brain + 0.25 * np.clip(brain - 1, 0, None)
          + 0.38 * shock
          + 0.35 * warf + 0.55 * cirr + 0.35 * frail + 0.30 * esrd
          + 0.50 * np.log(L["glucose_max"] / 138)
          + 0.45 * np.log(lac / 1.75)
          + 0.55 * np.log(L["inr_max"] / 1.1)
          - 0.35 * np.log(L["platelets_min"] / 200)
          + 0.30 * np.log(creat / 0.9)
          - 0.020 * (L["hematocrit_min"] - 34)
          + 0.045 * (L["sodium_min"] - 139)
          - 0.25 * (alb - 3.6)
          - 0.03 * (L["bicarbonate_min"] - 24))
    outcome = (r.random(n) < sig(lp)).astype(int)

    # ------------------------------------------------------------ 4. ordering
    o = np.random.default_rng(SEED_ORDER)
    poly = (sub == 1).astype(float)
    M = {}
    cbc = o.random(n) < 0.994                    # CBC: one tube
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        M[c] = cbc
    chem = o.random(n) < 0.994                   # basic metabolic panel
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        M[c] = chem & (o.random(n) < 0.998)
    M["aniongap_max"] = M["aniongap_max"] & M["bicarbonate_min"] & M["sodium_min"]
    M["glucose_max"] = chem & (o.random(n) < 0.995)
    # Ca/Mg/Phos add-on: usual in ICU, more so in the sicker
    M["calcium_min"] = chem & (o.random(n) < sig(2.3 + 0.5 * sick))
    # coagulation: near-routine in intracranial haemorrhage, certain if anticoagulated
    M["inr_max"] = o.random(n) < sig(2.4 + 0.5 * sick + 2.0 * warf + 1.0 * cirr
                                     + 0.3 * old)
    # lactate: gas-based, on suspicion of hypoperfusion / ventilated patients
    M["lactate_max"] = o.random(n) < sig(-0.75 + 0.85 * sick + 0.9 * poly
                                         + 0.4 * alcohol)
    # hepatic panel: ordered as a block (trauma panel, alcohol, liver disease)
    lft = o.random(n) < sig(-1.35 + 0.40 * sick + 1.0 * poly + 0.9 * alcohol
                            + 1.3 * cirr + 0.3 * warf)
    M["ast_max"] = lft
    M["alt_max"] = lft
    M["bilirubin_max"] = lft & (o.random(n) < 0.97)
    M["albumin_min"] = np.where(lft, o.random(n) < 0.72,
                                o.random(n) < sig(-3.3 + 0.3 * sick + 0.5 * frail))
    M["ldh_max"] = np.where(lft, o.random(n) < sig(-1.9 + 0.3 * sick),
                            o.random(n) < 0.015)
    M["lipase_max"] = np.where(lft, o.random(n) < sig(-1.2 + 0.9 * poly
                                                      + 0.7 * alcohol),
                               o.random(n) < 0.012)

    return age.astype(int), male, L, M, outcome


def write(n, path):
    age, male, L, M, outcome = simulate(n)
    labs = COLS[2:-1]
    txt = {}
    for c in labs:
        d = DECIMALS[c]
        v = np.round(L[c], d)
        fmt = "%d" if d == 0 else "%." + str(d) + "f"
        txt[c] = [(fmt % x) if m else "" for x, m in zip(v, M[c])]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([age[i], male[i]] + [txt[c][i] for c in labs] + [outcome[i]])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write(n, out)
