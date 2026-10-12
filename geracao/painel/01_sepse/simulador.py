"""Knowledge-only simulator: adult ICU sepsis cohort, first 24 h labs, in-hospital death.

Usage: python simulador.py N saida.csv

Structure (all parameters are clinical priors, no patient data were used):
  1. latents  : demographics, infection source, comorbid state, acute severity,
                shock, organ dysfunctions (AKI, hypoxic hepatitis, DIC, pancreatitis)
  2. selection: candidates who die or leave the ICU before 30 h are dropped
  3. labs     : conditional on latents, log-normal / bounded, shared noise factors
  4. outcome  : logistic in latents + labs
  5. ordering : separate random stream; panels go missing together,
                suspicion-driven tests depend on the latent state
"""
import csv
import sys

import numpy as np

SEED = 20260111
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1,
            "ldh_max": 0, "inr_max": 1, "lipase_max": 0}
SOURCES = ["pulmonary", "urinary", "abdominal", "skin", "bloodstream", "other"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(float)


def candidates(rng, m):
    """Latent state + labs + outcome for m candidate ICU sepsis admissions."""
    L = {}
    # ---------------- demographics
    young = rng.random(m) < 0.12
    age = np.where(young, rng.normal(42, 11, m), rng.normal(68, 13.0, m))
    age = np.clip(np.round(age), 18, 98)
    male = bern(rng, np.full(m, 0.56))
    a = (age - 65.0) / 10.0

    # ---------------- comorbid state
    cirr = bern(rng, sig(-2.25 - 0.15 * a + 0.3 * male))            # ~9-10 %
    alcohol = bern(rng, np.where(cirr == 1, 0.55, 0.06))
    heme = bern(rng, np.full(m, 0.06))                              # leukaemia/lymphoma/BMT
    solid = bern(rng, sig(-1.9 + 0.25 * a)) * (1 - heme)            # solid tumour
    meta = solid * bern(rng, np.full(m, 0.4))
    diab = bern(rng, sig(-0.75 + 0.12 * a))
    esrd = bern(rng, sig(-2.75 + 0.35 * diab))                      # chronic dialysis
    ckd = bern(rng, sig(-1.6 + 0.45 * a + 0.5 * diab)) * (1 - esrd)
    chf = bern(rng, sig(-1.35 + 0.5 * a + 0.4 * ckd + 0.5 * esrd))
    copd = bern(rng, sig(-1.7 + 0.2 * a))
    warf = bern(rng, sig(-2.6 + 0.45 * a + 0.9 * chf)) * (1 - cirr)  # vitamin K antagonist
    frail = np.clip(rng.normal(0.35 * a + 0.5 * (solid + heme) + 0.4 * esrd + 0.4 * cirr, 1.0),
                    -3, 4)                                          # chronic debility

    # ---------------- infection source (multinomial logit)
    u = np.zeros((m, 6))
    u[:, 0] = 0.75 + 0.5 * copd + 0.3 * heme
    u[:, 1] = 0.10 + 0.25 * a - 0.7 * male + 0.2 * diab
    u[:, 2] = 0.00 + 0.9 * cirr + 0.3 * solid
    u[:, 3] = -1.00 + 0.5 * diab
    u[:, 4] = -0.75 + 1.4 * esrd + 0.6 * heme
    u[:, 5] = -1.40
    g = rng.gumbel(size=(m, 6))
    src = np.argmax(u + g, axis=1)
    pulm, urin, abdo, bsi = [(src == k).astype(float) for k in (0, 1, 2, 4)]

    # ---------------- acute severity and organ dysfunction
    S = rng.normal(0.0, 1.0, m) + 0.25 * cirr + 0.25 * heme + 0.15 * pulm + 0.15 * abdo \
        - 0.30 * urin + 0.10 * a
    shock = bern(rng, sig(-0.75 + 1.25 * S))
    aki = np.clip(0.55 * S + 0.55 * shock + 0.35 * ckd + 0.35 * cirr + 0.2 * urin
                  + rng.normal(-0.35, 0.85, m), 0, None) * (1 - esrd)
    hh = bern(rng, sig(-4.1 + 0.9 * S + 0.9 * shock + 0.6 * chf + 0.5 * cirr))  # shock liver
    dic = bern(rng, sig(-3.3 + 1.0 * S + 0.7 * shock + 0.5 * heme + 0.4 * bsi))
    chol = bern(rng, np.where(abdo == 1, 0.40, 0.03))               # biliary obstruction
    panc = bern(rng, np.where(abdo == 1, 0.12, 0.008))
    neutropenic = bern(rng, np.where(heme == 1, 0.45, np.where(solid == 1, 0.05, 0.004)))
    steroid = bern(rng, sig(-2.2 + 0.8 * shock + 0.8 * copd + 0.6 * heme))

    # shared noise: haemoconcentration/dilution, hepatocellular, renal
    zv = rng.normal(0, 1, m)
    zl = rng.normal(0, 1, m)
    zr = rng.normal(0, 1, m)

    def ln(mu_log, sd):
        return np.exp(mu_log + rng.normal(0, sd, m))

    X = {}
    # ---------------- haematology
    wbc = ln(np.log(13.5) + 0.15 * S + 0.12 * steroid + 0.15 * panc - 0.15 * cirr, 0.48)
    leuko_blast = bern(rng, heme * 0.08)
    wbc = np.where(leuko_blast == 1, ln(np.log(60), 0.6), wbc)
    wbc = np.where(neutropenic == 1, ln(np.log(0.9), 0.9), wbc)
    X["wbc_max"] = np.clip(wbc, 0.1, 250)

    hct = 30.5 + 1.5 * male - 0.9 * S - 2.5 * ckd - 3.5 * esrd - 2.5 * (solid + heme) \
        - 2.5 * cirr - 0.6 * frail + 2.0 * copd - 1.5 * dic + 1.6 * zv + rng.normal(0, 4.6, m)
    X["hematocrit_min"] = np.clip(hct, 12, 58)

    plt = ln(np.log(205) - 0.17 * S - 0.75 * dic - 0.70 * cirr - 0.85 * heme
             - 0.5 * neutropenic - 0.15 * hh + 0.10 * zv, 0.47)
    X["platelets_min"] = np.clip(plt, 3, 1100)

    # ---------------- renal
    cr_base = np.exp(np.log(np.where(male == 1, 0.95, 0.78)) - 0.06 * frail
                     + rng.normal(0, 0.2, m))
    cr_base = np.where(ckd == 1, np.exp(np.log(1.9) + rng.normal(0, 0.33, m)), cr_base)
    cr_base = np.where(esrd == 1, np.exp(np.log(5.6) + rng.normal(0, 0.38, m)), cr_base)
    creat = cr_base * np.exp(0.48 * aki + 0.08 * zr)
    X["creatinine_max"] = np.clip(creat, 0.2, 18)

    ratio = np.exp(np.log(19.0) + 0.06 * a + 0.12 * S + 0.20 * steroid + 0.15 * chf
                   - 0.25 * cirr - 0.55 * esrd + 0.15 * zr + rng.normal(0, 0.33, m))
    X["bun_max"] = np.clip(creat * ratio, 2, 250)

    # ---------------- perfusion / acid-base
    lact = ln(np.log(1.75) + 0.33 * S + 0.42 * shock + 0.30 * cirr + 0.45 * hh
              + 0.15 * (heme + meta), 0.43)
    lact = np.clip(lact, 0.4, 26)
    X["lactate_max"] = lact

    alb = 3.0 - 0.24 * S - 0.45 * cirr - 0.22 * (solid + heme) - 0.18 * frail - 0.10 * abdo \
        + 0.12 * zv + rng.normal(0, 0.48, m)
    alb = np.clip(alb, 1.0, 5.2)
    X["albumin_min"] = alb

    lact_ex = np.clip(lact - 1.5, 0, None)
    uremic = 1.3 * aki + 3.2 * esrd + 0.8 * ckd
    dka = bern(rng, diab * 0.025)
    bicarb = 23.5 - 0.95 * lact_ex - 1.6 * aki - 1.2 * esrd - 0.8 * ckd + 3.5 * copd \
        + 1.0 * chf - 9.0 * dka + rng.normal(0, 3.4, m)
    X["bicarbonate_min"] = np.clip(bicarb, 4, 46)
    ag = 12.5 + 0.85 * lact_ex + uremic + 2.3 * (alb - 3.0) + 10.0 * dka + rng.normal(0, 2.4, m)
    X["aniongap_max"] = np.clip(ag, 4, 45)

    pot = 4.35 + 0.28 * aki + 0.65 * esrd + 0.15 * ckd + 0.10 * S \
        - 0.035 * (np.clip(bicarb, 4, 46) - 23.5) + rng.normal(0, 0.55, m)
    X["potassium_max"] = np.clip(pot, 2.6, 9.0)

    hyperna = bern(rng, sig(-3.2 + 0.4 * a + 0.5 * frail + 0.4 * urin))   # dehydrated elderly
    sod = 137.0 - 0.3 * S - 2.6 * cirr - 1.3 * chf - 0.8 * pulm - 0.6 * (solid + heme) \
        + 9.0 * hyperna - 2.5 * dka + rng.normal(0, 4.1, m)
    X["sodium_min"] = np.clip(sod, 108, 172)

    glu = ln(np.log(148) + 0.36 * diab + 0.07 * S + 0.18 * steroid + 0.10 * panc
             - 0.08 * cirr, 0.33)
    glu = np.where(dka == 1, ln(np.log(520), 0.35), glu)
    X["glucose_max"] = np.clip(glu, 55, 1300)

    hyperca = bern(rng, (solid + heme) * 0.04)
    ca = 7.95 + 0.72 * (alb - 3.0) - 0.14 * S - 0.18 * aki - 0.15 * esrd - 0.9 * panc * 0.5 \
        + 2.8 * hyperca + rng.normal(0, 0.55, m)
    X["calcium_min"] = np.clip(ca, 4.5, 15)

    # ---------------- liver / coagulation / tissue injury
    hh_mult = np.exp(np.log(22.0) + rng.normal(0, 0.95, m))        # x-fold rise in shock liver
    ast = ln(np.log(34) + 0.24 * S + 0.55 * cirr + 0.40 * alcohol + 0.55 * chol
             + 0.30 * panc + 0.45 * zl, 0.50)
    ast = ast * np.where(hh == 1, hh_mult, 1.0)
    alt = ln(np.log(27) + 0.18 * S + 0.20 * cirr - 0.15 * alcohol + 0.65 * chol
             + 0.30 * panc - 0.08 * frail + 0.45 * zl, 0.50)
    alt = alt * np.where(hh == 1, hh_mult * np.exp(rng.normal(-0.45, 0.4, m)), 1.0)
    X["ast_max"] = np.clip(ast, 5, 25000)
    X["alt_max"] = np.clip(alt, 3, 15000)

    bili = ln(np.log(0.65) + 0.20 * S + 1.25 * cirr + 1.0 * chol + 0.55 * hh + 0.30 * dic
              + 0.15 * zl, 0.58)
    X["bilirubin_max"] = np.clip(bili, 0.1, 55)

    inr = ln(np.log(1.22) + 0.07 * S + 0.33 * cirr + 0.28 * dic + 0.30 * hh
             + 0.05 * frail, 0.14)
    inr = inr * np.where(warf == 1, np.exp(np.abs(rng.normal(0.75, 0.40, m))), 1.0)
    X["inr_max"] = np.clip(inr, 0.8, 15)

    ldh = ln(np.log(255) + 0.22 * S + 0.65 * heme + 0.30 * meta + 0.30 * dic
             + 0.20 * pulm * heme + 0.15 * zl, 0.40)
    ldh = ldh * np.where(hh == 1, np.sqrt(hh_mult) * 1.3, 1.0)
    X["ldh_max"] = np.clip(ldh, 80, 20000)

    lip = ln(np.log(27) + 0.20 * aki + 0.25 * esrd + 0.10 * S, 0.62)
    lip = lip * np.where(panc == 1, np.exp(np.log(22) + rng.normal(0, 0.9, m)), 1.0)
    X["lipase_max"] = np.clip(lip, 3, 12000)

    # ---------------- outcome: in-hospital death
    eta = (-3.05 + 0.33 * a + 0.72 * S + 0.30 * shock
           + 0.65 * cirr + 0.55 * heme + 0.30 * solid + 0.75 * meta + 0.20 * chf
           + 0.30 * frail - 0.45 * urin + 0.20 * pulm + 0.10 * abdo
           + 0.32 * np.log(lact / 2.0) + 0.18 * aki + 0.15 * esrd
           + 0.45 * hh + 0.40 * dic + 0.25 * neutropenic
           - 0.30 * (alb - 3.0) + 0.20 * np.log(X["bilirubin_max"] / 0.8)
           - 0.15 * panc * 0 - 0.25 * dka)
    y = bern(rng, sig(eta))

    # ---------------- selection: still in ICU at 30 h
    early_death = bern(rng, sig(-4.6 + 1.2 * S + 0.6 * shock + 0.5 * hh))
    early_out = bern(rng, sig(-1.5 - 1.3 * S - 1.5 * shock + 0.4 * urin))
    keep = (early_death == 0) & (early_out == 0)

    L.update(S=S, shock=shock, aki=aki, hh=hh, dic=dic, chol=chol, panc=panc, cirr=cirr,
             heme=heme, solid=solid, meta=meta, esrd=esrd, ckd=ckd, warf=warf, abdo=abdo,
             pulm=pulm, alcohol=alcohol, neutropenic=neutropenic, chf=chf, dka=dka)
    return age, male, X, y, L, keep


def ordering(rng, X, L):
    """Which tests were drawn in the first 24 h. Returns {col: bool mask measured}."""
    n = len(L["S"])
    S, shock = L["S"], L["shock"]
    M = {}

    def drop(p=0.003):                       # sample-level loss (haemolysed, clotted, QNS)
        return rng.random(n) >= p

    # routine panels: essentially universal in ICU, missing together
    cbc = rng.random(n) < 0.996
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        M[c] = cbc & drop()
    chem = rng.random(n) < 0.996
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        M[c] = chem & drop()
    M["aniongap_max"] = chem & drop(0.006)   # calculated, needs the full electrolyte set
    # Ca/Mg/Phos add-on to the chemistry panel: routine but not universal
    M["calcium_min"] = chem & (rng.random(n) < sig(2.3 + 0.5 * S + 0.6 * L["esrd"]
                                                   + 0.5 * L["aki"]))

    # lactate: sepsis-bundle test, more certain the sicker the patient
    M["lactate_max"] = rng.random(n) < sig(0.75 + 0.85 * S + 1.2 * shock + 0.5 * L["cirr"])

    # coagulation: common (lines, procedures), near-certain on warfarin / liver / bleeding
    M["inr_max"] = rng.random(n) < sig(0.95 + 0.5 * S + 0.5 * shock + 2.0 * L["warf"]
                                       + 1.6 * L["cirr"] + 1.0 * L["dic"] + 0.4 * L["abdo"])

    # hepatic panel: AST/ALT/bilirubin drawn together, ordered on suspicion
    jaund = (X["bilirubin_max"] > 3.0).astype(float)
    lft = rng.random(n) < sig(-0.15 + 0.50 * S + 0.4 * shock + 1.6 * L["cirr"]
                              + 1.3 * L["abdo"] + 1.2 * L["hh"] + 0.8 * jaund
                              + 0.5 * L["alcohol"] + 0.4 * L["heme"])
    for c in ("ast_max", "alt_max", "bilirubin_max"):
        M[c] = lft & drop(0.01)
    # albumin: usually rides with the hepatic panel, rarely alone
    p_alb = np.where(lft, sig(0.75 + 0.3 * L["cirr"] + 0.2 * S), sig(-2.6 + 0.3 * S))
    M["albumin_min"] = rng.random(n) < p_alb

    # LDH: haemolysis / tumour lysis / PCP / lymphoma work-up
    M["ldh_max"] = rng.random(n) < sig(-2.35 + 0.30 * S + 1.9 * L["heme"] + 0.6 * L["solid"]
                                       + 0.8 * L["dic"] + 0.5 * lft + 0.3 * L["pulm"]
                                       + 0.5 * L["neutropenic"])
    # lipase: abdominal pain / suspected pancreatitis
    M["lipase_max"] = rng.random(n) < sig(-2.75 + 1.7 * L["abdo"] + 2.0 * L["panc"]
                                          + 0.6 * lft + 0.5 * L["alcohol"] + 0.8 * L["dka"])
    return M


def simulate(n):
    rng = np.random.default_rng(SEED)            # clinical stream
    rng_ord = np.random.default_rng(SEED + 7919)  # ordering stream (independent)
    m = int(n * 2.2) + 2000
    age, male, X, y, L, keep = candidates(rng, m)
    idx = np.flatnonzero(keep)
    if len(idx) < n:
        raise RuntimeError("not enough candidates survived selection")
    idx = idx[:n]
    age, male, y = age[idx], male[idx], y[idx]
    X = {k: v[idx] for k, v in X.items()}
    L = {k: v[idx] for k, v in L.items()}
    M = ordering(rng_ord, X, L)
    return age, male, X, y, M


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, X, y, M = simulate(n)
    labs = COLS[2:-1]
    txt = {}
    for c in labs:
        d = DECIMALS[c]
        v = np.round(X[c], d)
        txt[c] = [(f"{x:.{d}f}" if ok else "") for x, ok in zip(v, M[c])]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([int(age[i]), int(male[i])] + [txt[c][i] for c in labs] + [int(y[i])])


if __name__ == "__main__":
    main()
