"""Knowledge-only simulator: unselected adult ICU cohort (ICU stay >= 30 h),
labs = most abnormal value in the first 24 h, outcome = death in the ICU.

Structure (generative / causal):
  1. Latents: admission category (case mix) and subtypes, age, sex,
     chronic comorbidities, global severity, organ-dysfunction latents
     (hypoperfusion, inflammation, kidney injury, hepatocellular injury,
     bleeding, DIC, hemolysis, muscle injury, ketoacidosis).
  2. Labs conditional on latents (log-normal / bounded normal, shared latents
     give the correlations: BUN-creatinine, AST-ALT-LDH, lactate-AG-HCO3,
     albumin-calcium, liver-INR-platelets...).
  3. Outcome: logistic in latent state + labs.
  4. Test-ordering model on a separate random stream: routine panels
     (CBC, chemistry) drawn together; coag, lactate, LFT panel, albumin,
     LDH, lipase ordered by case type and suspicion, more when sicker.

Usage: python simulador.py N output.csv
Only standard library + numpy. Fixed seed, deterministic.
"""
import csv
import sys

import numpy as np

SEED = 13013
ORDER_SEED = 99113  # independent stream for the test-ordering model

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

# Admission categories (case mix of ICU stays lasting >= 30 h, academic US hospital)
CATS = ["sepsis", "resp", "card_surg", "card_med", "gen_surg", "trauma",
        "neuro", "gi_bleed", "liver", "metab_tox", "pancreatitis", "other"]
CAT_P = [0.17, 0.12, 0.12, 0.11, 0.10, 0.06, 0.10, 0.06, 0.03, 0.07, 0.02, 0.04]
AGE_MU = [67, 66, 66, 70, 62, 48, 64, 63, 55, 42, 52, 60]
AGE_SD = [15, 15, 10, 14, 15, 20, 16, 15, 11, 16, 15, 15]
MALE_P = [0.53, 0.52, 0.70, 0.58, 0.55, 0.72, 0.52, 0.60, 0.63, 0.50, 0.58, 0.52]
SEV_MU = [0.6, 0.4, -0.5, 0.0, -0.1, 0.0, 0.0, -0.1, 0.6, -0.6, 0.1, 0.2]

OUTCOME_INTERCEPT = -4.1


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def lookup(table, cat):
    return np.asarray(table, dtype=float)[cat]


def simulate(n, seed=SEED, order_seed=ORDER_SEED):
    rng = np.random.default_rng(seed)
    ro = np.random.default_rng(order_seed)

    # ---------------- 1. latent structure ----------------
    cat = rng.choice(len(CATS), size=n, p=CAT_P)
    C = {name: (cat == i).astype(float) for i, name in enumerate(CATS)}
    u = lambda: rng.random(n)

    age = np.clip(np.round(rng.normal(lookup(AGE_MU, cat), lookup(AGE_SD, cat))), 18, 95)
    male = (u() < lookup(MALE_P, cat)).astype(int)
    a10 = (age - 60.0) / 10.0

    # subtypes
    arrest = C["card_med"] * (u() < 0.18)                       # post-cardiac-arrest
    cardshock = C["card_med"] * (1 - arrest) * (u() < 0.14)     # cardiogenic shock
    dka = C["metab_tox"] * (u() < 0.50)
    tox = C["metab_tox"] * (1 - dka)
    apap = tox * (u() < 0.08)                                   # acetaminophen hepatotoxicity
    seizure = C["neuro"] * (u() < 0.20)
    neuro_bleed = C["neuro"] * (1 - seizure) * (u() < 0.45)    # ICH / SAH
    abd_surg = C["gen_surg"] * (u() < 0.55)                     # emergent abdominal
    copd = C["resp"] * (u() < 0.35)
    hemonc = C["other"] * (u() < 0.40)
    alc_hep = C["liver"] * (u() < 0.30)                         # alcoholic hepatitis
    # some ICU patients are already septic under other labels
    sep_any = np.clip(C["sepsis"] + (C["resp"] + abd_surg + C["liver"] + hemonc) * (u() < 0.25), 0, 1)

    # chronic comorbidities
    diabetes = (u() < expit(-1.0 + 0.20 * a10 + 0.4 * (C["card_med"] + C["card_surg"])))
    diabetes = np.maximum(diabetes, dka).astype(float)
    ckd = (u() < expit(-2.2 + 0.35 * a10 + 0.5 * (C["card_med"] + C["card_surg"]) + 0.6 * diabetes)).astype(float)
    esrd = ckd * (u() < 0.22)
    cirrh = np.where(C["liver"] == 1, u() < 0.85,
                     u() < expit(-3.4 + 1.9 * C["gi_bleed"] + 0.3 * C["sepsis"])).astype(float)
    malig = np.maximum(hemonc, u() < expit(-2.1 + 0.15 * a10 + 0.4 * C["sepsis"] + 0.3 * C["resp"])).astype(float)
    chemo = malig * (u() < 0.25)
    chf = (u() < expit(-2.0 + 0.30 * a10 + 1.5 * C["card_med"] + 0.8 * C["card_surg"])).astype(float)
    anticoag = (u() < expit(-2.4 + 0.30 * a10 + 0.7 * C["card_med"] + 0.6 * neuro_bleed)).astype(float)
    vka = anticoag * (u() < 0.45)

    # global severity
    S = rng.normal(lookup(SEV_MU, cat) + 0.10 * a10 + 0.30 * malig + 0.25 * cirrh + 0.15 * ckd
                   + 1.2 * arrest + 1.0 * cardshock + 1.0 * apap + 0.5 * neuro_bleed, 0.9)

    # organ dysfunction latents
    h = (0.7 * S + 0.7 * sep_any + 0.2 * C["card_surg"] + 1.0 * cardshock + 1.2 * arrest
         + 0.3 * C["gi_bleed"] + 0.4 * C["trauma"] + 0.2 * C["gen_surg"] + 0.3 * C["liver"]
         + 0.2 * dka - 0.6 * C["neuro"] + rng.normal(0, 0.7, n) - 0.5)
    hp = softplus(1.3 * h) / 1.3                                  # hypoperfusion 0..~4
    infl = (1.2 * sep_any + 0.6 * abd_surg + 0.5 * C["resp"] + 0.8 * C["pancreatitis"]
            + 0.5 * C["card_surg"] + 0.6 * C["trauma"] + 0.3 * C["liver"] + 0.3 * S
            + rng.normal(0, 0.6, n))
    k = (0.5 * S + 0.5 * hp + 0.3 * sep_any + 0.5 * cardshock + 0.6 * dka + 0.5 * C["liver"]
         + 0.2 * C["card_surg"] + 0.3 * chf + rng.normal(0, 0.7, n) - 1.1)
    aki = softplus(1.2 * k) / 1.2
    hepinj = softplus(1.6 * (hp - 1.6) + rng.normal(0, 0.5, n)) / 1.6 + apap * rng.uniform(2.5, 5.0, n) \
        + alc_hep * 0.8 + 0.4 * C["liver"] * (1 - alc_hep) * rng.random(n)
    bleed = (1.0 * C["gi_bleed"] + 0.8 * C["trauma"] + 0.4 * C["gen_surg"] + 0.9 * C["card_surg"]
             + 0.15 * anticoag + rng.normal(0, 0.35, n))
    dic = sep_any * softplus(S - 0.3) + 0.5 * C["trauma"] * softplus(S)
    hemolysis = (u() < 0.02 + 0.03 * hemonc + 0.02 * C["card_surg"]) * rng.uniform(0.3, 1.2, n)
    muscle = 0.6 * C["trauma"] + 0.8 * arrest + 0.6 * seizure + 0.5 * C["card_surg"] \
        + 0.4 * tox * (u() < 0.3) + 0.2 * rng.random(n)
    keto = dka * rng.gamma(4.0, 3.5, n)                          # unmeasured anion excess, mEq/L

    # ---------------- 2. laboratory values ----------------
    N = lambda sd: rng.normal(0, sd, n)

    # CBC
    leukopenic = (u() < 0.05 * sep_any + 0.5 * chemo).astype(bool)
    wbc = np.exp(np.log(9.0) + 0.38 * infl + 0.08 * S + 0.25 * arrest + 0.15 * C["trauma"]
                 + 0.35 * dka + 0.2 * seizure + N(0.32))
    wbc = np.where(leukopenic, np.exp(np.log(1.6) + N(0.6)), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = (35.5 - 3.0 * (1 - male) - 4.5 * bleed - 2.0 * C["card_surg"] - 0.9 * S - 2.5 * ckd
           - 2.0 * malig - 3.0 * cirrh - 3.0 * hemolysis + 1.5 * dka + N(3.8))
    hct = np.clip(hct, 12, 60)

    plt = np.exp(np.log(215) - 0.55 * cirrh - 0.35 * dic - 0.30 * C["card_surg"] - 0.15 * bleed
                 - 0.8 * chemo - 0.4 * hemonc - 0.10 * S + 0.08 * infl + N(0.42))
    plt = np.clip(plt, 2, 1200)

    # kidney
    bun = np.exp(np.log(17) + 0.55 * aki + 0.6 * ckd + 1.0 * esrd + 0.45 * C["gi_bleed"]
                 + 0.08 * a10 + 0.15 * chf + 0.10 * S - 0.2 * cirrh + N(0.35))
    bun = np.clip(bun, 2, 250)
    creat = np.exp(np.log(0.82 + 0.22 * male) + 0.60 * aki + 0.65 * ckd + 1.5 * esrd
                   - 0.03 * a10 - 0.12 * cirrh + 0.1 * muscle + N(0.22))
    creat = np.clip(creat, 0.2, 20)

    # glucose (max)
    glu = np.exp(np.log(120) + 0.45 * diabetes + 0.06 * S + 0.10 * hp + 0.10 * infl
                 + 0.15 * C["card_surg"] + 0.15 * arrest + N(0.22))
    glu = np.where(dka == 1, np.exp(np.log(470) + N(0.35)), glu)
    glu = np.clip(glu, 40, 1500)

    # albumin / calcium
    alb = (3.3 - 0.20 * S - 0.20 * infl - 0.55 * cirrh - 0.30 * malig - 0.15 * sep_any
           - 0.25 * C["card_surg"] - 0.004 * (age - 60) + 0.2 * dka + 0.15 * tox + N(0.42))
    alb = np.clip(alb, 1.0, 5.3)
    hypercal = malig * (u() < 0.04)
    ca = (8.45 + 0.70 * (alb - 3.2) - 0.20 * aki - 0.7 * C["pancreatitis"] - 0.12 * hp
          - 0.3 * C["card_surg"] + 2.0 * hypercal + N(0.45))
    ca = np.clip(ca, 4.0, 15.5)

    # acid-base
    lac = np.exp(np.log(1.25) + 0.55 * hp + 0.35 * C["liver"] + 0.5 * seizure + 0.3 * tox
                 + 0.3 * dka + 0.30 * C["card_surg"] + 0.15 * hepinj + N(0.33))
    lac = np.clip(lac, 0.3, 30)
    uremic = 1.0 * aki + 1.8 * esrd
    ag = (13.0 + 2.0 * (alb - 3.2) + 0.9 * (lac - 1.5) + keto + uremic
          + 2.0 * tox * (u() < 0.15) + N(2.0))
    ag = np.clip(np.round(ag), 3, 50)
    nongap = (1.3 * sep_any + 1.0 * aki + 0.8 * C["card_surg"] + 0.8 * C["trauma"]
              + 1.0 * dka + 0.5 * C["gen_surg"] + np.abs(N(1.2)))
    hco3 = (25.5 - 0.85 * np.maximum(ag - 12, 0) - nongap - 0.3 * S + 5.5 * copd * (u() < 0.6)
            + N(1.8))
    hco3 = np.clip(hco3, 3, 50)

    # sodium (min)
    na = (138.5 - 3.0 * cirrh - 2.0 * chf - 1.6 * np.maximum(glu - 150, 0) / 100.0
          - 6.0 * C["neuro"] * (u() < 0.12) + 6.0 * neuro_bleed * (u() < 0.15)
          - 0.4 * S - 1.5 * tox * (u() < 0.2) + 1.0 * dka + N(3.2))
    na = np.clip(np.round(na), 105, 175)

    # potassium (max)
    kmax = (4.2 + 0.35 * aki + 0.6 * esrd + 0.15 * ckd + 0.9 * dka + 0.04 * (24 - hco3)
            + 0.30 * muscle * C["trauma"] + 0.2 * hemolysis + 0.15 * C["card_surg"] + N(0.45))
    kmax = np.clip(kmax, 2.2, 9.0)

    # liver panel, LDH
    z_liv = N(0.45)  # shared noise -> AST/ALT/LDH correlation
    ast = np.exp(np.log(29) + 1.45 * hepinj + 0.55 * cirrh + 0.45 * alc_hep + 0.55 * muscle
                 + 0.12 * S + z_liv + N(0.25))
    alt = np.exp(np.log(23) + 1.30 * hepinj + 0.10 * cirrh + 0.15 * muscle + 0.08 * S
                 + 0.85 * z_liv + N(0.3))
    ast = np.clip(ast, 5, 25000)
    alt = np.clip(alt, 3, 15000)
    bili = np.exp(np.log(0.6) + 1.15 * cirrh + 0.4 * C["liver"] + 0.6 * alc_hep
                  + 0.25 * sep_any * softplus(S) + 0.35 * hepinj + 1.0 * hemolysis
                  + 0.08 * S + 0.1 * C["card_surg"] + N(0.45))
    bili = np.clip(bili, 0.1, 50)
    ldh = np.exp(np.log(235) + 0.50 * hepinj + 0.22 * hp + 0.45 * hemonc + 1.0 * hemolysis
                 + 0.30 * muscle + 0.08 * S + 0.4 * z_liv + N(0.28))
    ldh = np.clip(ldh, 80, 30000)

    # coagulation
    inr = np.exp(np.log(1.1) + 0.32 * cirrh + 0.25 * C["liver"] + 0.22 * hepinj
                 + 0.08 * dic + 0.18 * C["card_surg"] + 0.05 * S + 0.55 * vka
                 + 0.05 * anticoag + N(0.09))
    inr = np.clip(inr, 0.8, 15)

    # lipase
    lip = np.exp(np.log(30) + C["pancreatitis"] * (np.log(20) + N(0.8)) + 0.30 * aki
                 + 0.30 * esrd + 0.6 * dka + 0.20 * sep_any + 0.3 * C["liver"]
                 + 0.15 * C["gi_bleed"] + 0.4 * abd_surg * (u() < 0.3) + N(0.6))
    lip = np.clip(lip, 3, 15000)

    # ---------------- 3. outcome ----------------
    eta = (OUTCOME_INTERCEPT + 0.30 * (age - 65) / 10.0 + 0.45 * S
           + 0.7 * arrest + 0.6 * malig + 0.35 * cirrh + 0.5 * neuro_bleed + 0.3 * C["neuro"]
           - 1.0 * C["card_surg"] - 1.3 * dka - 0.7 * tox - 0.2 * C["trauma"]
           + 0.55 * np.log(lac / 1.5)
           + 0.40 * np.log(bili / 0.8)
           + 0.35 * np.log(bun / 20.0)
           + 0.10 * np.log(creat)
           + 0.70 * np.log(inr / 1.1)
           - 0.30 * (alb - 3.0)
           - 0.25 * np.log(plt / 150.0)
           + 0.30 * np.maximum(np.log(wbc / 11.0), 0) + 0.6 * (wbc < 3.0)
           - 0.035 * (hco3 - 22)
           + 0.15 * (kmax - 4.5)
           + 0.02 * (ag - 14)
           + 0.12 * np.log(ast / 40.0)
           + 0.15 * np.log(ldh / 250.0)
           - 0.02 * (hct - 30)
           - 0.06 * (ca - 8.3)
           - 0.025 * (na - 138) + 0.08 * np.maximum(na - 145, 0)
           + 0.15 * np.log(glu / 140.0)
           + rng.normal(0, 0.6, n))                                # goals of care, unmeasured
    outcome = (rng.random(n) < expit(eta)).astype(int)

    # ---------------- 4. test-ordering model (separate stream) ----------------
    U = ro.random((n, 14))
    sick = S
    no_labs = U[:, 0] < np.where(sick < 0, 0.012, 0.004)   # labs drawn just before ICU arrival only
    together = U[:, 1] < 0.975                              # CBC + chemistry in same draw
    cbc = ~no_labs & (together | (U[:, 2] < 0.6))
    chem = ~no_labs & (together | (U[:, 3] < 0.6))
    plt_drop = U[:, 4] < 0.004                              # clumped / rejected sample

    p_ca = expit(2.3 + 0.35 * sick + 1.2 * C["card_surg"] + 1.0 * C["pancreatitis"]
                 + 0.6 * C["liver"] + 0.5 * esrd + 0.4 * C["trauma"])
    ca_m = chem & (U[:, 5] < p_ca)

    p_inr = expit(0.7 + 0.45 * sick + 3.0 * C["card_surg"] + 3.0 * C["liver"] + 2.2 * C["gi_bleed"]
                  + 1.5 * C["trauma"] + 1.0 * C["gen_surg"] + 0.6 * C["sepsis"] + 0.4 * neuro_bleed
                  - 1.0 * C["metab_tox"] + 1.8 * anticoag + 1.0 * cirrh - 0.2 * C["resp"])
    inr_m = ~no_labs & (U[:, 6] < p_inr)

    p_lac = expit(-0.6 + 0.75 * sick + 2.0 * C["sepsis"] + 2.0 * C["card_surg"] + 2.5 * arrest
                  + 1.0 * cardshock + 1.0 * C["trauma"] + 0.6 * C["resp"] + 0.5 * C["liver"]
                  + 0.4 * dka + 0.5 * C["gen_surg"] - 0.8 * C["neuro"] - 0.3 * C["gi_bleed"]
                  + 0.8 * (sep_any - C["sepsis"]))
    lac_m = ~no_labs & (U[:, 7] < p_lac)

    p_lft = expit(-0.6 + 0.55 * sick + 1.0 * C["sepsis"] + 4.0 * C["liver"] + 1.0 * C["gi_bleed"]
                  + 3.0 * C["pancreatitis"] - 0.9 * C["card_surg"] - 0.7 * C["neuro"]
                  + 0.3 * tox + 1.2 * cirrh + 0.4 * malig + 0.3 * abd_surg)
    lft_m = ~no_labs & (U[:, 8] < p_lft)
    bili_m = lft_m & (U[:, 9] >= 0.03)
    alt_m = lft_m & (U[:, 10] >= 0.01)

    p_alb = np.where(lft_m, expit(0.9 + 0.3 * sick + 0.8 * cirrh + 0.5 * C["liver"]),
                     expit(-2.6 + 0.3 * sick + 1.0 * esrd))
    alb_m = ~no_labs & (U[:, 11] < p_alb)

    p_ldh = expit(-2.1 + 0.4 * sick + 1.6 * hemonc + 0.7 * malig + 0.8 * C["liver"]
                  + 0.5 * sep_any + 0.8 * C["pancreatitis"] + 0.6 * (plt < 80)
                  + 1.5 * apap - 0.8 * C["card_surg"] - 0.5 * C["neuro"])
    p_ldh = np.where(lft_m, p_ldh, p_ldh * 0.3)
    ldh_m = ~no_labs & (U[:, 12] < p_ldh)

    p_lip = expit(-1.9 + 0.25 * sick + 5.0 * C["pancreatitis"] + 1.0 * C["liver"] + 1.0 * dka
                  + 1.2 * tox + 0.7 * C["gi_bleed"] + 0.5 * C["gen_surg"] + 0.4 * C["sepsis"]
                  - 2.0 * C["card_surg"] - 1.3 * C["neuro"] - 0.4 * C["resp"])
    p_lip = np.where(lft_m, np.minimum(p_lip * 1.3, 0.99), p_lip * 0.6)
    lip_m = ~no_labs & (U[:, 13] < p_lip)

    labs = [
        ("wbc_max", wbc, cbc, 1),
        ("hematocrit_min", hct, cbc, 1),
        ("platelets_min", plt, cbc & ~plt_drop, 0),
        ("bun_max", bun, chem, 0),
        ("creatinine_max", creat, chem, 1),
        ("glucose_max", glu, chem, 0),
        ("calcium_min", ca, ca_m, 1),
        ("sodium_min", na, chem, 0),
        ("potassium_max", kmax, chem, 1),
        ("bicarbonate_min", hco3, chem, 0),
        ("aniongap_max", ag, chem, 0),
        ("lactate_max", lac, lac_m, 1),
        ("ast_max", ast, lft_m, 0),
        ("alt_max", alt, alt_m, 0),
        ("bilirubin_max", bili, bili_m, 1),
        ("albumin_min", alb, alb_m, 1),
        ("ldh_max", ldh, ldh_m, 0),
        ("inr_max", inr, inr_m, 1),
        ("lipase_max", lip, lip_m, 0),
    ]
    return age.astype(int), male, labs, outcome


def fmt(v, nd):
    if nd == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{nd}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "sint.csv"
    age, male, labs, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for _, vals, meas, nd in labs:
                row.append(fmt(vals[i], nd) if meas[i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
