"""Knowledge-only simulator: adult ICU patients with principal diagnosis of GI hemorrhage,
still in the ICU at 30 h. One row per patient. Labs = worst value in the first 24 h.

Usage: python simulador.py N saida.csv

Structure
  1. Latent state: bleed source (variceal / non-variceal upper / lower / malignant-other),
     cirrhosis and its severity, alcohol-related liver injury, CKD, diabetes, malignancy,
     anticoagulation, bleed severity (hemorrhagic shock), infection/sepsis, AKI, ischemic
     hepatitis, pancreatitis, hemolysis/tissue injury. Then a selection step mimicking the
     inclusion rule (early ICU discharge of mild cases, early death of the sickest).
  2. Labs conditional on the latents (log-normal / bounded), with shared physiology.
  3. Outcome (in-hospital death) = Bernoulli(logistic(latents + labs)).
  4. Ordering model on a separate random stream: panels (CBC, BMP, CMP/hepatic, coag)
     go missing together, suspicion tests (lactate, LDH, lipase, albumin, LFT) depend on
     latent state and on how sick the patient looks.
Only Python stdlib + numpy. Fixed seeds: deterministic.
"""
import sys
import csv
import numpy as np

SEED_STATE = 20261016
SEED_ORDER = 7741

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
           "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
           "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sigma, n):
    return median * np.exp(sigma * rng.standard_normal(n))


# --------------------------------------------------------------------------------------
# 1. Latent state
# --------------------------------------------------------------------------------------
def sample_latents(rng, n):
    L = {}
    # bleed source: 0 variceal UGIB, 1 non-variceal UGIB (PUD, esophagitis, M-W, Dieulafoy),
    # 2 lower GI (diverticular, angiodysplasia, ischemic colitis, post-polypectomy),
    # 3 malignant / other / unspecified
    src = rng.choice(4, size=n, p=[0.20, 0.42, 0.27, 0.11])
    L["src"] = src
    age_mu = np.array([56.0, 66.0, 74.0, 68.0])[src]
    age_sd = np.array([11.0, 16.0, 13.0, 13.0])[src]
    age = np.clip(age_mu + age_sd * rng.standard_normal(n), 18, 91)
    L["age"] = age
    p_male = np.array([0.70, 0.62, 0.52, 0.58])[src]
    L["male"] = (rng.random(n) < p_male).astype(int)

    # cirrhosis: by definition in variceal; portal-hypertensive gastropathy / PUD in cirrhotics
    p_cirr = np.array([0.97, 0.13, 0.06, 0.10])[src]
    cirr = rng.random(n) < p_cirr
    L["cirr"] = cirr
    # liver dysfunction severity (latent MELD-like, standard normal among cirrhotics)
    L["liv"] = np.where(cirr, rng.standard_normal(n) + 0.3 * (src == 0), 0.0)
    alc = cirr & (rng.random(n) < np.where(L["male"] == 1, 0.55, 0.40))
    L["alc"] = alc
    # superimposed alcoholic hepatitis in a minority of alcohol-related cirrhotics
    L["ah"] = alc & (rng.random(n) < 0.15)

    # chronic comorbidities
    a = (age - 65) / 10
    L["ckd"] = rng.random(n) < expit(-1.7 + 0.35 * a + 0.5 * (src == 2))
    L["esrd"] = L["ckd"] & (rng.random(n) < 0.18)
    L["dm"] = rng.random(n) < expit(-0.9 + 0.15 * a + 0.2 * cirr)
    L["malig"] = (src == 3) & (rng.random(n) < 0.55) | (rng.random(n) < 0.06)
    L["hcc"] = cirr & (rng.random(n) < 0.08)
    L["malig"] = L["malig"] | L["hcc"]
    # anticoagulation: warfarin (raises INR) vs DOAC/antiplatelet (does not)
    p_ac = expit(-2.2 + 0.45 * a + 0.4 * (src == 2) - 1.5 * cirr)
    ac = rng.random(n) < p_ac
    L["warf"] = ac & (rng.random(n) < 0.40)
    L["cardio"] = rng.random(n) < expit(-1.4 + 0.5 * a + 0.8 * ac)  # CAD/HF burden

    # bleed severity (z): variceal and UGIB tend to be brisker; anticoagulation worsens
    sev = (rng.standard_normal(n) + np.array([0.45, 0.15, -0.15, 0.0])[src]
           + 0.25 * ac + 0.2 * L["liv"] * cirr)
    L["sev"] = sev
    L["shock"] = sev > 1.0  # hemorrhagic shock requiring vasopressors / massive transfusion

    # infection / sepsis (SBP, aspiration pneumonia, bacteremia), more in cirrhosis
    L["sep"] = rng.random(n) < expit(-2.6 + 0.9 * cirr + 0.35 * L["liv"] + 0.4 * L["shock"]
                                     + 0.15 * a + 0.4 * L["malig"])
    # acute kidney injury (prerenal / ATN / HRS)
    L["aki"] = rng.random(n) < expit(-2.0 + 0.8 * sev + 0.7 * cirr + 0.5 * L["liv"]
                                     + 0.6 * L["ckd"] + 0.8 * L["sep"] + 0.1 * a)
    # ischemic hepatitis after profound shock (worse with cardiac disease)
    L["isch"] = rng.random(n) < expit(-5.6 + 1.6 * sev + 0.8 * L["cardio"])
    L["panc"] = rng.random(n) < (0.015 + 0.04 * alc)
    L["hemol"] = rng.random(n) < 0.02  # hemolysis / massive tissue injury
    # overall acuity proxy for the ordering model (how sick the patient looks)
    L["acuity"] = (0.9 * sev + 0.8 * L["sep"] + 0.6 * L["aki"] + 0.5 * cirr
                   + 0.4 * L["liv"] * cirr + 0.3 * L["malig"])
    return L


def apply_selection(rng, L):
    """Inclusion: still in ICU at 30 h. Mild bleeds are often stepped down within 24-30 h;
    exsanguinating bleeds may die before 30 h. Returns boolean mask of retained patients."""
    sev, liv, cirr = L["sev"], L["liv"], L["cirr"]
    p_early_out = expit(0.2 - 1.0 * sev - 0.5 * L["sep"] - 0.5 * L["aki"] - 0.6 * cirr
                        - 0.3 * L["malig"] + 0.2 * (L["src"] == 2))
    p_early_death = expit(-6.5 + 1.5 * sev + 0.6 * liv * cirr + 0.5 * L["sep"])
    u = rng.random(sev.shape[0])
    return u > (p_early_out + p_early_death)


# --------------------------------------------------------------------------------------
# 2. Laboratory values
# --------------------------------------------------------------------------------------
def sample_labs(rng, L):
    n = L["age"].shape[0]
    src, sev, cirr, liv = L["src"], L["sev"], L["cirr"], L["liv"]
    male = L["male"]
    ckd, esrd, aki, sep = L["ckd"], L["esrd"], L["aki"], L["sep"]
    isch, malig, warf = L["isch"], L["malig"], L["warf"]
    lv = liv * cirr
    sevp = np.maximum(sev, -1.5)
    ugi = (src <= 1)
    z = lambda: rng.standard_normal(n)
    X = {}

    # shared latent physiology fields (induce correlation between labs)
    hemo = z()        # dilution / hemoconcentration axis
    infl = z()        # inflammatory axis
    hep = z()         # hepatocellular axis

    # hematocrit: baseline by sex / chronic disease, drop by bleed severity, dilution
    base_hct = 40.5 + 3.0 * male - 3.0 * cirr - 4.0 * ckd - 3.0 * malig
    hct = base_hct - 12.0 - 4.0 * sevp - 1.0 * hemo + 2.8 * z()
    X["hematocrit_min"] = np.clip(hct, 9.0, 52.0)

    # WBC: stress leukocytosis with bleed severity, sepsis; hypersplenism lowers
    wbc = lognorm(rng, 9.5, 0.38, n) * np.exp(0.12 * sevp + 0.45 * sep + 0.10 * infl
                                                - 0.30 * cirr + 0.25 * L["ah"])
    X["wbc_max"] = np.clip(wbc, 0.3, 80.0)

    # platelets: hypersplenism in cirrhosis, dilution/consumption, sepsis, malignancy
    plt_med = np.where(cirr, 85.0 * np.exp(-0.25 * lv), 205.0)
    plt = lognorm(rng, 1.0, 0.42, n) * plt_med * np.exp(-0.12 * sevp - 0.30 * sep
                                                         - 0.05 * hemo)
    X["platelets_min"] = np.clip(plt, 5.0, 900.0)

    # kidney: creatinine from CKD/ESRD/AKI; BUN from kidney + upper GI blood digestion
    cr = lognorm(rng, 0.85 + 0.15 * male, 0.20, n)
    cr = cr * np.where(ckd, lognorm(rng, 1.9, 0.30, n), 1.0)
    cr = np.where(esrd, lognorm(rng, 6.0, 0.30, n), cr)
    cr = cr * np.where(aki & ~esrd, lognorm(rng, 1.9, 0.35, n), 1.0)
    cr = cr * np.where(cirr, 0.85, 1.0)  # low muscle mass
    X["creatinine_max"] = np.clip(cr, 0.2, 15.0)
    bun = (11.0 * X["creatinine_max"] ** 0.75) * np.exp(
        0.55 * ugi + 0.18 * np.maximum(sev, 0) * ugi + 0.08 * (L["age"] - 65) / 10 + 0.25 * z())
    X["bun_max"] = np.clip(bun, 3.0, 220.0)

    # glucose: diabetes, stress hyperglycemia; cirrhosis variable
    glu = lognorm(rng, 135.0, 0.22, n) * np.exp(0.45 * L["dm"] + 0.08 * sevp + 0.15 * sep)
    X["glucose_max"] = np.clip(glu, 45.0, 900.0)

    # albumin: cirrhosis, malignancy, sepsis, dilution with resuscitation
    alb = (3.4 - 0.55 * cirr - 0.20 * lv - 0.30 * malig - 0.30 * sep - 0.12 * sevp
           - 0.15 * hemo - 0.15 * ckd + 0.38 * z())
    X["albumin_min"] = np.clip(alb, 1.0, 5.0)

    # sodium: hyponatremia of cirrhosis (dilutional), worse with severity
    na = 138.0 - 3.5 * cirr - 1.5 * lv - 0.8 * sep + 3.3 * z()
    X["sodium_min"] = np.clip(np.round(na), 112, 158)

    # lactate: hypoperfusion, sepsis, impaired hepatic clearance
    lac = lognorm(rng, 1.5, 0.38, n) * np.exp(0.35 * sevp + 0.35 * sep + 0.25 * cirr
                                               + 0.12 * lv + 0.8 * isch)
    X["lactate_max"] = np.clip(lac, 0.3, 25.0)

    # anion gap: lactate, uremia, plus noise; bicarbonate falls with gap and with
    # hyperchloremic resuscitation and renal failure
    ag = (11.5 + 1.1 * (X["lactate_max"] - 1.5) + 1.2 * np.log(X["creatinine_max"] / 0.9)
          + 0.6 * (X["albumin_min"] - 3.0) + 2.2 * z())
    X["aniongap_max"] = np.clip(np.round(ag), 3, 40)
    hco3 = (24.5 - 0.75 * (X["aniongap_max"] - 12) - 0.8 * np.log(X["creatinine_max"] / 0.9)
            - 0.6 * np.maximum(sev, 0) - 0.7 * cirr + 2.3 * z())
    X["bicarbonate_min"] = np.clip(np.round(hco3), 5, 40)

    # potassium: renal failure, acidosis, transfusion of stored RBCs
    k = (4.1 + 0.35 * np.log(X["creatinine_max"] / 0.9) + 0.04 * (24 - X["bicarbonate_min"])
         + 0.10 * np.maximum(sev, 0) + 0.45 * z())
    X["potassium_max"] = np.clip(k, 2.4, 8.0)

    # calcium: hypoalbuminemia, citrate from transfusion, renal failure
    ca = (8.5 + 0.75 * (X["albumin_min"] - 3.4) - 0.20 * np.maximum(sev, 0)
          - 0.15 * aki + 0.40 * z())
    X["calcium_min"] = np.clip(ca, 5.0, 12.5)

    # liver enzymes: cirrhosis (AST>ALT), alcoholic hepatitis, ischemic hepatitis, sepsis
    ast = lognorm(rng, 26.0, 0.45, n) * np.exp(0.15 * hep + 0.75 * cirr + 0.15 * lv
                                                + 0.25 * L["alc"] + 0.9 * L["ah"]
                                                + 0.15 * np.maximum(sev, 0) + 0.2 * sep)
    ast = ast * np.where(isch, lognorm(rng, 25.0, 0.7, n), 1.0)
    ast = ast * np.where(L["hemol"], 2.0, 1.0)
    X["ast_max"] = np.clip(ast, 6.0, 15000.0)
    ratio = np.where(cirr, np.where(L["alc"], 0.40, 0.65), 0.85)
    alt = X["ast_max"] * ratio * np.exp(0.30 * z())
    alt = np.where(isch, alt * 0.9, alt)
    X["alt_max"] = np.clip(alt, 4.0, 12000.0)

    bili = lognorm(rng, 0.65, 0.45, n) * np.exp(1.05 * cirr + 0.65 * lv + 1.0 * L["ah"]
                                                 + 0.30 * sep + 0.35 * isch
                                                 + 0.8 * L["hemol"])
    X["bilirubin_max"] = np.clip(bili, 0.1, 45.0)

    ldh = lognorm(rng, 210.0, 0.30, n) * np.exp(0.15 * cirr + 0.25 * malig + 0.10 * sevp
                                                 + 0.15 * sep + 1.2 * isch + 1.0 * L["hemol"]
                                                 + 0.1 * hep)
    X["ldh_max"] = np.clip(ldh, 80.0, 20000.0)

    # INR: synthetic failure, warfarin, consumption/dilution, sepsis
    inr = (1.10 * np.exp(0.07 * z()) * np.exp(0.30 * cirr + 0.18 * lv + 0.05 * np.maximum(sev, 0)
                                               + 0.10 * sep + 0.25 * isch))
    inr = np.where(warf, inr * lognorm(rng, 2.3, 0.35, n), inr)
    X["inr_max"] = np.clip(inr, 0.8, 12.0)

    # lipase: pancreatitis, renal clearance, mild rise with gut hypoperfusion
    lip = lognorm(rng, 30.0, 0.55, n) * np.exp(0.35 * np.log(X["creatinine_max"] / 0.9)
                                                + 0.10 * np.maximum(sev, 0))
    lip = np.where(L["panc"], lip * lognorm(rng, 12.0, 0.8, n), lip)
    X["lipase_max"] = np.clip(lip, 3.0, 12000.0)
    return X


# --------------------------------------------------------------------------------------
# 3. Outcome: in-hospital death
# --------------------------------------------------------------------------------------
def sample_outcome(rng, L, X):
    a = (L["age"] - 65) / 10
    cirr, lv = L["cirr"], L["liv"] * L["cirr"]
    # MELD-like component from labs (true lab values, measured or not)
    meld = (3.78 * np.log(np.clip(X["bilirubin_max"], 1, None))
            + 11.2 * np.log(np.clip(X["inr_max"], 1, None))
            + 9.57 * np.log(np.clip(np.minimum(X["creatinine_max"], 4.0), 1, None)))
    logit = (-4.30
             + 0.38 * a
             + 0.55 * L["sev"]
             + 0.75 * L["sep"]
             + 0.45 * L["aki"]
             + 0.90 * L["malig"]
             + 0.35 * L["cardio"]
             + 0.20 * cirr + 0.25 * lv
             + 0.075 * meld
             + 0.30 * np.log(X["lactate_max"] / 1.5)
             - 0.35 * (X["albumin_min"] - 3.0)
             + 0.20 * L["isch"]
             - 0.020 * (X["sodium_min"] - 137)
             + 0.10 * np.log(X["wbc_max"] / 9.5)
             - 0.15 * np.log(X["platelets_min"] / 180.0))
    return (rng.random(logit.shape[0]) < expit(logit)).astype(int)


# --------------------------------------------------------------------------------------
# 4. Test-ordering model (separate random stream)
# --------------------------------------------------------------------------------------
def sample_ordering(rng, L):
    n = L["age"].shape[0]
    u = lambda: rng.random(n)
    cirr, acu, sep, sev = L["cirr"], L["acuity"], L["sep"], L["sev"]
    M = {}
    # whole first-day bloodwork drawn before ICU admission (ED / floor) and not repeated
    no_draw = u() < 0.012 * np.exp(-0.6 * np.maximum(acu, 0))

    # CBC: serial hematocrits in every GI bleeder
    cbc = (~no_draw) & (u() < 0.995)
    for c in ["wbc_max", "hematocrit_min", "platelets_min"]:
        M[c] = cbc
    M["hematocrit_min"] = M["hematocrit_min"] | ((~no_draw) & (u() < 0.6))  # stand-alone H/H
    M["wbc_max"] = M["wbc_max"] & (u() > 0.003)

    # BMP (Na, K, Cl, HCO3, BUN, Cr, glucose); anion gap computed from the same draw
    bmp = (~no_draw) & (u() < 0.985)
    for c in ["sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max",
              "bun_max", "creatinine_max", "glucose_max"]:
        M[c] = bmp
    M["glucose_max"] = M["glucose_max"] | ((~no_draw) & (u() < 0.3))  # POC glucose in lab feed
    M["aniongap_max"] = M["aniongap_max"] & (u() > 0.01)  # chloride missing / not reported
    M["potassium_max"] = M["potassium_max"] | ((~no_draw) & (u() < 0.3))  # blood-gas K

    # CMP vs BMP: CMP adds AST, ALT, bilirubin, albumin, calcium
    p_cmp = expit(-0.4 + 2.5 * cirr + 0.45 * acu + 0.6 * L["malig"] + 0.5 * L["alc"]
                  + 0.3 * (L["src"] == 1))
    cmp_ = bmp & (u() < p_cmp)
    # separate hepatic panel on suspicion when no CMP
    p_hep = expit(-1.8 + 0.6 * acu + 1.5 * cirr)
    hep = (~no_draw) & (cmp_ | (u() < p_hep))
    for c in ["ast_max", "alt_max", "bilirubin_max"]:
        M[c] = hep & (u() > 0.015)
    M["albumin_min"] = (~no_draw) & ((cmp_ & (u() > 0.03))
                                     | ((hep & ~cmp_) & (u() < 0.75))
                                     | (u() < 0.08))
    # calcium: in CMP; otherwise ordered with BMP ("BMP + Ca/Mg/Phos") most of the time
    M["calcium_min"] = (cmp_ & (u() > 0.01)) | (bmp & ~cmp_ & (u() < 0.82))

    # coagulation: INR is part of the GI-bleed admission order set
    p_inr = expit(2.0 + 1.5 * cirr + 1.2 * L["warf"] + 0.5 * acu)
    M["inr_max"] = (~no_draw) & (u() < p_inr)

    # lactate: ordered on suspicion of hypoperfusion / sepsis; with ABG in sicker patients
    p_lac = expit(-0.6 + 0.9 * sev + 1.0 * sep + 0.6 * cirr + 0.2 * L["aki"])
    M["lactate_max"] = (~no_draw) & (u() < p_lac)

    # LDH: hemolysis workup, malignancy, shock liver; occasionally with "anemia panel"
    p_ldh = expit(-2.0 + 0.4 * acu + 0.7 * L["malig"] + 1.5 * L["isch"] + 1.5 * L["hemol"]
                  + 0.3 * cirr)
    M["ldh_max"] = (~no_draw) & (u() < p_ldh)

    # lipase: abdominal pain / alcohol / epigastric presentations; often added with LFTs
    p_lip = expit(-1.6 + 0.7 * L["alc"] + 0.4 * (L["src"] == 1) + 1.5 * L["panc"]
                  + 0.25 * acu + 0.5 * hep)
    M["lipase_max"] = (~no_draw) & (u() < p_lip)
    return M


# --------------------------------------------------------------------------------------
def simulate(n):
    rng = np.random.default_rng(SEED_STATE)
    rng_ord = np.random.default_rng(SEED_ORDER)
    kept = []
    total = 0
    while total < n:
        m = max(4 * (n - total), 1000)
        L = sample_latents(rng, m)
        keep = apply_selection(rng, L)
        L = {k: v[keep] for k, v in L.items()}
        X = sample_labs(rng, L)
        y = sample_outcome(rng, L, X)
        kept.append((L, X, y))
        total += int(keep.sum())
    L = {k: np.concatenate([b[0][k] for b in kept])[:n] for k in kept[0][0]}
    X = {k: np.concatenate([b[1][k] for b in kept])[:n] for k in kept[0][1]}
    y = np.concatenate([b[2] for b in kept])[:n]
    M = sample_ordering(rng_ord, L)
    return L, X, y, M


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    L, X, y, M = simulate(n)
    cols = {"age": L["age"], "male": L["male"], "outcome": y}
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for c in COLUMNS:
                if c in cols:
                    row.append(fmt(cols[c][i], DECIMALS[c]))
                elif M[c][i]:
                    row.append(fmt(X[c][i], DECIMALS[c]))
                else:
                    row.append("")
            w.writerow(row)


if __name__ == "__main__":
    main()
