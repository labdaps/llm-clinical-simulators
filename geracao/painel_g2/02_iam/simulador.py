"""Knowledge-only simulator: ICU patients with acute myocardial infarction
who are still in the ICU 30 h after admission. Labs summarise the first 24 h.

Usage: python simulador.py N output.csv

Structure (generative / causal):
  1. Clinical presentation subtype -> age, sex, comorbid state.
  2. Latent physiology: severity, infarct size, hypoperfusion, congestion,
     liver injury, acute kidney injury, inflammation, bleeding/haemodilution.
  3. True lab values conditional on latents (log-normal / bounded).
  4. In-hospital death from latents + true labs (logistic; intercept
     calibrated to a chosen target rate).
  5. Test-ordering model (separate RNG stream): panels drawn together,
     suspicion-driven tests depend on perceived illness.

Only numpy and the standard library. Fixed seeds -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED_PATIENT = 20261016
SEED_ORDERING = 777001
TARGET_MORTALITY = 0.10  # in-hospital death among AMI ICU pts alive and in ICU at 30 h

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

# Presentation subtypes within ICU AMI admissions surviving to 30 h
SUBTYPES = ["uncomplicated", "heart_failure", "post_cabg",
            "cardiogenic_shock", "post_arrest", "arrhythmia"]
SUB_P = np.array([0.40, 0.20, 0.14, 0.10, 0.07, 0.09])
#                          unc    hf    cabg  shock arrest arrh
SUB_AGE_SHIFT = np.array([0.0,  5.0, -3.0,  2.0, -3.0,  2.0])
SUB_SEV_MU = np.array([-0.8,  0.3, -0.3,  1.5,  1.3,  0.0])
SUB_INFARCT_MU = np.array([0.0,  0.5,  0.0,  1.2,  0.8,  0.2])
SUB_HYPOPERF = np.array([0.0,  0.2,  0.3,  1.3,  1.2,  0.2])
SUB_CONGEST = np.array([0.1,  1.1,  0.3,  0.9,  0.4,  0.3])
SUB_LOGIT = np.array([0.0,  0.7, -0.9,  1.4,  1.8,  0.2])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(x))


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)

    # ---------- 1. subtype, demographics, comorbidities ----------
    sub = rng.choice(len(SUBTYPES), size=n, p=SUB_P)
    is_ = {name: (sub == i) for i, name in enumerate(SUBTYPES)}
    cabg = is_["post_cabg"].astype(float)
    shock = is_["cardiogenic_shock"].astype(float)
    arrest = is_["post_arrest"].astype(float)
    hf = is_["heart_failure"].astype(float)

    male = (rng.random(n) < np.where(cabg > 0, 0.72, 0.62)).astype(int)
    age = rng.normal(66.0, 12.5, n) + 5.5 * (1 - male) + SUB_AGE_SHIFT[sub]
    age = np.clip(np.round(age), 18, 99)
    a10 = (age - 65.0) / 10.0

    diabetes = rng.random(n) < sigmoid(-0.75 + 0.05 * a10 + 0.3 * cabg + 0.3 * hf)
    ckd = rng.random(n) < sigmoid(-1.7 + 0.45 * a10 + 0.5 * diabetes + 0.4 * hf)
    liver_dz = rng.random(n) < 0.03
    anticoag = rng.random(n) < sigmoid(-2.8 + 0.4 * a10)  # chronic warfarin
    frail = rng.normal(0, 1, n) + 0.35 * a10 + 0.4 * ckd

    # ---------- 2. latent physiology ----------
    sev = rng.normal(SUB_SEV_MU[sub], 0.8) + 0.15 * a10 + 0.2 * frail
    infarct = rng.normal(SUB_INFARCT_MU[sub], 0.9)
    hypoperf = softplus(2.0 * (SUB_HYPOPERF[sub] + 0.45 * sev
                               + 0.2 * infarct + rng.normal(0, 0.45, n) - 0.6)) / 2.0
    congest = np.clip(SUB_CONGEST[sub] + 0.25 * sev + 0.2 * infarct
                      + rng.normal(0, 0.45, n), -1.0, None)
    liver_inj = hypoperf * 1.0 + 0.3 * np.clip(congest, 0, None) \
        + rng.normal(0, 0.45, n) + 1.2 * liver_dz
    aki = softplus(1.6 * (0.9 * hypoperf + 0.35 * congest + 0.2 * sev
                          + 0.3 * ckd + rng.normal(0, 0.55, n) - 1.0)) / 1.6
    inflam = 0.35 * infarct + 0.4 * hypoperf + 0.6 * arrest + 0.5 * cabg \
        + rng.normal(0, 0.5, n)
    bleed = softplus(rng.normal(-1.5, 1.0, n) + 0.3 * anticoag + 0.4 * sev)

    # ---------- 3. laboratory values (true, as if measured) ----------
    # Renal
    cr_base = np.where(male == 1, 0.95, 0.75) * np.exp(0.06 * a10
                                                       + rng.normal(0, 0.12, n))
    cr_base *= np.where(ckd, np.exp(rng.normal(0.65, 0.4, n)), 1.0)
    creat = np.clip(cr_base * (1.0 + 0.55 * aki), 0.3, 15.0)
    bun_ratio = np.exp(np.log(16.0) + 0.04 * a10 + 0.12 * congest
                       + 0.25 * bleed + rng.normal(0, 0.22, n))
    bun = np.clip(creat * bun_ratio * np.where(ckd, 1.1, 1.0), 3, 220)

    # Glucose (stress hyperglycaemia, diabetes)
    lg = np.where(diabetes, rng.normal(np.log(215), 0.33, n),
                  rng.normal(np.log(142), 0.20, n))
    lg += 0.09 * sev + 0.12 * hypoperf + 0.1 * cabg + 0.12 * arrest
    glucose = np.clip(np.exp(lg), 45, 1500)

    # Blood count
    wbc = np.clip(np.exp(np.log(10.0) + 0.28 * inflam + 0.08 * sev
                         + rng.normal(0, 0.25, n)), 1.0, 80.0)
    hct = (np.where(male == 1, 40.5, 36.5) - 0.9 * a10 - 4.0 * ckd
           - 1.3 * frail - 2.8 * bleed - 10.0 * cabg - 1.2 * hypoperf
           + rng.normal(0, 3.3, n))
    hct = np.clip(hct, 14.0, 60.0)
    plt = np.exp(np.log(225) + rng.normal(0, 0.28, n) - 0.40 * cabg
                 - 0.14 * hypoperf - 0.5 * liver_dz - 0.04 * a10
                 + 0.04 * inflam)
    plt = np.clip(plt, 5, 900)

    # Albumin (chronic + acute), calcium, sodium, potassium
    albumin = (3.75 - 0.10 * a10 - 0.17 * frail - 0.12 * sev
               - 0.15 * np.clip(congest, 0, None) - 0.55 * cabg
               - 0.6 * liver_dz - 0.12 * hypoperf + rng.normal(0, 0.32, n))
    albumin = np.clip(albumin, 1.2, 5.3)
    calcium = (9.0 + 0.7 * (albumin - 3.75) - 0.25 * hypoperf - 0.25 * ckd
               - 0.2 * cabg + rng.normal(0, 0.33, n))
    calcium = np.clip(calcium, 5.0, 12.5)
    sodium = (138.5 - 1.7 * np.clip(congest, 0, None) - 0.4 * sev
              - 0.016 * (glucose - 120) + rng.normal(0, 2.8, n))
    sodium = np.clip(np.round(sodium), 112, 158)
    potassium = (4.25 + 0.12 * np.log(creat / 0.9) * 2.0 + 0.18 * hypoperf
                 + 0.15 * ckd + 0.1 * cabg + rng.normal(0, 0.38, n))
    potassium = np.clip(potassium, 2.6, 8.5)

    # Perfusion: lactate, bicarbonate, anion gap
    lactate = np.clip(np.exp(np.log(1.5) + 0.62 * hypoperf + 0.35 * arrest
                             + 0.1 * cabg + rng.normal(0, 0.32, n)), 0.3, 25.0)
    bicarb = (24.5 - 1.05 * (lactate - 1.5) - 0.9 * np.log(creat / 0.9) * 2.0
              - 0.5 * cabg + 0.6 * (hf * (1 - hypoperf / 3).clip(0, 1))
              + rng.normal(0, 2.0, n))
    bicarb = np.clip(np.round(bicarb), 5, 42)
    aniongap = (12.5 + 0.85 * (lactate - 1.5) + 0.035 * (bun - 18)
                - 2.0 * (3.75 - albumin) * 0.5 + rng.normal(0, 1.8, n))
    aniongap = np.clip(np.round(aniongap), 3, 45)

    # Enzymes / liver / coagulation
    alt = np.clip(np.exp(np.log(27) + 0.85 * liver_inj + 0.12 * infarct
                         + rng.normal(0, 0.42, n)), 4, 12000)
    ast = np.clip(np.exp(np.log(34) + 0.80 * liver_inj + 0.55 * infarct
                         + 0.35 * cabg + 0.3 * arrest
                         + rng.normal(0, 0.40, n)), 5, 20000)
    ldh = np.clip(np.exp(np.log(245) + 0.30 * infarct + 0.38 * liver_inj
                         + 0.25 * cabg + 0.08 * bleed
                         + rng.normal(0, 0.25, n)), 80, 15000)
    bili = np.clip(np.exp(np.log(0.65) + 0.25 * np.clip(congest, 0, None)
                          + 0.22 * liver_inj + 0.8 * liver_dz + 0.15 * cabg
                          + rng.normal(0, 0.38, n)), 0.1, 40)
    inr = (1.08 + anticoag * np.exp(rng.normal(np.log(1.2), 0.45, n))
           + 0.5 * liver_dz + 0.12 * np.clip(liver_inj, 0, None)
           + 0.08 * hypoperf + 0.22 * cabg)
    inr = np.clip(inr * np.exp(rng.normal(0, 0.07, n)), 0.8, 15.0)
    lipase = np.clip(np.exp(np.log(30) + 0.32 * hypoperf
                            + 0.30 * np.log(creat / 0.9) + 0.1 * a10
                            + rng.normal(0, 0.55, n)), 3, 6000)

    # ---------- 4. outcome ----------
    lp = (0.42 * a10 + SUB_LOGIT[sub] + 0.35 * sev + 0.25 * hypoperf
          + 0.20 * infarct + 0.2 * frail
          + 0.45 * np.log(creat / 1.0) + 0.25 * np.log(bun / 20.0)
          + 0.35 * np.log(lactate / 1.5) - 0.04 * (bicarb - 24)
          + 0.15 * np.log(wbc / 10.0) + 0.15 * np.log(glucose / 140.0)
          - 0.03 * (hct - 35) - 0.35 * (albumin - 3.5)
          + 0.3 * np.log(bili / 0.7) + 0.4 * np.log(inr / 1.1)
          - 0.15 * np.log(plt / 220.0) - 0.03 * (sodium - 138)
          + 0.2 * (potassium - 4.3) + 0.12 * np.log(ast / 40.0)
          + 0.1 * liver_dz)
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(lp + mid).mean() > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sigmoid(lp + 0.5 * (lo + hi))
    outcome = (rng.random(n) < p_death).astype(int)

    labs = {
        "wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt,
        "bun_max": bun, "creatinine_max": creat, "glucose_max": glucose,
        "calcium_min": calcium, "sodium_min": sodium,
        "potassium_max": potassium, "bicarbonate_min": bicarb,
        "aniongap_max": aniongap, "lactate_max": lactate, "ast_max": ast,
        "alt_max": alt, "bilirubin_max": bili, "albumin_min": albumin,
        "ldh_max": ldh, "inr_max": inr, "lipase_max": lipase,
    }

    # ---------- 5. test-ordering model (separate stream) ----------
    ro = np.random.default_rng(SEED_ORDERING)
    # clinician-perceived illness: driven by latent state, not by unseen labs
    susp = (0.55 * sev + 0.6 * hypoperf + 0.8 * shock + 0.9 * arrest
            + 0.3 * hf + ro.normal(0, 0.5, n))
    u = lambda: ro.random(n)

    measured = {}
    # Basic metabolic panel: drawn together (anion gap is calculated from it)
    bmp = u() < 0.988
    for c in ["bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"]:
        measured[c] = bmp.copy()
    measured["glucose_max"] = bmp & (u() < 0.995)  # rarely dropped
    # Calcium: often an add-on to the chemistry, more routine in sicker/surgical
    measured["calcium_min"] = bmp & (u() < sigmoid(1.4 + 0.5 * susp + 2.0 * cabg))
    # Complete blood count: drawn together
    cbc = u() < 0.985
    measured["wbc_max"] = cbc.copy()
    measured["hematocrit_min"] = cbc.copy()
    measured["platelets_min"] = cbc & (u() < 0.99)
    # Coagulation: routine around heparin / cath lab / surgery
    measured["inr_max"] = u() < sigmoid(1.2 + 0.5 * susp + 2.0 * cabg
                                         + 2.0 * anticoag + 0.8 * liver_dz)
    # Lactate: on suspicion of hypoperfusion; routine with ABGs after surgery
    measured["lactate_max"] = u() < sigmoid(-1.1 + 1.1 * susp + 2.5 * cabg
                                             + 1.5 * arrest)
    # Hepatic panel (AST, ALT, bilirubin) drawn together, on suspicion
    lft = u() < sigmoid(-0.5 + 0.85 * susp + 1.5 * liver_dz + 0.3 * cabg)
    ast_alone = (~lft) & (u() < 0.06)  # AST sometimes with cardiac enzymes
    measured["ast_max"] = lft | ast_alone
    measured["alt_max"] = lft.copy()
    measured["bilirubin_max"] = lft & (u() < 0.97)
    # Albumin: mostly with the hepatic panel
    measured["albumin_min"] = np.where(lft, u() < 0.75,
                                       u() < sigmoid(-2.3 + 0.3 * susp + 1.0 * cabg))
    # LDH: occasional, with LFTs or on haemolysis/shock suspicion
    measured["ldh_max"] = u() < sigmoid(-2.2 + 0.6 * susp + 1.3 * lft
                                         + 0.4 * cabg)
    # Lipase: abdominal suspicion, ordered alongside LFTs in sick patients
    measured["lipase_max"] = u() < sigmoid(-3.0 + 0.55 * susp + 1.4 * lft)

    return age, male, labs, measured, outcome


FMT = {
    "wbc_max": "{:.1f}", "hematocrit_min": "{:.1f}", "platelets_min": "{:.0f}",
    "bun_max": "{:.0f}", "creatinine_max": "{:.1f}", "glucose_max": "{:.0f}",
    "calcium_min": "{:.1f}", "sodium_min": "{:.0f}", "potassium_max": "{:.1f}",
    "bicarbonate_min": "{:.0f}", "aniongap_max": "{:.0f}",
    "lactate_max": "{:.1f}", "ast_max": "{:.0f}", "alt_max": "{:.0f}",
    "bilirubin_max": "{:.1f}", "albumin_min": "{:.1f}", "ldh_max": "{:.0f}",
    "inr_max": "{:.1f}", "lipase_max": "{:.0f}",
}


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N output.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, measured, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLUMNS[2:-1]:
                row.append(FMT[c].format(labs[c][i]) if measured[c][i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
