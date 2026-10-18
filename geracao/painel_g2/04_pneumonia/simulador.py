"""Knowledge-only simulator: adult ICU patients with principal diagnosis pneumonia,
still in the ICU at 30 h. Labs = most abnormal value in first 24 h of ICU stay.
Outcome = in-hospital death.

Structure (generative / causal):
  1. Latents: age, sex, pneumonia subtype (CAP bacterial / viral / hospital-acquired /
     immunocompromised host), comorbidities, frailty, acute severity, organ dysfunctions
     (septic shock, severe respiratory failure, AKI, hepatic injury, DIC, pancreatitis).
  2. Labs conditional on the latents (log-normal / skewed, shared factors -> correlations,
     clipped to physiological bounds).
  3. Outcome = Bernoulli(logistic(latent state + labs)).
  4. Test-ordering model on a separate random stream: routine panels (CBC, BMP) drawn
     together; suspicion-driven tests (lactate, LFTs, albumin, INR, LDH, lipase) depend on
     the latent state and a per-patient ordering-intensity factor.

Usage: python simulador.py N output.csv
Only stdlib + numpy. Fixed seed -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED = 20261016

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# decimals used when writing each lab
DECIMALS = {
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
    "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(float)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    ss_main, ss_order = ss.spawn(2)
    rng = np.random.default_rng(ss_main)       # latents, labs, outcome
    rng_o = np.random.default_rng(ss_order)    # test-ordering model only

    # ------------------------------------------------------------------ 1. latents
    # Subtype: 0 CAP bacterial, 1 viral (influenza/COVID/RSV), 2 hospital-acquired /
    # healthcare-associated, 3 immunocompromised host (cancer, transplant, HIV).
    subtype = rng.choice(4, size=n, p=[0.42, 0.20, 0.23, 0.15])
    cap = (subtype == 0).astype(float)
    viral = (subtype == 1).astype(float)
    hap = (subtype == 2).astype(float)
    immuno = (subtype == 3).astype(float)

    # Age: older-skewed mixture; immunocompromised a bit younger.
    old = rng.random(n) < 0.82
    age = np.where(old, rng.normal(71, 12, n), rng.normal(48, 14, n))
    age = age - 5 * immuno
    age = np.clip(np.round(age), 18, 95)
    male = (rng.random(n) < 0.55).astype(float)
    a = (age - 65) / 10.0  # age in decades centred at 65

    # Comorbidities
    copd = bern(rng, sigmoid(-1.0 + 0.25 * a + 0.3 * cap - 0.4 * immuno))
    chf = bern(rng, sigmoid(-1.7 + 0.45 * a + 0.2 * hap))
    ckd = bern(rng, sigmoid(-1.9 + 0.40 * a + 0.3 * immuno))
    diabetes = bern(rng, sigmoid(-0.9 + 0.10 * a))
    alcohol = bern(rng, sigmoid(-2.6 - 0.3 * a + 0.7 * male + 0.3 * cap))
    cirrhosis = bern(rng, sigmoid(-3.3 + 1.6 * alcohol + 0.3 * male))
    anticoag = bern(rng, sigmoid(-2.6 + 0.45 * a + 0.8 * chf))   # warfarin-type
    neutropenia = immuno * bern(rng, np.full(n, 0.28))

    # Frailty / chronic reserve
    frail = (0.30 * a + 0.35 * chf + 0.30 * ckd + 0.25 * copd + 0.5 * cirrhosis
             + 0.2 * diabetes + rng.normal(0, 0.8, n))

    # Acute severity of illness (continuous latent)
    sev = (rng.normal(0, 1, n) + 0.30 * hap + 0.40 * immuno + 0.10 * viral
           + 0.15 * frail + 0.35 * neutropenia)

    # Organ dysfunctions
    shock = bern(rng, sigmoid(-0.85 + 1.30 * sev - 0.3 * viral))
    resp = bern(rng, sigmoid(0.30 + 1.00 * sev + 0.4 * viral))          # IMV / ARDS
    aki_sev = np.maximum(0, rng.normal(-0.5 + 0.55 * sev + 0.7 * shock + 0.4 * ckd
                                       + 0.25 * chf + 0.1 * a, 0.7, n))  # 0 = no AKI
    liver_inj = bern(rng, sigmoid(-3.0 + 0.7 * sev + 1.4 * shock + 0.7 * chf
                                  + 0.4 * viral))                         # ischemic / congestive
    dic = bern(rng, sigmoid(-3.0 + 0.9 * sev + 0.9 * shock + 0.6 * immuno))
    pancreatitis = bern(rng, sigmoid(-4.5 + 1.2 * alcohol + 0.5 * shock))

    # shared physiological factors (correlations between labs)
    infl = 0.6 * sev + rng.normal(0, 0.8, n)          # inflammatory response
    hepat = rng.normal(0, 0.45, n)                     # hepatocellular noise shared AST/ALT
    fluid = rng.normal(0, 1, n) + 0.4 * shock          # hemodilution from resuscitation

    # ------------------------------------------------------------------ 2. labs
    # WBC (10^3/uL)
    wbc_med = np.select([cap > 0, viral > 0, hap > 0], [15.0, 9.0, 14.0], 10.5)
    log_wbc = np.log(wbc_med) + 0.18 * infl + rng.normal(0, 0.38, n)
    leukopenic_sepsis = bern(rng, sigmoid(-4.0 + 0.9 * sev + 0.5 * alcohol))
    log_wbc = np.where(leukopenic_sepsis > 0, np.log(2.6) + rng.normal(0, 0.45, n), log_wbc)
    log_wbc = np.where(neutropenia > 0, np.log(1.2) + rng.normal(0, 0.8, n), log_wbc)
    wbc = np.clip(np.exp(log_wbc), 0.1, 150)

    # Hematocrit min (%)
    hct = (34.5 - 3.0 * (1 - male) - 2.5 * ckd - 3.5 * immuno - 1.8 * fluid
           - 2.0 * cirrhosis + 1.5 * copd - 1.0 * dic - 0.4 * a + rng.normal(0, 4.5, n))
    hct = np.clip(hct, 12, 60)

    # Platelets min (10^3/uL)
    log_plt = (np.log(230) - 0.12 * sev - 1.05 * dic - 0.65 * cirrhosis - 0.35 * alcohol
               - 0.55 * immuno - 0.9 * neutropenia - 0.15 * viral - 0.08 * fluid
               + rng.normal(0, 0.42, n))
    plt = np.clip(np.exp(log_plt), 3, 1200)

    # Creatinine max (mg/dL): baseline x AKI multiplier
    base_cr = np.where(male > 0, 0.95, 0.75) * np.exp(0.04 * a + rng.normal(0, 0.18, n))
    base_cr = base_cr * np.where(ckd > 0, np.exp(rng.normal(0.85, 0.4, n)), 1.0)
    cr = base_cr * np.exp(0.65 * aki_sev + rng.normal(0, 0.10, n))
    cr = np.clip(cr, 0.2, 20)

    # BUN max (mg/dL): tracks creatinine, plus catabolism, HF, age, steroids
    log_bun = (np.log(17) + 0.80 * np.log(cr / 0.9) + 0.12 * sev + 0.20 * chf
               + 0.06 * a + 0.10 * copd + rng.normal(0, 0.28, n))
    bun = np.clip(np.exp(log_bun), 2, 250)

    # Glucose max (mg/dL): stress hyperglycaemia, diabetes, steroids (COPD/viral)
    log_glu = (np.log(140) + 0.45 * diabetes + 0.08 * infl + 0.10 * shock
               + 0.10 * (copd + viral > 0) + rng.normal(0, 0.24, n))
    glu = np.clip(np.exp(log_glu), 45, 1500)

    # Lactate max (mmol/L)
    log_lac = (np.log(1.5) + 0.25 * sev + 0.60 * shock + 0.35 * liver_inj + 0.30 * cirrhosis
               + 0.15 * alcohol + rng.normal(0, 0.38, n))
    lac = np.clip(np.exp(log_lac), 0.3, 25)

    # Albumin min (g/dL)
    alb = (3.15 - 0.20 * infl - 0.45 * cirrhosis - 0.20 * immuno - 0.15 * hap
           - 0.15 * fluid - 0.05 * a + rng.normal(0, 0.38, n))
    alb = np.clip(alb, 1.0, 5.2)

    # Calcium min (mg/dL): total Ca follows albumin; lower with AKI/shock
    ca = (8.35 + 0.70 * (alb - 3.15) - 0.15 * aki_sev - 0.15 * shock
          + rng.normal(0, 0.40, n))
    ca = np.clip(ca, 4.5, 14)

    # Sodium min (mEq/L): SIADH in pneumonia, HF, cirrhosis; some hypernatremia (dehydration)
    na = (137.5 - 1.8 * chf - 3.0 * cirrhosis - 1.0 * cap - 0.3 * sev
          + rng.normal(0, 3.8, n))
    hyper = bern(rng, sigmoid(-3.3 + 0.5 * a + 0.5 * aki_sev))
    na = np.where(hyper > 0, na + np.abs(rng.normal(8, 4, n)), na)
    na = np.clip(np.round(na), 105, 175)

    # Bicarbonate min (mEq/L): lactic/renal acidosis lower it, COPD retention raises it
    hco3 = (24.5 - 1.1 * (lac - 1.5) - 2.2 * np.log(cr / 0.9).clip(0) + 3.5 * copd
            - 0.8 * resp + rng.normal(0, 3.0, n))
    hco3 = np.clip(hco3, 4, 50)

    # Anion gap max (mEq/L): lactate, uremia; lowered by hypoalbuminaemia
    ag = (13.0 + 1.0 * (lac - 1.5) + 2.2 * np.log(cr / 0.9).clip(0) + 2.0 * (alb - 3.15)
          + 0.6 * diabetes + rng.normal(0, 2.3, n))
    ag = np.clip(ag, 3, 45)

    # Potassium max (mEq/L)
    k = (4.35 + 0.40 * np.log(cr / 0.9).clip(0) + 0.06 * (24 - hco3).clip(0)
         + 0.15 * shock + 0.10 * diabetes + rng.normal(0, 0.45, n))
    k = k + np.abs(rng.normal(0, 0.25, n))  # right skew (hemolysed / peak sampling)
    k = np.clip(k, 2.2, 9.5)

    # AST / ALT max (IU/L)
    hep_shift = liver_inj * np.exp(rng.normal(np.log(2.0), 0.35, n))   # log multiplier
    log_ast = (np.log(32) + 0.15 * sev + 0.30 * viral + 0.55 * cirrhosis + 0.45 * alcohol
               + 1.0 * hep_shift + hepat + rng.normal(0, 0.30, n))
    log_alt = (np.log(25) + 0.08 * sev + 0.30 * viral + 0.05 * cirrhosis + 0.10 * alcohol
               + 0.85 * hep_shift + 0.9 * hepat + rng.normal(0, 0.35, n))
    ast = np.clip(np.exp(log_ast), 5, 15000)
    alt = np.clip(np.exp(log_alt), 3, 10000)

    # Bilirubin max (mg/dL)
    log_bili = (np.log(0.65) + 0.15 * sev + 0.25 * shock + 1.10 * cirrhosis + 0.40 * liver_inj
                + 0.25 * dic + 0.20 * alcohol + rng.normal(0, 0.45, n))
    bili = np.clip(np.exp(log_bili), 0.1, 40)

    # LDH max (IU/L)
    log_ldh = (np.log(270) + 0.15 * infl + 0.30 * viral + 0.35 * immuno + 0.70 * liver_inj
               + 0.40 * dic + 0.10 * shock + rng.normal(0, 0.35, n))
    ldh = np.clip(np.exp(log_ldh), 80, 15000)

    # INR max
    log_inr = (np.log(1.15) + 0.05 * sev + 0.10 * shock + 0.30 * cirrhosis + 0.30 * liver_inj
               + 0.30 * dic + rng.normal(0, 0.09, n))
    log_inr = np.where(anticoag > 0, np.log(2.2) + rng.normal(0, 0.35, n), log_inr)
    inr = np.clip(np.exp(log_inr), 0.8, 15)

    # Lipase max (IU/L): renal clearance, shock-gut hypoperfusion, true pancreatitis
    log_lip = (np.log(28) + 0.35 * np.log(cr / 0.9).clip(0) + 0.30 * shock + 0.15 * alcohol
               + rng.normal(0, 0.75, n))
    log_lip = np.where(pancreatitis > 0, log_lip + rng.normal(2.5, 0.8, n), log_lip)
    lip = np.clip(np.exp(log_lip), 3, 10000)

    # ------------------------------------------------------------------ 3. outcome
    pos = lambda x: np.maximum(x, 0.0)
    logit = (
        -3.20
        + 0.30 * a                                  # age per decade
        + 0.25 * frail
        + 0.30 * sev                                # unmeasured severity residual
        + 0.40 * shock + 0.55 * resp
        + 0.70 * immuno + 0.30 * hap - 0.15 * viral
        + 0.45 * cirrhosis
        # labs
        + 0.14 * pos(lac - 2.0)
        + 0.55 * np.log(bun / 20.0)
        + 0.10 * np.log(cr / 1.0)
        + 0.30 * pos(np.log(bili / 1.0))
        - 0.45 * (alb - 3.0)
        + 0.35 * pos(np.log(inr / 1.2))
        + 0.30 * pos(np.log(150.0 / plt))
        + 0.06 * pos(22.0 - hco3)
        + 0.30 * pos(k - 5.0)
        + 0.05 * pos(133.0 - na) + 0.07 * pos(na - 145.0)
        + 0.60 * (wbc < 4.0) + 0.20 * pos(np.log(wbc / 12.0))
        + 0.12 * np.log(glu / 140.0)
        + 0.35 * np.log(ldh / 300.0)
        + 0.10 * pos(np.log(ast / 40.0))
        - 0.02 * (hct - 32.0)
        - 0.08 * (ca - 8.4)
        + 0.03 * pos(ag - 14.0)
    )
    outcome = bern(rng, sigmoid(logit))

    # ------------------------------------------------------------------ 4. test ordering
    ro = rng_o
    intensity = ro.normal(0, 0.5, n)  # per-patient ordering intensity (attending / unit)

    # Routine panels: CBC and BMP drawn together almost always in first ICU day.
    no_labs = ro.random(n) < 0.006                         # labs not drawn in window at all
    cbc = (ro.random(n) < 0.985) & ~no_labs
    bmp = (ro.random(n) < 0.988) & ~no_labs
    plt_m = cbc & (ro.random(n) < 0.995)                   # clumped / cancelled sample
    ca_m = bmp & (ro.random(n) < sigmoid(2.0 + 0.4 * sev + 0.5 * aki_sev + intensity))
    k_m = bmp & (ro.random(n) < 0.997)                     # hemolysed potassium rejected
    glu_m = bmp & (ro.random(n) < 0.998)

    # Lactate: sepsis bundle / shock suspicion
    lac_m = (ro.random(n) < sigmoid(0.05 + 1.6 * shock + 0.45 * sev + 0.3 * hap
                                       + 0.3 * resp + intensity)) & ~no_labs

    # Hepatic panel (AST, ALT, bilirubin together)
    lft_p = sigmoid(-0.15 + 0.45 * sev + 0.5 * shock + 1.2 * cirrhosis + 0.6 * alcohol
                    + 0.35 * viral + 0.45 * immuno + 0.3 * age.__lt__(50) + intensity)
    lft = (ro.random(n) < lft_p) & ~no_labs
    ast_m = lft
    alt_m = lft & (ro.random(n) < 0.99)
    bili_m = lft & (ro.random(n) < 0.97)
    # Albumin: mostly with the hepatic panel, occasionally alone (nutrition / Ca correction)
    alb_m = np.where(lft, ro.random(n) < 0.80, ro.random(n) < 0.12) & ~no_labs

    # INR: anticoagulation, liver disease, shock/DIC, procedures (lines), with LFTs
    inr_m = (ro.random(n) < sigmoid(-0.3 + 2.0 * anticoag + 1.3 * cirrhosis + 0.6 * shock
                                       + 0.35 * sev + 0.5 * dic + 0.6 * lft + intensity)) & ~no_labs

    # LDH: viral / PCP / hemolysis or DIC workup; often bundled with LFT add-ons
    ldh_m = (ro.random(n) < sigmoid(-2.0 + 1.0 * viral + 1.1 * immuno + 0.25 * sev
                                       + 0.6 * dic + 0.5 * lft + intensity)) & ~no_labs

    # Lipase: only on abdominal suspicion; more with alcohol, abnormal LFTs, true pancreatitis
    lip_m = (ro.random(n) < sigmoid(-2.7 + 0.6 * lft + 0.7 * alcohol + 2.5 * pancreatitis
                                       + 0.25 * sev + 0.4 * liver_inj + intensity)) & ~no_labs

    labs = {
        "wbc_max": (wbc, cbc), "hematocrit_min": (hct, cbc), "platelets_min": (plt, plt_m),
        "bun_max": (bun, bmp), "creatinine_max": (cr, bmp), "glucose_max": (glu, glu_m),
        "calcium_min": (ca, ca_m), "sodium_min": (na, bmp), "potassium_max": (k, k_m),
        "bicarbonate_min": (hco3, bmp), "aniongap_max": (ag, bmp & k_m),
        "lactate_max": (lac, lac_m), "ast_max": (ast, ast_m), "alt_max": (alt, alt_m),
        "bilirubin_max": (bili, bili_m), "albumin_min": (alb, alb_m), "ldh_max": (ldh, ldh_m),
        "inr_max": (inr, inr_m), "lipase_max": (lip, lip_m),
    }
    return age, male, labs, outcome


def fmt(x, d):
    if d == 0:
        return str(int(round(x)))
    return f"{x:.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N output.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLUMNS[2:-1]:
                v, m = labs[c]
                row.append(fmt(v[i], DECIMALS[c]) if m[i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
