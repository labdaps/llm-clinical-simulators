"""Knowledge-only simulator: adult ICU patients with ischemic stroke.

Usage: python simulador.py N saida.csv

Structure (all parameters come from clinical knowledge, no patient data used):
  1. latents  -> case-mix class, neurological severity, systemic severity,
                 comorbid state, organ dysfunctions
  2. labs     -> conditional on latents (log-normal / bounded normal, correlated)
  3. outcome  -> in-hospital death, logistic in latents + labs
  4. ordering -> which labs were measured (separate random stream)
"""
import csv
import sys

import numpy as np

SEED = 80808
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
INTERCEPT = -2.90  # calibrated once so that in-hospital mortality is ~17-18%


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # physiology + outcome
    rng_ord = np.random.default_rng(seed + 1)  # test-ordering model
    N = lambda m=0.0, s=1.0: rng.normal(m, s, n)
    B = lambda p: (rng.random(n) < p).astype(float)

    # ------------------------------------------------------------ 1. latents
    # case mix: 0 = post-thrombolysis / thrombectomy monitoring (mild-moderate)
    #           1 = large hemispheric or basilar infarct (edema, intubated)
    #           2 = stroke in a systemically ill patient (sepsis, endocarditis,
    #               cancer, peri-operative / in-hospital stroke)
    #           3 = cardiogenic: AF / heart failure / recent MI, cardioembolic
    cls = rng.choice(4, size=n, p=[0.42, 0.26, 0.17, 0.15])
    c0, c1, c2, c3 = [(cls == k).astype(float) for k in range(4)]

    age = N(69.0, 15.0) + 2.0 * c3 - 3.0 * c2 + 1.0 * c1
    age = np.clip(np.round(age), 18, 95)
    a = (age - 70.0) / 15.0
    male = B(sig(0.10 - 0.25 * a))

    z_n = N() + (-0.45 * c0 + 1.25 * c1 + 0.25 * c2 + 0.05 * c3) + 0.10 * a
    z_s = N() + (-0.55 * c0 + 0.00 * c1 + 1.25 * c2 + 0.55 * c3) + 0.10 * a

    diabetes = B(sig(-0.75 + 0.10 * a))
    ckd = B(sig(-1.75 + 0.55 * a + 0.45 * diabetes + 0.4 * c3))
    esrd = ckd * B(0.13)
    afib = B(sig(-1.3 + 0.75 * a + 1.3 * c3))
    anticoag = afib * B(0.33) + (1 - afib) * B(0.03)   # warfarin on board
    liver = B(0.03 + 0.07 * c2)
    malig = B(0.07 + 0.15 * c2)
    infection = B(sig(-2.3 + 0.75 * z_s + 0.45 * z_n + 0.8 * c2))
    frailty = N() + 0.45 * a + 0.6 * malig + 0.35 * c2 + 0.3 * ckd
    hypoperf = np.maximum(0.0, z_s - 0.9 + N(0, 0.6))          # shock burden
    aki = B(sig(-2.4 + 0.85 * z_s + 0.7 * ckd + 0.5 * hypoperf)) * (1 - esrd)

    # --------------------------------------------------------------- 2. labs
    L = {}
    L["wbc_max"] = np.exp(np.log(9.6) + 0.11 * z_n + 0.28 * infection
                          + 0.09 * z_s + 0.10 * malig * N() + N(0, 0.32))
    L["hematocrit_min"] = (36.5 + 1.8 * male - 2.6 * ckd - 1.1 * frailty
                           - 1.5 * np.maximum(z_s, 0) - 2.0 * malig
                           - 0.8 * a + N(0, 4.3))
    L["platelets_min"] = np.exp(np.log(208) - 0.10 * z_s - 0.40 * liver
                                - 0.12 * hypoperf + 0.08 * infection
                                - 0.05 * a + N(0, 0.36))
    ln_cr = (np.log(0.80 + 0.17 * male) + 0.05 * a
             + ckd * np.abs(N(0.55, 0.35)) + aki * np.abs(N(0.55, 0.35))
             + esrd * N(1.0, 0.35) + N(0, 0.20))
    L["creatinine_max"] = np.exp(ln_cr)
    cr_dev = ln_cr - np.log(0.9)
    L["bun_max"] = np.exp(np.log(17.5) + 0.72 * cr_dev + 0.12 * a
                          + 0.13 * z_s + 0.06 * frailty + N(0, 0.30))
    L["glucose_max"] = np.exp(np.log(128) + diabetes * np.abs(N(0.38, 0.30))
                              + 0.07 * z_n + 0.07 * z_s + N(0, 0.22))
    alb = (3.65 - 0.22 * frailty - 0.22 * z_s - 0.45 * liver
           - 0.20 * infection - 0.08 * a + N(0, 0.38))
    L["albumin_min"] = alb
    L["calcium_min"] = (8.75 + 0.55 * (alb - 3.6) - 0.10 * z_s
                        - 0.25 * ckd - 0.15 * hypoperf + N(0, 0.45))
    L["sodium_min"] = (138.6 - 0.5 * frailty - 0.4 * z_s + 0.4 * z_n
                       - 1.2 * liver + N(0, 3.4))
    ln_lac = (np.log(1.45) + 0.42 * hypoperf + 0.12 * z_s + 0.08 * z_n
              + 0.25 * liver + N(0, 0.38))
    L["lactate_max"] = np.exp(ln_lac)
    L["potassium_max"] = (4.25 + 0.30 * cr_dev + 0.12 * hypoperf
                          + np.exp(N(-2.0, 0.8)) + N(0, 0.42))
    L["bicarbonate_min"] = (24.0 - 1.4 * cr_dev - 1.1 * (L["lactate_max"] - 1.5)
                            .clip(-1, 8) - 0.4 * z_s + N(0, 2.8))
    L["aniongap_max"] = (13.5 + 0.85 * (L["lactate_max"] - 1.5) + 1.6 * cr_dev
                         + 0.3 * z_s + N(0, 2.3))
    # hepatocellular injury: chronic liver disease, shock liver (heavy tail),
    # and muscle injury in patients found down (AST more than ALT)
    shock_liver = B(sig(-4.2 + 1.3 * hypoperf)) * np.abs(N(1.6, 0.9))
    found_down = B(sig(-2.6 + 0.6 * z_n)) * np.abs(N(0.6, 0.4))
    hep = 0.45 * liver + 0.18 * hypoperf + shock_liver + N(0, 0.40)
    L["ast_max"] = np.exp(np.log(27) + hep + found_down + N(0, 0.25))
    L["alt_max"] = np.exp(np.log(22) + 0.85 * hep + 0.25 * found_down
                          - 0.10 * a + N(0, 0.35))
    L["bilirubin_max"] = np.exp(np.log(0.55) + 0.75 * liver + 0.15 * hypoperf
                                + 0.12 * z_s + 0.25 * shock_liver + N(0, 0.45))
    L["ldh_max"] = np.exp(np.log(235) + 0.12 * z_n + 0.14 * hypoperf
                          + 0.40 * malig * np.abs(N()) + 0.30 * shock_liver
                          + 0.35 * found_down + 0.08 * z_s + N(0, 0.27))
    L["inr_max"] = np.exp(np.log(1.10) + anticoag * np.abs(N(0.65, 0.35))
                          + 0.22 * liver + 0.04 * z_s + 0.07 * hypoperf
                          + 0.20 * shock_liver - 0.10 * (alb - 3.6)
                          + N(0, 0.07))
    pancr = B(0.012 + 0.02 * (hypoperf > 1)) * np.abs(N(2.0, 0.8))
    L["lipase_max"] = np.exp(np.log(30) + 0.30 * cr_dev + 0.08 * z_s + pancr
                             + N(0, 0.55))

    bounds = {"wbc_max": (0.3, 80), "hematocrit_min": (12, 58),
              "platelets_min": (5, 900), "bun_max": (2, 220),
              "creatinine_max": (0.2, 18), "glucose_max": (45, 1100),
              "calcium_min": (4.5, 12.5), "sodium_min": (108, 168),
              "potassium_max": (2.4, 8.5), "bicarbonate_min": (4, 45),
              "aniongap_max": (4, 45), "lactate_max": (0.3, 25),
              "ast_max": (6, 15000), "alt_max": (4, 10000),
              "bilirubin_max": (0.1, 45), "albumin_min": (1.0, 5.3),
              "ldh_max": (80, 12000), "inr_max": (0.8, 14),
              "lipase_max": (3, 5000)}
    for k, (lo, hi) in bounds.items():
        L[k] = np.round(np.clip(L[k], lo, hi), DECIMALS[k])

    # ------------------------------------------------------------ 3. outcome
    na = L["sodium_min"]
    lp = (INTERCEPT
          + 0.55 * a + 0.10 * np.maximum(a, 0) ** 2
          + 0.95 * z_n + 0.50 * z_s + 0.30 * hypoperf
          + 0.50 * malig + 0.30 * infection + 0.25 * liver + 0.12 * frailty
          + 0.10 * afib - 0.25 * c0
          + 0.30 * np.log(L["lactate_max"] / 1.5)
          + 0.25 * np.log(L["glucose_max"] / 130)
          + 0.20 * np.log(L["bun_max"] / 18)
          + 0.20 * np.log(L["wbc_max"] / 10)
          + 0.25 * np.log(L["inr_max"] / 1.1)
          - 0.25 * (L["albumin_min"] - 3.5)
          - 0.03 * (L["bicarbonate_min"] - 24)
          + 0.04 * np.maximum(133 - na, 0) + 0.05 * np.maximum(na - 145, 0)
          - 0.15 * np.log(L["platelets_min"] / 200))
    outcome = (rng.random(n) < sig(lp)).astype(int)

    # ----------------------------------------------------------- 4. ordering
    U = lambda: rng_ord.random(n)
    # what the team perceives (noisy view of true state) drives suspicion
    seen_s = z_s + rng_ord.normal(0, 0.6, n)
    seen_n = z_n + rng_ord.normal(0, 0.6, n)
    M = {}
    cbc = U() < 0.992                       # routine, drawn together
    for k in ("wbc_max", "hematocrit_min", "platelets_min"):
        M[k] = cbc & (U() < 0.998)
    chem = U() < 0.990                      # basic metabolic panel
    for k in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        M[k] = chem & (U() < 0.998)
    M["glucose_max"] = chem & (U() < 0.995)
    M["aniongap_max"] = (M["sodium_min"] & M["bicarbonate_min"]
                         & (U() < 0.997))    # computed from the panel
    # Ca/Mg/Phos: ICU "extended electrolytes", near-routine, more if sicker
    M["calcium_min"] = chem & (U() < sig(2.2 + 0.45 * seen_s + 0.2 * seen_n
                                         + 0.4 * ckd))
    # coagulation: lytic / thrombectomy candidates, anticoagulated, sick
    M["inr_max"] = U() < sig(1.75 + 0.6 * c0 + 0.3 * c1 + 0.9 * anticoag
                             + 0.35 * seen_s + 0.5 * liver)
    # hepatic panel: on suspicion (shock, sepsis, liver disease, statin
    # baseline, altered patient of unclear cause) - goes missing as a block
    lft = U() < sig(-0.75 + 0.60 * seen_s + 0.20 * seen_n + 0.9 * liver
                    + 0.35 * infection + 0.3 * malig + 0.25 * c2)
    for k in ("ast_max", "alt_max", "bilirubin_max"):
        M[k] = lft & (U() < 0.985)
    M["albumin_min"] = np.where(lft, U() < 0.72,
                                U() < sig(-2.6 + 0.4 * frailty + 0.4 * seen_s))
    # lactate: blood gas in intubated / hypotensive / septic patients
    M["lactate_max"] = U() < sig(-1.05 + 0.95 * seen_s + 0.45 * seen_n
                                 + 0.5 * infection + 0.6 * hypoperf)
    # LDH: haemolysis / malignancy / tissue-injury work-up, rarely routine
    M["ldh_max"] = U() < sig(-2.9 + 0.45 * seen_s + 0.9 * malig + 0.9 * lft
                             + 0.4 * c2)
    # lipase: abdominal complaint or unexplained shock, usually with LFTs
    M["lipase_max"] = U() < sig(-3.5 + 0.40 * seen_s + 1.3 * lft + 0.3 * c2)

    return age.astype(int), male.astype(int), L, M, outcome


def write_csv(n, path):
    age, male, L, M, outcome = simulate(n)
    labs = COLS[2:-1]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [int(age[i]), int(male[i])]
            for k in labs:
                if M[k][i]:
                    d = DECIMALS[k]
                    row.append(f"{L[k][i]:.{d}f}")
                else:
                    row.append("")
            row.append(int(outcome[i]))
            w.writerow(row)


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_rows, out)
