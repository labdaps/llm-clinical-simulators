"""Knowledge-only simulator: adult ICU survivors (ICU stay >= 30 h), first-24 h labs,
outcome = 30-day readmission to the same hospital after hospital discharge.

Usage:  python simulador.py N saida.csv

Generative structure
  1. Latents: admission case-mix group -> age, sex, chronic comorbidities
     (CKD, heart failure, cirrhosis, active cancer, COPD, diabetes, chronic anticoagulation),
     acute severity, and acute organ-dysfunction states (shock, AKI, hepatocellular injury,
     hemorrhage, systemic inflammation, DKA, pancreatitis).
  2. Labs (most-abnormal value in first 24 h) conditional on the latents, log-normal
     where right-skewed, with shared latent drivers producing inter-lab correlation,
     clipped to physiological bounds.
  3. Outcome: Bernoulli(logistic(chronic burden + case mix + discharge-relevant labs)).
  4. Test ordering: panel-level and test-level probabilities driven by case mix and
     clinical suspicion, drawn from a SEPARATE random stream.

Only Python standard library + numpy. Fixed seed -> deterministic output.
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

# ---------------------------------------------------------------------------
# Case mix of adults still in a US academic ICU at 30 h who survive to discharge
# name: (prob, age_mean, age_sd, p_male, severity_mean)
# ---------------------------------------------------------------------------
GROUPS = [
    ("CSURG",   0.13, 66, 11, 0.70, -0.3),   # cardiac surgery (CABG / valve)
    ("SEPSIS",  0.17, 66, 15, 0.52,  0.6),   # sepsis / septic shock (any source)
    ("RESP",    0.12, 64, 15, 0.52,  0.3),   # pneumonia w/o shock, COPD/asthma, ARDS
    ("CARDMED", 0.10, 70, 13, 0.58,  0.1),   # heart failure, ACS, arrhythmia, arrest survivors
    ("NEURO",   0.12, 62, 17, 0.52, -0.2),   # stroke, ICH, SAH, seizures
    ("TRAUMA",  0.07, 50, 20, 0.70,  0.0),   # trauma
    ("GIBLEED", 0.06, 63, 15, 0.58,  0.0),   # upper / lower GI bleeding
    ("GSURG",   0.08, 63, 14, 0.52, -0.1),   # general / vascular / thoracic post-op
    ("METAB",   0.06, 45, 17, 0.50, -0.4),   # DKA, overdose/toxicology, electrolyte, withdrawal
    ("LIVER",   0.04, 56, 12, 0.62,  0.4),   # decompensated cirrhosis / acute liver failure
    ("PANC",    0.02, 52, 15, 0.58,  0.3),   # acute pancreatitis
    ("RENAL",   0.03, 64, 15, 0.55,  0.2),   # AKI, hyperkalemia, uremia
]
GNAMES = [g[0] for g in GROUPS]
GIDX = {n: i for i, n in enumerate(GNAMES)}


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_ord = ss.spawn(2)
    rng = np.random.default_rng(s_lat)     # latent state, labs, outcome
    rng_ord = np.random.default_rng(s_ord)  # test-ordering model (separate stream)

    probs = np.array([g[1] for g in GROUPS])
    probs = probs / probs.sum()
    grp = rng.choice(len(GROUPS), size=n, p=probs)

    def is_(*names):
        m = np.zeros(n, dtype=bool)
        for nm in names:
            m |= grp == GIDX[nm]
        return m

    gp = lambda k: np.array([g[k] for g in GROUPS])[grp]

    # ------------------------------------------------------------------ demographics
    age = rng.normal(gp(2), gp(3))
    age = np.clip(np.round(age), 18, 91)
    male = (rng.random(n) < gp(4)).astype(int)
    a10 = (age - 60.0) / 10.0

    # ------------------------------------------------------------------ chronic comorbidities
    def comorb(base, age_coef, extra):
        return rng.random(n) < logistic(base + age_coef * a10 + extra)

    ckd = comorb(-2.0, 0.35, 1.6 * is_("RENAL") + 0.5 * is_("CARDMED") + 0.3 * is_("SEPSIS"))
    hf = comorb(-2.2, 0.45, 2.0 * is_("CARDMED") + 0.6 * is_("CSURG") + 0.4 * is_("RESP")
                + 0.6 * ckd)
    cirrh = comorb(-4.0, -0.1, 5.5 * is_("LIVER") + 1.4 * is_("GIBLEED") + 0.6 * is_("SEPSIS")
                   + 0.8 * is_("PANC") + 0.5 * is_("METAB"))
    cancer = comorb(-2.4, 0.2, 0.7 * is_("SEPSIS") + 0.5 * is_("GSURG") + 0.4 * is_("RESP")
                    + 0.4 * is_("GIBLEED") - 0.8 * is_("TRAUMA") - 0.6 * is_("METAB"))
    copd = comorb(-2.4, 0.3, 1.5 * is_("RESP") + 0.3 * is_("CARDMED") + 0.3 * is_("CSURG"))
    dm = comorb(-1.3, 0.15, 0.4 * is_("CSURG") + 0.3 * is_("CARDMED") + 0.4 * ckd
                + 0.3 * is_("RENAL") - 0.4 * is_("TRAUMA"))
    dka = is_("METAB") & (rng.random(n) < 0.35)
    dm = dm | dka
    anticoag = comorb(-2.6, 0.4, 1.0 * is_("CARDMED") + 0.4 * hf + 0.3 * is_("NEURO")
                      + 0.5 * is_("GIBLEED"))  # warfarin / AF / mechanical valve
    alcohol = comorb(-2.6, -0.3, 1.8 * is_("LIVER") + 1.6 * is_("PANC") + 1.0 * is_("METAB")
                     + 0.8 * is_("TRAUMA") + 0.6 * is_("GIBLEED") + 0.8 * cirrh)

    burden = (ckd.astype(float) + hf + cirrh + cancer + copd + 0.5 * dm)

    # ------------------------------------------------------------------ acute severity & organ dysfunction
    sev = rng.normal(gp(5), 1.0) + 0.10 * burden + 0.05 * a10  # SOFA-like latent, ~N(0,1)

    shock = rng.random(n) < logistic(-1.6 + 1.1 * sev + 1.6 * is_("SEPSIS") + 0.8 * is_("CSURG")
                                     + 0.5 * is_("GIBLEED") + 0.3 * is_("CARDMED")
                                     - 1.0 * is_("NEURO") - 0.8 * is_("METAB"))
    aki_lat = (-1.3 + 0.8 * sev + 0.9 * ckd + 0.7 * shock + 1.8 * is_("RENAL")
               + 0.6 * is_("SEPSIS") + 0.5 * dka + 0.3 * hf + 0.3 * cirrh
               - 0.6 * is_("NEURO") - 0.5 * is_("TRAUMA") + rng.normal(0, 0.7, n))
    aki_stage = np.digitize(aki_lat, [0.0, 1.2, 2.2])  # 0 none, 1, 2, 3
    hep_inj = np.maximum(0.0, 0.9 * shock * (sev > 0.8) + 2.2 * is_("LIVER") * (rng.random(n) < 0.15)
                         + 0.4 * is_("SEPSIS") + rng.normal(-0.3, 0.45, n))  # hepatocellular injury
    bleed = (is_("GIBLEED") * rng.uniform(0.6, 1.6, n) + is_("TRAUMA") * rng.uniform(0.2, 1.3, n)
             + is_("CSURG") * rng.uniform(0.5, 1.1, n) + is_("GSURG") * rng.uniform(0.2, 0.9, n))
    infl = (0.7 * is_("SEPSIS") + 0.3 * is_("RESP") + 0.4 * is_("PANC") + 0.4 * is_("TRAUMA")
            + 0.35 * is_("CSURG") + 0.3 * is_("GSURG") + 0.25 * sev + rng.normal(0, 0.35, n))
    panc = is_("PANC") | (is_("METAB") & (rng.random(n) < 0.04)) | (alcohol & (rng.random(n) < 0.03))
    hemolysis = rng.random(n) < (0.02 + 0.06 * is_("CSURG") + 0.04 * cancer)
    neuro_osm = is_("NEURO") & (rng.random(n) < 0.25)  # hypertonic saline / mannitol
    siadh = is_("NEURO") & (rng.random(n) < 0.12)

    sex_cr = np.where(male == 1, 1.0, 0.78)

    # ------------------------------------------------------------------ labs
    # shared correlated noise (5 axes: renal, liver, marrow, metabolic, nutrition)
    C = np.array([
        [1.0, 0.2, -0.15, 0.3, -0.2],
        [0.2, 1.0, -0.2, 0.15, -0.25],
        [-0.15, -0.2, 1.0, -0.05, 0.25],
        [0.3, 0.15, -0.05, 1.0, -0.15],
        [-0.2, -0.25, 0.25, -0.15, 1.0],
    ])
    z = rng.multivariate_normal(np.zeros(5), C, size=n)
    zr, zl, zm, zme, zn = z.T

    # creatinine: chronic baseline x AKI multiplier
    base_cr = sex_cr * np.exp(rng.normal(np.log(0.9), 0.18, n) + 0.04 * a10)
    base_cr = np.where(ckd, base_cr * np.exp(rng.normal(np.log(2.0), 0.4, n)), base_cr)
    esrd = ckd & (rng.random(n) < 0.18)
    base_cr = np.where(esrd, np.exp(rng.normal(np.log(6.5), 0.35, n)), base_cr)
    aki_mult = np.array([1.0, 1.6, 2.3, 3.4])[aki_stage] * np.exp(0.12 * zr)
    creat = np.clip(base_cr * np.where(esrd, np.exp(0.1 * zr), aki_mult), 0.2, 20.0)

    # BUN: creatinine x BUN/Cr ratio (high in GI bleed, HF, elderly, catabolic)
    ratio = np.exp(rng.normal(np.log(15.0), 0.30, n) + 0.08 * a10 + 0.55 * is_("GIBLEED")
                   + 0.20 * hf + 0.15 * shock - 0.15 * cirrh + 0.12 * zr)
    ratio = np.where(esrd, ratio * 0.65, ratio)
    bun = np.clip(creat * ratio, 3, 250)

    # WBC
    wbc = np.exp(np.log(9.0) + 0.42 * infl + 0.18 * sev + 0.1 * dka + rng.normal(0, 0.33, n))
    neutropenic = cancer & (rng.random(n) < 0.06)
    wbc = np.where(neutropenic, np.exp(rng.normal(np.log(1.2), 0.7, n)), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    # Hematocrit (minimum): chronic anemia + bleeding + hemodilution
    hct = (34.0 + 2.5 * male - 3.0 * ckd - 3.5 * esrd - 3.5 * cancer - 3.0 * cirrh - 0.6 * a10
           - 6.0 * bleed - 1.8 * sev - 1.5 * is_("SEPSIS") + 2.0 * copd + 3.0 * dka
           + 2.5 * zm + rng.normal(0, 3.0, n))
    hct = np.clip(hct, 12, 60)

    # Platelets (minimum)
    plt_ = np.exp(np.log(215) - 0.75 * cirrh - 0.18 * sev - 0.25 * shock * is_("SEPSIS")
                  - 0.40 * is_("CSURG") - 0.25 * bleed * ~is_("CSURG") - 0.25 * cancer
                  + 0.15 * infl * ~shock + 0.25 * zm + rng.normal(0, 0.33, n))
    plt_ = np.clip(plt_, 2, 1000)

    # Glucose (maximum)
    glu = np.exp(np.log(135) + 0.32 * dm + 0.08 * sev + 0.08 * infl + 0.12 * is_("CSURG")
                 + 0.1 * zme + rng.normal(0, 0.24, n))
    glu = np.where(dka, np.exp(rng.normal(np.log(520), 0.35, n)), glu)
    hypo = is_("METAB") & ~dka & (rng.random(n) < 0.05)
    glu = np.where(hypo, rng.uniform(45, 110, n), glu)
    glu = np.clip(glu, 40, 1500)

    # Albumin (minimum): chronic illness, inflammation, liver, dilution
    alb = (3.4 - 0.35 * sev - 0.6 * cirrh - 0.35 * cancer - 0.25 * ckd - 0.2 * infl
           - 0.15 * bleed - 0.05 * a10 - 0.2 * is_("SEPSIS") + 0.25 * is_("METAB")
           + 0.2 * zn + rng.normal(0, 0.35, n))
    alb = np.clip(alb, 1.0, 5.2)

    # Calcium (minimum, total): tracks albumin; low in pancreatitis, AKI/CKD; post-CPB
    ca = (8.5 + 0.75 * (alb - 3.4) - 0.6 * panc - 0.18 * aki_stage - 0.25 * esrd
          - 0.15 * is_("CSURG") - 0.1 * bleed + rng.normal(0, 0.38, n))
    ca = np.clip(ca, 4.5, 13.5)

    # Sodium (minimum)
    na = (138.0 - 4.0 * cirrh - 2.0 * hf - 5.0 * siadh - 1.5 * is_("SEPSIS") - 3.0 * dka
          - 3.5 * is_("METAB") * (rng.random(n) < 0.15) + 4.0 * neuro_osm
          - 0.3 * a10 * (age > 60) + rng.normal(0, 3.0, n))
    na = np.clip(np.round(na), 105, 165)

    # Lactate (maximum)
    lac = np.exp(np.log(1.2) + 0.70 * shock + 0.22 * sev + 0.40 * is_("CSURG")
                 + 0.35 * cirrh + 0.35 * hep_inj + 0.2 * dka + 0.3 * is_("METAB") * (rng.random(n) < 0.2)
                 + 0.15 * zme + rng.normal(0, 0.35, n))
    lac = np.clip(lac, 0.3, 25)

    # Bicarbonate (minimum)
    keto = np.where(dka, rng.uniform(8, 18, n), 0.0)
    hco3 = (25.0 - 0.8 * (lac - 1.4) - 1.6 * aki_stage - 2.5 * esrd - keto + 3.5 * copd * is_("RESP")
            - 0.6 * sev - 1.0 * zme + rng.normal(0, 2.0, n))
    hco3 = np.clip(np.round(hco3), 4, 45)

    # Anion gap (maximum): unmeasured anions (lactate, ketones, uremic), minus albumin effect
    ag = (11.5 + 0.9 * (lac - 1.4) + 0.75 * keto + 1.1 * aki_stage + 3.0 * esrd
          + 1.2 * (alb - 3.4) + 0.5 * zme + rng.normal(0, 2.0, n))
    ag = np.clip(np.round(ag), 3, 45)

    # Potassium (maximum)
    k = (4.3 + 0.28 * aki_stage + 0.6 * esrd + 0.25 * ckd + 0.5 * dka + 0.04 * (25 - hco3)
         + 0.8 * is_("RENAL") * (rng.random(n) < 0.35) + 0.15 * is_("CSURG")
         + 0.1 * hemolysis + 0.1 * zr + rng.normal(0, 0.42, n))
    k = np.clip(k, 2.5, 9.0)

    # Liver tests
    hep = hep_inj + 0.35 * zl
    ast = np.exp(np.log(30) + 1.25 * hep + 0.35 * cirrh + 0.45 * alcohol + 0.5 * is_("TRAUMA")
                 + 0.35 * is_("CSURG") + 0.15 * sev + 0.3 * hemolysis + rng.normal(0, 0.4, n))
    # ALT follows AST but lags in muscle injury (trauma, post-CPB), alcohol and cirrhosis
    alt = np.exp(np.log(24) + 0.95 * (np.log(ast) - np.log(30)) + 0.2 * hep - 0.1 * a10
                 - 0.35 * alcohol - 0.25 * cirrh - 0.35 * is_("TRAUMA") - 0.3 * is_("CSURG")
                 - 0.2 * hemolysis + rng.normal(0, 0.3, n))
    ast = np.clip(ast, 6, 15000)
    alt = np.clip(alt, 4, 12000)

    bili = np.exp(np.log(0.6) + 1.3 * cirrh + 0.25 * is_("SEPSIS") + 0.3 * hep_inj
                  + 0.4 * hemolysis + 0.3 * panc + 0.1 * sev + 0.25 * zl + rng.normal(0, 0.45, n))
    bili = np.clip(bili, 0.1, 50)

    ldh = np.exp(np.log(215) + 0.6 * hep_inj + 0.8 * hemolysis + 0.25 * cancer + 0.15 * sev
                 + 0.2 * is_("TRAUMA") + 0.3 * is_("CSURG") + 0.25 * (np.log(ast) - np.log(30))
                 + rng.normal(0, 0.3, n))
    ldh = np.clip(ldh, 80, 15000)

    inr = (1.1 + np.exp(np.log(0.6) + 0.8 * (bili > 2.0) + 0.5 * hep_inj) * cirrh
           + np.where(anticoag, np.exp(rng.normal(np.log(1.2), 0.45, n)), 0.0)
           + 0.12 * shock + 0.06 * sev + 0.25 * is_("CSURG") + 0.08 * bleed
           + 0.6 * hep_inj * (hep_inj > 1.5) + np.abs(rng.normal(0, 0.08, n)))
    inr = np.clip(inr, 0.8, 15)

    lip = np.exp(np.log(28) + 0.25 * aki_stage + 0.5 * esrd + 0.2 * dka + 0.15 * sev
                 + rng.normal(0, 0.5, n))
    lip = np.where(panc, np.exp(rng.normal(np.log(900), 0.9, n)), lip)
    lip = np.clip(lip, 3, 15000)

    # ------------------------------------------------------------------ outcome: 30-day readmission
    # Dominated by chronic disease burden and discharge-relevant markers (anemia, low albumin,
    # uremia, hyponatremia, cholestasis); acute severity contributes weakly; elective cardiac
    # surgery and trauma have lower readmission; cirrhosis, cancer, HF, ESRD highest.
    lp = (-2.05
          + 0.35 * ckd + 0.35 * esrd + 0.45 * hf + 0.55 * cirrh + 0.55 * cancer + 0.25 * copd
          + 0.15 * dm + 0.10 * alcohol
          + 0.05 * a10 - 0.02 * a10 ** 2
          + 0.10 * sev
          - 0.35 * is_("CSURG") - 0.35 * is_("TRAUMA") - 0.15 * is_("NEURO") - 0.15 * is_("GSURG")
          + 0.15 * is_("GIBLEED") + 0.20 * is_("LIVER") + 0.10 * is_("METAB") + 0.10 * is_("CARDMED")
          - 0.035 * (hct - 30.0)
          - 0.30 * (alb - 3.0)
          + 0.20 * np.log(bun / 20.0)
          + 0.035 * np.maximum(0, 135 - na)
          + 0.12 * np.log(bili / 0.7)
          + 0.08 * np.log(inr / 1.2)
          - 0.10 * np.log(plt_ / 180.0)
          + 0.05 * np.log(lac / 1.5)
          + 0.04 * np.log(wbc / 10.0)
          + 0.08 * np.log(ldh / 250.0)
          + 0.04 * (k - 4.3))
    p_out = logistic(lp)
    outcome = (rng.random(n) < p_out).astype(int)

    # ------------------------------------------------------------------ test-ordering model (separate stream)
    u = lambda: rng_ord.random(n)
    sick = sev + 0.8 * shock  # how sick the patient looks to the team

    # CBC: wbc / hct / platelets drawn together
    cbc = u() < 0.985
    m_wbc = cbc & (u() < 0.997)
    m_hct = cbc & (u() < 0.999)
    m_plt = cbc & (u() < 0.996)

    # Basic metabolic panel: BUN, Cr, glucose, Na, K, HCO3 (+ computed anion gap)
    bmp = u() < 0.985
    m_bun = bmp & (u() < 0.998)
    m_cr = bmp & (u() < 0.998)
    m_glu = bmp & (u() < 0.995)
    m_na = bmp & (u() < 0.999)
    m_k = bmp & (u() < 0.999)
    m_hco3 = bmp & (u() < 0.997)
    m_ag = m_na & m_hco3 & (u() < 0.99)
    # Calcium: usually added to the morning chemistry, less reliably than the BMP
    m_ca = bmp & (u() < logistic(1.9 + 0.3 * sick + 0.8 * is_("CSURG") + 0.8 * panc + 0.6 * ckd))

    # Lactate: ABG / sepsis bundle / post-CPB; ordered on suspicion of hypoperfusion
    p_lac = logistic(-0.9 + 0.75 * sick + 1.6 * is_("SEPSIS") + 2.2 * is_("CSURG")
                     + 0.9 * is_("LIVER") + 0.7 * dka + 0.6 * is_("GIBLEED") + 0.5 * is_("TRAUMA")
                     + 0.4 * is_("GSURG") - 0.6 * is_("NEURO") + 0.6 * shock)
    m_lac = u() < p_lac

    # Hepatic panel: AST, ALT, bilirubin (+/- albumin) drawn together
    p_lft = logistic(-0.3 + 0.55 * sick + 3.5 * is_("LIVER") + 2.5 * is_("PANC") + 1.0 * is_("SEPSIS")
                     + 1.0 * is_("GIBLEED") + 0.6 * is_("METAB") + 0.4 * is_("TRAUMA")
                     - 0.6 * is_("CSURG") - 0.4 * is_("NEURO") + 1.2 * cirrh + 0.4 * alcohol
                     + 0.3 * cancer)
    lft = u() < p_lft
    m_ast = lft & (u() < 0.995)
    m_alt = lft & (u() < 0.99)
    m_bili = lft & (u() < 0.97)
    p_alb_with = logistic(0.9 + 0.3 * sick + 1.0 * cirrh)
    p_alb_alone = logistic(-2.6 + 0.3 * sick + 0.5 * cancer)
    m_alb = np.where(lft, u() < p_alb_with, u() < p_alb_alone)

    # INR / coagulation panel
    p_inr = logistic(0.0 + 0.5 * sick + 4.0 * is_("CSURG") + 3.0 * is_("LIVER") + 2.5 * is_("GIBLEED")
                     + 1.6 * is_("TRAUMA") + 1.0 * is_("SEPSIS") + 1.5 * is_("GSURG")
                     + 1.0 * is_("NEURO") + 2.5 * anticoag + 1.5 * cirrh - 0.6 * is_("METAB"))
    m_inr = u() < p_inr

    # LDH: ordered on suspicion (hemolysis, malignancy, tissue injury, TTP/DIC work-up)
    p_ldh = logistic(-2.3 + 0.35 * sick + 1.2 * hemolysis + 0.7 * cancer + 0.8 * is_("LIVER")
                     + 0.5 * is_("PANC") + 0.5 * (plt_ < 80) + 0.4 * is_("SEPSIS") - 0.6 * is_("CSURG"))
    m_ldh = u() < p_ldh

    # Lipase: ordered on suspicion of pancreatitis / abdominal pain
    p_lip = logistic(-2.9 + 0.2 * sick + 6.5 * is_("PANC") + 1.5 * dka + 1.4 * is_("LIVER")
                     + 1.0 * alcohol + 0.7 * is_("GSURG") + 0.6 * is_("METAB") + 0.6 * is_("GIBLEED")
                     + 0.4 * is_("SEPSIS") - 1.2 * is_("CSURG") - 0.6 * is_("NEURO"))
    m_lip = (u() < p_lip) | (panc & (u() < 0.9))

    labs = {
        "wbc_max": (wbc, m_wbc, 1), "hematocrit_min": (hct, m_hct, 1),
        "platelets_min": (plt_, m_plt, 0), "bun_max": (bun, m_bun, 0),
        "creatinine_max": (creat, m_cr, 1), "glucose_max": (glu, m_glu, 0),
        "calcium_min": (ca, m_ca, 1), "sodium_min": (na, m_na, 0),
        "potassium_max": (k, m_k, 1), "bicarbonate_min": (hco3, m_hco3, 0),
        "aniongap_max": (ag, m_ag, 0), "lactate_max": (lac, m_lac, 1),
        "ast_max": (ast, m_ast, 0), "alt_max": (alt, m_alt, 0),
        "bilirubin_max": (bili, m_bili, 1), "albumin_min": (alb, m_alb, 1),
        "ldh_max": (ldh, m_ldh, 0), "inr_max": (inr, m_inr, 1), "lipase_max": (lip, m_lip, 0),
    }
    return age.astype(int), male, labs, outcome


def fmt(v, dec):
    if dec == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{dec}f}"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for col in COLUMNS[2:-1]:
                vals, meas, dec = labs[col]
                row.append(fmt(vals[i], dec) if meas[i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
