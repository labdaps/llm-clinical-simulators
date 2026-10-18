"""Knowledge-only simulator of a general adult ICU cohort (first 24 h after ICU
admission, patients still in the ICU at 30 h), outcome = ICU death.

Usage:  python simulador.py N saida.csv

Structure (all parameters chosen from clinical knowledge, no data):
  1. Latent state: admission category (case mix), demographics, comorbidities,
     global severity, frailty, organ-dysfunction latents (circulatory,
     respiratory, renal, hepatic, coagulation, inflammation/infection,
     myocardial injury, acute blood loss, brain injury, muscle injury), DKA,
     support devices (mechanical ventilation, arterial line).
  2. Labs and vitals conditional on the latents (log-normal / skewed, shared
     latents give the correlations, physiological bounds).
  3. Outcome: logistic function of latent state plus a few direct lab effects.
  4. Test-ordering model on an independent random stream: panels drawn together
     go missing together, suspicion-driven tests depend on the latent state.
"""
import sys
import csv
import numpy as np

SEED = 20261017

COLUMNS = [
    "age", "male", "height", "weight", "alb_min", "alp_max", "alt_max", "ast_max",
    "be_min", "bicar_min", "bili_max", "bili_dir_max", "bnd_max", "bun_max", "ca_min",
    "cai_min", "ck_max", "ckmb_max", "cl_max", "crea_max", "crp_max", "fgn_min",
    "glu_max", "hgb_min", "inr_max", "k_max", "lact_max", "lymph_min", "mch_mean",
    "mchc_mean", "mcv_mean", "methb_max", "mg_min", "na_min", "neut_max", "pco2_max",
    "ph_min", "phos_max", "plt_min", "po2_min", "ptt_max", "tnt_max", "wbc_max",
    "hr_max", "sbp_min", "dbp_min", "map_min", "resp_max", "temp_max", "o2sat_min",
    "fio2_max", "urine_24h", "outcome",
]

DECIMALS = {
    "age": 0, "male": 0, "height": 0, "weight": 1, "alb_min": 1, "alp_max": 0,
    "alt_max": 0, "ast_max": 0, "be_min": 0, "bicar_min": 0, "bili_max": 1,
    "bili_dir_max": 1, "bnd_max": 0, "bun_max": 0, "ca_min": 1, "cai_min": 2,
    "ck_max": 0, "ckmb_max": 0, "cl_max": 0, "crea_max": 1, "crp_max": 1,
    "fgn_min": 0, "glu_max": 0, "hgb_min": 1, "inr_max": 1, "k_max": 1,
    "lact_max": 1, "lymph_min": 1, "mch_mean": 1, "mchc_mean": 1, "mcv_mean": 0,
    "methb_max": 1, "mg_min": 1, "na_min": 0, "neut_max": 1, "pco2_max": 0,
    "ph_min": 2, "phos_max": 1, "plt_min": 0, "po2_min": 0, "ptt_max": 1,
    "tnt_max": 2, "wbc_max": 1, "hr_max": 0, "sbp_min": 0, "dbp_min": 0,
    "map_min": 0, "resp_max": 0, "temp_max": 1, "o2sat_min": 0, "fio2_max": 0,
    "urine_24h": 0, "outcome": 0,
}

# Admission categories (case mix of patients still in a tertiary US ICU at 30 h)
CATS = ["sepsis", "resp", "cardiac_med", "cardiac_surg", "surg_trauma",
        "neuro", "gi_liver", "metab_tox"]
CAT_P = np.array([0.20, 0.13, 0.13, 0.11, 0.15, 0.12, 0.08, 0.08])

# Outcome intercept (tuned once so that ICU mortality lands near 9-10 %)
OUTCOME_INTERCEPT = -5.25


def sp(x):
    """softplus: maps a latent z to a non-negative dysfunction magnitude."""
    return np.logaddexp(0.0, x)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_main, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_main)      # latent state, values, outcome
    rmo = np.random.default_rng(s_order)     # test-ordering model only
    N = lambda sd=1.0: rng.normal(0.0, sd, n)
    U = lambda: rng.random(n)

    # ------------------------------------------------------------------ 1. latents
    cat = rng.choice(len(CATS), size=n, p=CAT_P)
    oh = np.eye(len(CATS))[cat]
    sepsis, resp_c, card, cs, surg, neuro, gi, metab = [oh[:, k] for k in range(8)]

    def by_cat(vals):
        return oh @ np.asarray(vals, dtype=float)

    age = by_cat([68, 67, 70, 67, 58, 64, 58, 50]) + N(15.5)
    age = np.clip(age, 18, 97)
    a10 = (age - 65.0) / 10.0
    male = (U() < by_cat([0.53, 0.52, 0.61, 0.70, 0.63, 0.52, 0.62, 0.51])).astype(int)

    # comorbidities
    diabetes = U() < sig(-1.0 + 0.15 * a10 + 0.6 * card + 0.4 * cs + 1.6 * metab)
    ckd = U() < sig(-2.1 + 0.45 * a10 + 0.5 * diabetes + 0.4 * card)
    chf = U() < sig(-2.0 + 0.45 * a10 + 1.6 * card + 0.5 * cs + 0.3 * resp_c)
    copd = U() < sig(-2.2 + 0.30 * a10 + 1.5 * resp_c)
    cirrhosis = U() < sig(-3.6 + 3.0 * gi + 0.4 * sepsis - 0.1 * a10)
    malig = U() < sig(-2.0 + 0.25 * a10 + 0.4 * sepsis + 0.3 * resp_c + 0.3 * surg)
    anticoag = U() < sig(-2.4 + 0.4 * a10 + 1.0 * card + 0.5 * neuro)
    alcohol = U() < (0.06 + 0.35 * cirrhosis + 0.08 * metab + 0.05 * surg)
    dka = metab * diabetes * (U() < 0.55)
    neutropenic = malig * (U() < 0.07)

    # frailty (unmeasured functional reserve)
    frail = 0.35 * a10 + 0.5 * malig + 0.3 * ckd + 0.3 * chf + N(0.9)

    # global severity
    sev = by_cat([0.55, 0.40, 0.05, -0.55, -0.10, 0.00, 0.20, -0.25]) + 0.08 * a10 + N(1.0)

    # organ-dysfunction latents (z on a logit-like scale, d = softplus(z) >= 0)
    circ = sp(by_cat([0.2, -1.1, -0.5, -0.2, -0.8, -1.9, -0.7, -1.2]) + 0.95 * sev + N(0.8))
    resp = sp(by_cat([-0.5, 0.9, -0.5, -0.6, -0.8, -0.5, -1.2, -1.2]) + 0.80 * sev
              + 0.5 * copd + 0.3 * chf + N(0.8))
    renal = sp(by_cat([-0.1, -1.1, -0.5, -0.9, -1.0, -1.7, -0.5, -0.2]) + 0.65 * sev
               + 0.45 * circ + 0.3 * chf + 0.3 * diabetes + 1.2 * dka + N(0.8))
    liver = sp(by_cat([-1.3, -2.1, -1.8, -1.9, -1.9, -2.4, 0.0, -1.9]) + 0.45 * sev
               + 2.0 * cirrhosis + 0.4 * alcohol + N(0.8))
    coag = sp(by_cat([-0.8, -1.9, -1.6, -0.5, -1.3, -2.1, -0.4, -1.8]) + 0.60 * sev
              + 0.45 * liver + 0.25 * circ + N(0.7))
    infl = sp(by_cat([1.3, 0.3, -1.1, -0.1, 0.0, -1.1, -0.6, -0.7]) + 0.40 * sev + N(0.8))
    myo = sp(by_cat([-1.0, -1.4, 0.7, 1.4, -1.6, -1.4, -1.7, -1.5]) + 0.35 * sev
             + 0.35 * circ + 0.3 * ckd + N(1.0))
    bleed = sp(by_cat([-1.0, -1.4, -1.1, 0.4, 0.3, -1.6, 1.1, -1.6]) + 0.30 * sev + N(0.8))
    brain = sp(by_cat([-2.6, -2.6, -2.1, -2.8, -1.4, 1.0, -1.6, -0.4]) + 0.45 * sev + N(1.0))
    rhabdo = sp(by_cat([-1.8, -2.4, -2.2, -1.6, -0.6, -1.9, -2.4, -0.6]) + 0.30 * sev + N(1.0))
    hep = sp(-2.2 + 1.3 * circ + 0.6 * liver + 0.4 * alcohol + N(0.8))   # hepatocellular injury
    upper_gib = gi * (U() < 0.6)

    # support devices
    vent = U() < sig(-1.4 + 1.6 * resp + 1.0 * brain + 0.5 * circ + 1.4 * cs + 0.6 * surg
                     - 0.6 * metab)
    art = U() < sig(-0.6 + 2.0 * vent + 1.1 * circ + 2.8 * cs + 0.4 * surg + 0.5 * neuro)
    heparin = (U() < (0.75 * cs + 0.45 * card + 0.10)) | (anticoag & (U() < 0.3))

    # ------------------------------------------------------------- 2. values
    height = np.where(male == 1, 176.5, 162.5) + N(7.5)
    height = np.clip(height, 135, 210)
    bmi = np.exp(np.log(27.5) + 0.06 * diabetes + 0.05 * chf - 0.06 * malig
                 - 0.04 * cirrhosis - 0.03 * a10 + N(0.22))
    weight = bmi * (height / 100.0) ** 2 + 4.0 * chf + 3.0 * cirrhosis
    weight = np.clip(weight, 30, 250)

    # albumin first (calcium depends on it)
    alb = (3.25 - 0.22 * infl - 0.30 * liver - 0.22 * frail - 0.08 * sev - 0.3 * cs
           + N(0.35))
    alb = np.clip(alb, 1.0, 5.3)

    # acid-base: lactate, metabolic base deficit, gas
    lact = np.exp(np.log(1.2) + 0.45 * circ + 0.20 * liver + 0.08 * sev + 0.35 * cs
                  + 0.25 * metab + N(0.38))
    lact = np.clip(lact, 0.3, 28.0)
    hypercap = ((copd & (U() < 0.45)) | ((resp_c == 1) & (U() < 0.15))).astype(float)
    be_lat = (1.0 - 0.9 * (lact - 1.2) - 1.5 * renal - 9.0 * dka - 0.6 * liver
              + 3.5 * hypercap + N(2.5))
    be = np.clip(be_lat - 1.0, -30, 20)                      # lowest of the day
    bicar = np.clip(24.0 + 0.8 * be_lat - 0.5 + N(1.8), 5, 48)
    # typical pCO2 of the day (respiratory compensation of metabolic acidosis)
    pco2_core = (40.0 + 9.0 * hypercap + 3.0 * resp + 2.0 * vent
                 + 0.55 * np.minimum(be_lat, 0) + N(4.0))
    pco2 = np.clip(pco2_core + np.abs(N(5.0)), 15, 140)     # highest of the day
    hco3_gas = np.clip(24.0 + be_lat, 3.0, 50.0)
    ph = 6.1 + np.log10(hco3_gas / (0.0307 * np.clip(pco2_core, 15, 140))) - 0.02 + N(0.03)
    ph = np.clip(ph, 6.70, 7.70)
    po2 = np.exp(np.log(92) - 0.32 * resp + 0.25 * cs + 0.15 * vent - 0.10 * copd + N(0.35))
    po2 = np.clip(po2, 25, 550)
    cai = 1.13 - 0.035 * circ - 0.025 * infl - 0.03 * bleed + 0.02 * N(1.0) + N(0.055)
    cai = np.clip(cai, 0.55, 1.55)
    methb = np.exp(np.log(0.8) + N(0.35))
    rare_methb = U() < 0.004
    methb = np.where(rare_methb, 2.5 + 8.0 * U(), methb)
    methb = np.clip(methb, 0.0, 20.0)

    # kidney / electrolytes
    cr_base = np.where(male == 1, 0.95, 0.75) * np.exp(-0.10 * frail + N(0.15))
    crea = cr_base * np.exp(0.95 * ckd * np.exp(N(0.35)) + 0.38 * renal + N(0.12))
    crea = np.clip(crea, 0.2, 15.0)
    bun = np.exp(np.log(15.0) + 0.75 * np.log(crea / cr_base) + 0.50 * ckd
                 + 0.55 * upper_gib + 0.25 * chf + 0.12 * a10 + 0.10 * sev + N(0.25))
    bun = np.clip(bun, 2, 280)
    k = (4.15 + 0.32 * renal + 0.35 * ckd + 0.9 * dka + 0.12 * circ + 0.25 * rhabdo
         + 0.15 * cs + N(0.42))
    k = np.clip(k, 2.0, 9.0)
    na = (138.5 - 4.0 * cirrhosis - 2.0 * chf - 1.0 * sepsis - 3.0 * dka + 1.5 * neuro
          - 0.3 * sev + N(3.6) - np.abs(N(1.5)))
    na = np.clip(na, 105, 172)
    cl = 106.0 + 0.75 * (na - 138.0) - 0.35 * (bicar - 24.0) + 0.6 * sepsis + N(2.6)
    cl = np.clip(cl, 75, 140)
    glu = np.exp(np.log(128) + 0.33 * diabetes + 0.10 * sev + 0.12 * infl + 0.15 * cs
                 + 1.25 * dka + 0.10 * brain + N(0.28))
    glu = np.clip(glu, 40, 1500)
    ca = 8.05 + 0.75 * (alb - 3.0) - 0.15 * renal + N(0.42)
    ca = np.clip(ca, 4.0, 14.0)
    mg = 1.95 + 0.10 * renal + 0.18 * ckd - 0.15 * alcohol - 0.10 * dka + N(0.24)
    mg = np.clip(mg, 0.6, 5.0)
    phos = np.exp(np.log(3.5) + 0.17 * renal + 0.30 * ckd + 0.10 * circ + 0.20 * rhabdo
                  + 0.25 * dka + N(0.22))
    phos = np.clip(phos, 0.5, 20.0)

    # liver
    shared_lft = N(0.35)
    alt = np.exp(np.log(23) + 0.95 * hep + 0.10 * rhabdo + 0.15 * cs + shared_lft + N(0.40))
    ast = np.exp(np.log(29) + 1.05 * hep + 0.55 * rhabdo + 0.45 * alcohol + 0.25 * myo
                 + 0.20 * cirrhosis + shared_lft + N(0.30))
    alt = np.clip(alt, 4, 9000)
    ast = np.clip(ast, 6, 15000)
    alp = np.exp(np.log(80) + 0.30 * liver + 0.35 * malig * (U() < 0.5) + 0.10 * infl
                 - 0.15 * cs + N(0.38))
    alp = np.clip(alp, 15, 2500)
    bili = np.exp(np.log(0.6) + 0.60 * liver + 0.18 * circ + 0.12 * hep + 0.1 * infl + N(0.40))
    bili = np.clip(bili, 0.1, 50.0)
    dir_frac = np.clip(sig(-0.8 + 0.55 * liver + 0.2 * infl + N(0.6)), 0.08, 0.92)
    bili_dir = np.clip(np.maximum(bili * dir_frac, 0.1), 0.1, bili)

    # coagulation
    inr = np.exp(np.log(1.12) + 0.18 * coag + 0.22 * liver + 0.55 * anticoag * (U() < 0.7)
                 + 0.08 * cs + N(0.09))
    inr = np.clip(inr, 0.8, 15.0)
    ptt = np.exp(np.log(28.5) + 0.12 * coag + 0.05 * liver + 0.45 * heparin * U() + N(0.11))
    ptt = np.clip(ptt, 18, 150)
    fgn = np.exp(np.log(320) + 0.30 * infl - 0.33 * coag - 0.20 * bleed - 0.25 * cs
                 - 0.15 * cirrhosis + N(0.25))
    fgn = np.clip(fgn, 40, 1200)
    plt = np.exp(np.log(215) - 0.38 * coag - 0.35 * cirrhosis - 0.35 * cs - 0.08 * bleed
                 - 1.2 * neutropenic + N(0.38))
    plt = np.clip(plt, 5, 1000)

    # blood count
    hgb = (11.0 + 0.8 * male - 1.4 * bleed - 0.9 * ckd - 0.6 * malig - 0.6 * cirrhosis
           - 0.35 * frail - 1.3 * cs + 0.4 * copd - 0.2 * infl + N(1.35))
    hgb = np.clip(hgb, 3.0, 20.0)
    wbc = np.exp(np.log(9.8) + 0.35 * infl + 0.08 * sev + 0.10 * cs + 0.1 * brain + N(0.33))
    wbc = np.where(neutropenic, wbc * 0.12, wbc)
    wbc = np.clip(wbc, 0.1, 150.0)
    nonneut = np.exp(np.log(19) - 0.22 * infl - 0.05 * sev + 1.2 * neutropenic + N(0.30))
    neut = np.clip(100.0 - nonneut, 15, 98.5)
    lymph = np.exp(np.log(9.5) - 0.30 * infl - 0.10 * sev - 0.15 * a10 + 0.9 * neutropenic
                   + N(0.45))
    lymph = np.clip(np.minimum(lymph, 100.0 - neut), 0.5, 70.0)
    bnd_pos = U() < sig(-0.9 + 0.75 * infl + 0.1 * sev)
    bnd = np.where(bnd_pos, np.exp(np.log(4.0) + 0.45 * infl + N(0.7)), 0.0)
    bnd = np.clip(np.round(bnd), 0, 60)
    mcv = 90.0 + 5.0 * alcohol + 2.0 * cirrhosis + 0.6 * a10 + N(5.5)
    mcv = np.clip(mcv, 60, 125)
    mch = mcv * 0.335 + N(0.8)
    mch = np.clip(mch, 17, 42)
    mchc = np.clip(100.0 * mch / mcv + N(0.6), 26, 38)

    # muscle / heart
    ck = np.exp(np.log(110) + 1.8 * rhabdo + 0.55 * surg + 0.9 * cs + 0.35 * myo + 0.08 * sev
                - 0.2 * (1 - male) + N(0.6))
    ck = np.clip(ck, 10, 200000)
    ckmb = np.exp(np.log(2.4) + 0.95 * myo + 0.25 * np.log(ck / 110.0) + N(0.5))
    ckmb = np.clip(ckmb, 1, 800)
    tnt = np.exp(np.log(0.018) + 1.30 * myo + 0.55 * ckd + 0.20 * renal + 0.15 * sev
                 + N(0.7))
    tnt = np.clip(tnt, 0.01, 25.0)
    crp = np.exp(np.log(55) + 0.65 * infl + N(0.6))
    crp = np.clip(crp, 0.3, 500)

    # vitals
    afib = U() < (0.06 + 0.10 * card + 0.12 * cs + 0.02 * a10)
    hr = (88.0 + 11.0 * circ + 8.0 * infl + 4.0 * resp + 25.0 * afib
          + 3.0 * metab + N(13.0))
    hr = np.clip(hr, 40, 220)
    mapm = 71.0 - 8.0 * circ - 1.5 * sev + 2.0 * neuro + N(8.0)
    mapm = np.clip(mapm, 25, 130)
    pp = 45.0 + 4.0 * a10 + N(9.0)
    sbp = np.clip(mapm + 0.66 * pp + N(6.0), 40, 220)
    dbp = np.clip(mapm - 0.34 * pp + N(5.0), 15, 130)
    rr = (23.0 + 4.0 * resp + 1.8 * infl - 0.25 * np.minimum(be_lat, 0) - 2.0 * vent
          + np.abs(N(3.0)) + N(4.0))
    rr = np.clip(rr, 8, 60)
    temp = 37.3 + 0.65 * infl - 0.15 * circ + 0.25 * brain * neuro + N(0.5)
    temp = np.clip(temp, 33.5, 41.8)
    o2sat = 100.0 - np.exp(np.log(5.0) + 0.38 * resp + 0.15 * copd + N(0.45))
    o2sat = np.clip(o2sat, 50, 100)
    fio2_v = 40.0 + 22.0 * resp + 12.0 * cs + np.abs(N(12.0))
    fio2_n = 28.0 + 10.0 * resp + N(6.0)
    fio2 = np.where(vent, fio2_v, fio2_n)
    fio2 = np.where(vent & (U() < 0.35), 100.0, fio2)      # 100 % at intubation/transport
    fio2 = np.clip(np.round(fio2 / 5.0) * 5.0, 21, 100)
    urine = np.exp(np.log(2300) - 0.42 * renal - 0.25 * circ - 0.6 * ckd * (crea > 3)
                   + 0.30 * cs + 0.4 * dka + N(0.45))
    urine = np.clip(urine, 0, 9000)
    anuric = (U() < 0.03 * (renal > 2.0) + 0.02 * ckd * (crea > 4))
    urine = np.where(anuric, 30.0 * U(), urine)

    # --------------------------------------------------------------- 3. outcome
    lo = (OUTCOME_INTERCEPT
          + 0.30 * a10
          + 0.30 * sev
          + 0.45 * circ
          + 0.40 * resp
          + 0.25 * renal
          + 0.35 * liver
          + 0.25 * coag
          + 0.95 * brain
          + 0.15 * myo
          + 0.25 * frail
          + 0.55 * malig
          + 0.20 * chf
          + 0.10 * ckd
          + 0.30 * cirrhosis
          - 1.20 * cs
          - 0.90 * dka
          - 0.30 * metab
          + 0.10 * (lact - 1.5)
          - 0.20 * (alb - 3.0)
          + 0.008 * np.maximum(bun - 25.0, 0) * 0.5
          + 0.25 * (hgb < 7.0)
          + 0.40 * neutropenic
          + 0.25 * vent
          + N(0.5))
    p_death = sig(lo)
    outcome = (U() < p_death).astype(int)

    vals = {
        "age": np.round(age), "male": male, "height": height, "weight": weight,
        "alb_min": alb, "alp_max": alp, "alt_max": alt, "ast_max": ast, "be_min": be,
        "bicar_min": bicar, "bili_max": bili, "bili_dir_max": bili_dir, "bnd_max": bnd,
        "bun_max": bun, "ca_min": ca, "cai_min": cai, "ck_max": ck, "ckmb_max": ckmb,
        "cl_max": cl, "crea_max": crea, "crp_max": crp, "fgn_min": fgn, "glu_max": glu,
        "hgb_min": hgb, "inr_max": inr, "k_max": k, "lact_max": lact, "lymph_min": lymph,
        "mch_mean": mch, "mchc_mean": mchc, "mcv_mean": mcv, "methb_max": methb,
        "mg_min": mg, "na_min": na, "neut_max": neut, "pco2_max": pco2, "ph_min": ph,
        "phos_max": phos, "plt_min": plt, "po2_min": po2, "ptt_max": ptt, "tnt_max": tnt,
        "wbc_max": wbc, "hr_max": hr, "sbp_min": sbp, "dbp_min": dbp, "map_min": mapm,
        "resp_max": rr, "temp_max": temp, "o2sat_min": o2sat, "fio2_max": fio2,
        "urine_24h": urine, "outcome": outcome,
    }

    # ------------------------------------------------------- 4. ordering model
    # Independent stream rmo. Probabilities depend on latent state / suspicion,
    # never on the (unknown to the clinician) value itself.
    UM = lambda: rmo.random(n)
    sick = sev
    measured = {}

    def draw(p):
        return UM() < np.clip(p, 0.0, 1.0)

    # anthropometrics
    measured["height"] = draw(sig(0.3 + 0.8 * cs + 0.3 * surg - 0.2 * sick))
    measured["weight"] = draw(sig(2.4 + 1.0 * cs))

    # basic metabolic panel: drawn together on essentially everyone
    bmp = draw(np.full(n, 0.985))
    for c in ["na_min", "k_max", "cl_max", "bicar_min", "bun_max", "crea_max", "glu_max"]:
        measured[c] = bmp
    # Ca / Mg / Phos: add-ons to the morning BMP, each occasionally skipped
    ext = bmp & draw(sig(2.0 + 0.5 * sick))
    measured["ca_min"] = ext & draw(np.full(n, 0.97))
    measured["mg_min"] = ext & draw(np.full(n, 0.98))
    measured["phos_max"] = ext & draw(np.full(n, 0.93))

    # complete blood count (indices come with it)
    cbc = draw(np.full(n, 0.98))
    for c in ["wbc_max", "hgb_min", "plt_min", "mcv_mean", "mch_mean", "mchc_mean"]:
        measured[c] = cbc
    # automated differential: ordered when infection is suspected
    diff = cbc & draw(sig(-0.2 + 0.9 * infl + 0.3 * sick + 0.6 * sepsis + 0.3 * malig))
    measured["neut_max"] = diff
    measured["lymph_min"] = diff & draw(np.full(n, 0.97))
    # bands only on manual smear (flagged/very abnormal count or septic picture)
    measured["bnd_max"] = diff & draw(sig(-1.6 + 0.6 * infl + 0.4 * sepsis
                                          + 0.8 * (wbc > 15) + 1.0 * (wbc < 3)))

    # coagulation panel
    coagp = draw(sig(0.5 + 0.7 * sick + 0.6 * coag + 1.5 * liver * (liver > 0.8) + 2.5 * cs
                     + 1.2 * gi + 0.8 * bleed + 1.0 * anticoag + 0.5 * neuro + 0.4 * card))
    measured["inr_max"] = coagp
    measured["ptt_max"] = coagp & draw(np.full(n, 0.97))
    measured["fgn_min"] = draw(sig(-2.6 + 2.6 * cs + 0.8 * bleed + 0.8 * coag + 1.0 * gi
                                   + 0.3 * sick + 0.6 * (surg * bleed)))

    # liver panel: ordered on suspicion (sepsis, liver, shock, abdominal), sicker -> more
    lftp = draw(sig(-0.7 + 0.6 * sick + 1.2 * sepsis + 2.2 * gi + 1.0 * liver + 0.5 * circ
                    + 0.6 * metab - 0.9 * cs - 0.4 * neuro + 0.3 * surg))
    for c in ["alt_max", "ast_max", "alp_max", "bili_max"]:
        measured[c] = lftp & draw(np.full(n, 0.985))
    measured["alb_min"] = draw(sig(-1.0 + 2.0 * lftp + 0.4 * sick + 0.4 * gi))
    measured["bili_dir_max"] = lftp & draw(sig(-3.2 + 1.1 * liver + 1.0 * (bili > 2.0)
                                                  + 0.8 * gi))

    # arterial / venous blood gas panel
    gas = draw(sig(-1.5 + 3.2 * vent + 1.4 * art + 0.6 * sick + 0.8 * resp + 1.0 * dka))
    for c in ["ph_min", "pco2_max", "po2_min"]:
        measured[c] = gas
    measured["be_min"] = gas & draw(np.full(n, 0.95))
    measured["cai_min"] = gas & draw(sig(0.5 + 1.2 * cs + 0.6 * circ + 0.5 * bleed))
    measured["methb_max"] = gas & draw(sig(-1.5 + 0.8 * cs + 0.3 * resp))
    # lactate: shock / sepsis screening, often run on the gas analyser
    measured["lact_max"] = draw(sig(-1.0 + 1.6 * sepsis + 1.0 * circ + 0.6 * sick
                                    + 1.6 * gas + 1.0 * cs + 0.5 * gi))

    # cardiac markers
    tropo = draw(sig(-1.4 + 2.6 * card + 0.7 * myo + 0.5 * sepsis + 0.6 * resp_c
                     + 0.4 * sick + 0.5 * neuro - 0.8 * cs + 0.4 * chf))
    measured["tnt_max"] = tropo
    measured["ckmb_max"] = draw(sig(-2.6 + 2.0 * card + 2.4 * cs + 0.4 * myo)) | (
        tropo & draw(np.full(n, 0.15)))
    measured["ck_max"] = draw(sig(-1.9 + 1.3 * measured["ckmb_max"] + 1.6 * rhabdo
                                  + 0.6 * surg + 0.8 * metab + 0.3 * sick))
    # CRP: rarely used in US ICUs
    measured["crp_max"] = draw(sig(-3.6 + 0.6 * infl + 0.5 * sepsis))

    # vital signs and nursing flowsheet
    for c in ["hr_max", "sbp_min", "dbp_min", "map_min", "resp_max", "o2sat_min"]:
        measured[c] = draw(np.full(n, 0.995))
    measured["temp_max"] = draw(np.full(n, 0.985))
    measured["fio2_max"] = vent | draw(sig(-0.3 + 1.0 * resp + 0.4 * sick))
    measured["urine_24h"] = draw(sig(2.6 + 0.4 * sick - 1.5 * (crea > 6) * ckd))

    return vals, measured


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
    vals, measured = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        cols = []
        for c in COLUMNS:
            d = DECIMALS[c]
            v = vals[c]
            m = measured.get(c, np.ones(n, dtype=bool))
            cols.append([fmt(v[i], d) if m[i] else "" for i in range(n)])
        for i in range(n):
            w.writerow([col[i] for col in cols])


if __name__ == "__main__":
    main()
