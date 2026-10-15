"""Knowledge-only synthetic ICU cohort simulator.

Adult ICU stays (mixed medical/surgical, US tertiary academic centre), restricted to
patients still in the ICU at 30 h. Features summarise the first 24 h; outcome = death
in the ICU during the stay.

Structure (all parameters are clinical priors, no data were consulted):
  1. Latents: admission category (case mix), sub-flags (cardiac arrest, DKA, toxic,
     GI bleed, ...), chronic comorbidities, global severity, organ-dysfunction scores
     (circulatory, renal, hepatic, coagulation, respiratory, inflammatory, bleeding,
     metabolic acidosis, hidden neurological injury), ventilation.
  2. Labs / vitals conditional on latents (log-normal or bounded normal, shared
     latents create inter-lab correlation, physiological clipping).
  3. Outcome ~ Bernoulli(logistic(latents + labs)).
  4. Test-ordering model on a separate RNG stream: routine panels drawn together,
     suspicion-driven tests depend on case mix and severity.

Usage: python simulador.py N output.csv
"""
import csv
import sys

import numpy as np

SEED = 20261014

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

# Admission categories -------------------------------------------------------------
GROUPS = ["CSURG", "SURG", "TRAUMA", "SEPSIS", "CARD", "RESP", "NEURO", "GI", "META"]
GROUP_P = np.array([0.12, 0.14, 0.06, 0.20, 0.12, 0.10, 0.11, 0.07, 0.08])

# per-group parameters: age mean, age sd, P(male), severity shift, and organ shifts
#            age  sd   male  sev   shock renal hep  coag resp infl bleed neuro
GPAR = {
    "CSURG":  (67, 10, 0.70, -0.70, 0.30, 0.00, -0.3, 0.30, -0.2, 0.0, 0.8, -1.0),
    "SURG":   (62, 15, 0.52, -0.30, 0.00, -0.1, 0.0, 0.00, -0.3, 0.4, 0.4, -0.6),
    "TRAUMA": (50, 20, 0.70, -0.10, 0.10, -0.3, -0.2, 0.30, 0.0, 0.2, 1.0, 0.6),
    "SEPSIS": (66, 15, 0.52, 0.45, 0.70, 0.60, 0.3, 0.50, 0.3, 1.4, -0.3, -0.3),
    "CARD":   (69, 13, 0.60, 0.00, 0.40, 0.20, 0.0, 0.00, 0.0, -0.2, -0.3, -0.6),
    "RESP":   (65, 15, 0.50, 0.20, 0.00, 0.00, -0.2, -0.2, 1.4, 0.5, -0.5, -0.6),
    "NEURO":  (63, 16, 0.52, 0.00, -0.4, -0.4, -0.3, -0.3, 0.0, -0.4, -0.6, 1.5),
    "GI":     (59, 15, 0.60, 0.25, 0.30, 0.30, 1.0, 0.70, -0.3, 0.3, 1.2, -0.3),
    "META":   (52, 18, 0.52, -0.40, -0.2, 0.40, -0.2, -0.3, -0.3, -0.2, -0.5, -0.1),
}
# group intercept offsets on the outcome log-odds (things not captured by labs)
G_OUT = {"CSURG": -0.8, "SURG": 0.3, "TRAUMA": 0.35, "SEPSIS": -0.5, "CARD": -0.55,
         "RESP": -0.15, "NEURO": 0.3, "GI": -0.6, "META": -0.2}

B0 = -4.95  # outcome intercept, tuned once for an ICU mortality of about 8-9 %


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sigma, n):
    return median * np.exp(sigma * rng.standard_normal(n))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # latent + values + outcome
    rng_o = np.random.default_rng(seed + 7919)  # test-ordering stream (separate)
    z = lambda: rng.standard_normal(n)

    # ---------------------------------------------------------------- latents
    g = rng.choice(len(GROUPS), size=n, p=GROUP_P)
    is_g = {name: (g == i) for i, name in enumerate(GROUPS)}
    par = np.array([GPAR[name] for name in GROUPS])[g]
    (age_mu, age_sd, p_male, sev_g, sh_g, rn_g, hp_g, cg_g, rp_g, inf_g, bl_g,
     nr_g) = par.T

    age = np.clip(age_mu + age_sd * z(), 18, 91)
    age = np.where(age < 18, 18, age)
    male = (rng.random(n) < p_male).astype(int)
    a10 = (age - 65) / 10.0

    # sub-flags within case mix
    arrest = is_g["CARD"] & (rng.random(n) < 0.18)            # post cardiac arrest
    acs = is_g["CARD"] & ~arrest & (rng.random(n) < 0.45)      # acute coronary syndrome
    chf_dec = is_g["CARD"] & ~arrest & ~acs                    # decompensated HF / arrhythmia
    dka = is_g["META"] & (rng.random(n) < 0.25)
    tox = is_g["META"] & ~dka & (rng.random(n) < 0.40)         # overdose / poisoning
    gib = is_g["GI"] & (rng.random(n) < 0.55)                  # GI bleed (rest: liver/pancreas)
    liverfail = is_g["GI"] & ~gib & (rng.random(n) < 0.45)
    pancreat = is_g["GI"] & ~gib & ~liverfail
    ich = is_g["NEURO"] & (rng.random(n) < 0.45)               # haemorrhagic stroke / SAH / TBI
    pneum = (is_g["SEPSIS"] & (rng.random(n) < 0.40)) | (is_g["RESP"] & (rng.random(n) < 0.45))

    # chronic comorbidities (age-dependent)
    ckd = rng.random(n) < sigmoid(-2.0 + 0.35 * a10 + 0.5 * is_g["CARD"])
    esrd = ckd & (rng.random(n) < 0.20)
    chf = rng.random(n) < sigmoid(-2.0 + 0.4 * a10 + 1.3 * is_g["CARD"] + 0.3 * is_g["CSURG"])
    copd = rng.random(n) < sigmoid(-2.4 + 0.25 * a10 + 1.8 * is_g["RESP"])
    diab = (rng.random(n) < sigmoid(-1.1 + 0.15 * a10 + 0.4 * (is_g["CARD"] | is_g["CSURG"]))) | dka
    cirr = rng.random(n) < np.where(is_g["GI"], 0.40, 0.03)
    cirr = cirr | liverfail & (rng.random(n) < 0.6)
    cancer = rng.random(n) < sigmoid(-2.2 + 0.2 * a10 + 0.4 * is_g["SEPSIS"] + 0.4 * is_g["SURG"])
    mets = cancer & (rng.random(n) < 0.40)
    anticoag = rng.random(n) < sigmoid(-2.6 + 0.4 * a10 + 0.8 * chf)  # warfarin / DOAC
    alcohol = rng.random(n) < (0.08 + 0.25 * cirr + 0.15 * (pancreat | gib))

    # global severity and organ-dysfunction scores
    sev = 0.85 * z() + sev_g + 0.10 * a10 + 0.25 * mets + 0.3 * cirr + 1.2 * arrest
    shock = 0.55 * sev + sh_g + 0.6 * arrest + 0.65 * z()
    renal = 0.45 * sev + rn_g + 0.25 * np.clip(shock, 0, None) + 1.1 * ckd + 1.5 * esrd \
        + 0.3 * chf + 0.6 * dka + 0.6 * z()
    isch_hep = (shock > 1.5) & (rng.random(n) < 0.25) | arrest & (rng.random(n) < 0.3)
    hep = 0.25 * sev + hp_g + 1.4 * cirr + 1.5 * liverfail + 0.3 * chf_dec + 0.6 * z()
    coag = 0.35 * sev + cg_g + 0.4 * np.clip(hep, 0, None) + 0.6 * z()
    resp = 0.45 * sev + rp_g + 0.6 * copd + 0.5 * pneum + 0.6 * z()
    infl = 0.30 * sev + inf_g + 0.5 * pneum + 0.7 * pancreat + 0.7 * z()
    bleed = bl_g + 0.8 * gib + 0.3 * anticoag + 0.6 * z()
    neuro = nr_g + 0.25 * sev + 2.0 * arrest + 0.5 * ich + 0.4 * tox + 0.8 * z()  # GCS-like, lab-invisible
    metac = 0.45 * np.clip(shock, -1, None) + 0.30 * np.clip(renal, -1, None) + 2.8 * dka \
        + 1.5 * arrest + 0.15 * sev + 0.3 * tox + 0.5 * z()

    vent = rng.random(n) < sigmoid(-1.3 + 1.4 * resp + 0.9 * np.clip(neuro, 0, None)
                                   + 2.2 * is_g["CSURG"] + 0.7 * is_g["TRAUMA"]
                                   + 0.5 * is_g["SURG"] + 0.6 * sev + 0.5 * tox)
    pressor = shock > 1.0
    o2 = vent | (rng.random(n) < sigmoid(0.3 + 1.2 * resp + 0.3 * sev))  # any supplemental O2

    # --------------------------------------------------------- anthropometry
    height = np.where(male == 1, 175.5 + 7.5 * z(), 162.0 + 7.0 * z()) - 0.6 * np.clip(a10, 0, None)
    height = np.clip(height, 135, 210)
    bmi = np.clip(28.0 * np.exp(0.23 * z() + 0.12 * diab - 0.05 * is_g["META"]), 13, 75)
    weight = np.clip(bmi * (height / 100) ** 2 * np.exp(0.03 * z()), 30, 300)

    # ------------------------------------------------------------------ labs
    # blood gas / acid-base
    be = -1.0 - 3.2 * metac + 2.5 * copd + 2.2 * z()
    be = np.clip(be, -30, 20)
    pco2 = 43 + 6.0 * np.clip(resp, 0, None) + 7.0 * copd * (rng.random(n) < 0.6) \
        + 0.6 * np.clip(-be, 0, None) * vent + 5 * z()
    pco2 = pco2 + np.where(dka, -15, 0)           # respiratory compensation
    pco2 = np.clip(np.where(pco2 < 20, 20 + 3 * rng.random(n), pco2), 18, 130)
    hco3_gas = np.clip(24.5 + 0.93 * be + 0.6 * z(), 3, 50)
    pco2_at = np.clip(pco2 - rng.exponential(3.0, n), 15, 130)
    ph = 6.1 + np.log10(hco3_gas / (0.0307 * pco2_at)) - np.abs(0.015 * z())
    ph = np.clip(ph, 6.75, 7.65)
    po2 = np.exp(np.log(88) - 0.20 * resp + 0.15 * is_g["CSURG"] + 0.12 * vent + 0.28 * z())
    po2 = np.clip(po2, 28, 550)
    lact = np.clip(1.5 * np.exp(0.40 * np.clip(shock, -1, None) + 0.12 * sev + 0.35 * is_g["CSURG"]
                                + 0.9 * arrest + 0.3 * isch_hep + 0.2 * cirr + 0.3 * dka
                                + 0.35 * z()), 0.3, 25)
    methb = np.clip(0.9 * np.exp(0.35 * z()) + 6 * (rng.random(n) < 0.003) * rng.random(n), 0.1, 20)

    # electrolytes / renal
    bicar = np.clip(24.0 + 0.85 * (be + 1.0) + 1.3 * z(), 4, 45)
    na = np.clip(138.5 - 2.5 * cirr - 1.5 * chf - 2.0 * dka + 0.5 * sev * 0
                 + 3.8 * z() + np.where(rng.random(n) < 0.04, -10 * rng.random(n), 0), 108, 170)
    cl = np.clip(104.5 + 0.55 * (na - 138.5) - 0.35 * (bicar - 24) + 0.8 * is_g["SEPSIS"]
                 + 3.0 * z(), 75, 135)
    bun = np.clip(17 * np.exp(0.40 * renal + 0.10 * a10 + 0.45 * gib + 0.25 * z()), 2, 250)
    crea_med = np.where(male == 1, 1.0, 0.8)
    crea = np.clip(crea_med * np.exp(0.42 * renal + 0.9 * esrd + 0.22 * z()), 0.2, 20)
    k = np.clip(4.1 + 0.30 * renal + 0.5 * esrd - 0.05 * (bicar - 24) + 0.7 * dka
                + 0.45 * z() + 0.25 * np.abs(z()), 2.3, 9.0)
    glu = np.clip(140 * np.exp(0.10 * sev + 0.28 * diab + 0.25 * is_g["CSURG"] + 1.2 * dka
                               + 0.2 * is_g["NEURO"] + 0.30 * z()), 40, 1500)
    alb = np.clip(3.3 - 0.25 * sev - 0.45 * cirr - 0.30 * is_g["SEPSIS"] - 0.15 * mets
                  - 0.2 * np.clip(infl, 0, None) + 0.45 * z(), 1.0, 5.2)
    ca = np.clip(8.4 + 0.55 * (alb - 3.3) - 0.15 * renal * (renal > 0) - 0.15 * pancreat
                 + 0.45 * z(), 4.5, 13.5)
    cai = np.clip(1.13 + 0.06 * (ca - 8.4) / 0.5 * 0.5 - 0.02 * sev - 0.04 * is_g["CSURG"]
                  - 0.04 * pancreat + 0.04 * z(), 0.6, 1.5)
    mg = np.clip(1.95 + 0.12 * renal - 0.15 * alcohol + 0.25 * is_g["CSURG"] + 0.25 * z(), 0.6, 4.5)
    phos = np.clip(3.6 * np.exp(0.22 * renal + 0.18 * esrd + 0.10 * np.clip(shock, 0, None)
                                + 0.2 * dka + 0.20 * z()), 0.5, 20)

    # liver
    hep_inj = 0.35 * np.clip(hep, -1, None) + 2.5 * isch_hep
    ast = np.clip(32 * np.exp(0.55 * hep_inj + 0.4 * is_g["CSURG"] + 0.3 * is_g["TRAUMA"]
                              + 0.30 * alcohol + 0.55 * z()), 6, 15000)
    alt = np.clip(ast * np.exp(-0.18 - 0.25 * alcohol + 0.40 * z()), 3, 12000)
    alp = np.clip(85 * np.exp(0.25 * np.clip(hep, 0, None) + 0.3 * mets + 0.40 * z()), 15, 2500)
    bili = np.clip(0.65 * np.exp(0.55 * np.clip(hep, -0.5, None) + 0.10 * sev + 0.45 * z()), 0.1, 50)
    dir_frac = np.clip(0.30 + 0.25 * sigmoid(np.log(bili) * 1.5) + 0.06 * z(), 0.1, 0.9)
    bili_dir = np.clip(bili * dir_frac, 0.1, 40)

    # haematology
    hgb = np.clip(11.3 - 0.9 * (male == 0) - 1.3 * bleed * (bleed > 0) - 1.4 * is_g["CSURG"]
                  - 0.8 * ckd - 0.3 * sev - 0.5 * mets + 1.5 * z(), 3.5, 20)
    plt = np.clip(205 * np.exp(-0.30 * coag - 0.45 * cirr - 0.30 * is_g["CSURG"] + 0.12 * infl
                               - 0.25 * mets * (rng.random(n) < 0.3) + 0.35 * z()), 5, 1100)
    wbc = 11.0 * np.exp(0.28 * infl + 0.30 * is_g["CSURG"] + 0.20 * is_g["TRAUMA"] + 0.30 * z())
    leuko = (is_g["SEPSIS"] | cancer) & (rng.random(n) < 0.06)  # leukopenia (sepsis, chemo)
    wbc = np.clip(np.where(leuko, 2.0 * np.exp(0.6 * z()), wbc), 0.1, 150)
    neut = np.clip(78 + 5.5 * infl + 2.0 * is_g["CSURG"] + 5.5 * z(), 25, 98)
    lymph = np.clip((99.5 - neut) * np.exp(-0.45 + 0.35 * z()) - 1.5 * np.clip(sev, 0, None),
                    0.3, 60)
    bands = np.clip(np.exp(np.log(2.0) + 0.55 * np.clip(infl, 0, None) + 0.8 * z()) - 1, 0, 60)
    mcv = np.clip(90.5 + 4.5 * alcohol + 2.0 * cirr + 1.0 * a10 - 2.0 * ckd * 0 + 5.0 * z(), 60, 125)
    mch = np.clip(mcv * (0.334 + 0.010 * z()), 17, 42)
    mchc = np.clip(100 * mch / mcv + 0.3 * z(), 26, 38)
    inr = np.clip(1.15 * np.exp(0.15 * coag + 0.45 * cirr + 0.55 * liverfail + 0.75 * anticoag
                                + 0.20 * isch_hep + 0.10 * is_g["CSURG"] + 0.12 * z()), 0.8, 15)
    hepar = (is_g["CSURG"] & (rng.random(n) < 0.3)) | (acs & (rng.random(n) < 0.7)) \
        | (rng.random(n) < 0.12)
    ptt = np.clip(29 * np.exp(0.10 * coag + 0.12 * cirr + 0.55 * hepar * rng.random(n)
                              + 0.12 * z()), 18, 150)
    fgn = np.clip(360 + 70 * infl - 80 * np.clip(coag, 0, None) - 90 * is_g["CSURG"]
                  - 60 * liverfail - 40 * gib + 90 * z(), 40, 1100)

    # cardiac / muscle
    tnt_base = 0.02 * np.exp(0.30 * a10 + 0.6 * ckd + 0.8 * esrd + 0.35 * sev + 0.5 * chf + 0.7 * z())
    tnt = tnt_base + acs * np.exp(np.log(0.8) + 1.3 * z()) \
        + is_g["CSURG"] * np.exp(np.log(0.6) + 0.6 * z()) + arrest * np.exp(np.log(0.6) + 1.0 * z()) \
        + (is_g["SEPSIS"] * np.clip(shock, 0, None)) * 0.05 * np.exp(0.6 * z())
    tnt = np.clip(tnt, 0.01, 25)
    ck = 120 * np.exp(0.15 * male + 1.5 * is_g["TRAUMA"] * rng.random(n) + 1.4 * is_g["CSURG"]
                      + 1.2 * tox * (rng.random(n) < 0.35) + 0.6 * arrest + 0.4 * acs
                      + 0.2 * sev - 0.3 * a10 + 0.8 * z())
    ck = np.clip(ck, 10, 100000)
    ckmb = np.clip(2.5 * np.exp(1.6 * acs * (0.5 + rng.random(n)) + 2.2 * is_g["CSURG"]
                                + 1.0 * arrest + 0.08 * np.log(ck / 120) + 0.6 * z()), 0.5, 500)
    crp = np.clip(45 * np.exp(0.55 * infl + 0.4 * is_g["CSURG"] + 0.8 * z()), 0.3, 500)

    # vitals
    hr = np.clip(98 + 8 * np.clip(shock, 0, None) + 8 * infl + 6 * resp - 4 * acs + 14 * z()
                 + 15 * (rng.random(n) < 0.07), 40, 220)
    sbp = np.clip(98 - 9 * shock - 3 * sev + 4 * is_g["NEURO"] + 3 * a10 + 13 * z(), 40, 200)
    dbp = np.clip(sbp * (0.50 + 0.04 * z()) - 2 * np.clip(shock, 0, None) - 3 * infl - 2 * a10, 15, 120)
    mapp = dbp + (sbp - dbp) / 3.0 + 3.0 * z()
    mapp = np.clip(mapp, dbp + 1, sbp - 1)
    rr = np.clip(25 + 4.0 * resp + 1.5 * metac + 2 * infl - 3 * vent * (resp < 0.5) + 4.5 * z(),
                 8, 60)
    temp = 37.35 + 0.55 * np.clip(infl, 0, None) + 0.10 * infl - 0.4 * arrest \
        - 0.2 * (a10 > 1) + 0.45 * z()
    temp = np.clip(temp + np.where(rng.random(n) < 0.03, -1.5 * rng.random(n), 0), 32.5, 42)
    o2sat = 100 - np.exp(np.log(6.0) + 0.30 * resp + 0.12 * sev + 0.45 * z())
    o2sat = np.clip(o2sat, 50, 100)
    fio2 = np.where(vent, 50 + 12 * np.clip(resp, 0, None) + 12 * z(),
                    35 + 15 * np.clip(resp, 0, None) + 12 * z())
    fio2 = np.clip(fio2, 21, 100)
    fio2 = np.where(rng.random(n) < 0.08 * vent + 0.05 * resp.clip(0, None), 100, fio2)
    urine = 1750 * np.exp(-0.35 * renal - 0.20 * np.clip(shock, 0, None) + 0.25 * is_g["CSURG"]
                          + 0.20 * chf + 0.35 * dka + 0.45 * z())
    urine = np.where(esrd & (rng.random(n) < 0.6), rng.exponential(60, n), urine)
    urine = np.clip(urine, 0, 10000)

    # --------------------------------------------------------------- outcome
    lp = (B0 + np.array([G_OUT[x] for x in GROUPS])[g]
          + 0.32 * a10 + 0.50 * sev + 0.30 * shock + 0.20 * renal + 0.20 * hep
          + 0.25 * resp + 0.70 * neuro + 1.0 * arrest + 0.7 * mets + 0.4 * cancer
          + 0.4 * cirr + 0.25 * chf + 0.2 * copd
          # direct lab terms (values that clinicians and scores read)
          + 0.45 * np.log(lact / 1.5) + 2.0 * np.clip(7.30 - ph, 0, None)
          - 0.30 * np.log(plt / 200) - 0.35 * (alb - 3.3) + 0.20 * np.log(bun / 18)
          + 0.20 * np.log(bili / 0.7) + 0.20 * np.clip(inr - 1.3, 0, 3)
          - 0.010 * (mapp - 60) + 0.10 * np.clip(-(o2sat - 92), 0, None) ** 0.5
          + 0.20 * np.clip(rr - 25, 0, None) / 5 - 0.20 * np.log(urine.clip(50) / 1500)
          + 0.05 * np.abs(temp - 37.2) / 0.5 - 0.08 * np.clip(hgb - 7, None, 0))
    outcome = (rng.random(n) < sigmoid(lp)).astype(int)

    vals = {
        "age": age, "male": male, "height": height, "weight": weight, "alb_min": alb,
        "alp_max": alp, "alt_max": alt, "ast_max": ast, "be_min": be, "bicar_min": bicar,
        "bili_max": bili, "bili_dir_max": bili_dir, "bnd_max": bands, "bun_max": bun,
        "ca_min": ca, "cai_min": cai, "ck_max": ck, "ckmb_max": ckmb, "cl_max": cl,
        "crea_max": crea, "crp_max": crp, "fgn_min": fgn, "glu_max": glu, "hgb_min": hgb,
        "inr_max": inr, "k_max": k, "lact_max": lact, "lymph_min": lymph, "mch_mean": mch,
        "mchc_mean": mchc, "mcv_mean": mcv, "methb_max": methb, "mg_min": mg, "na_min": na,
        "neut_max": neut, "pco2_max": pco2, "ph_min": ph, "phos_max": phos, "plt_min": plt,
        "po2_min": po2, "ptt_max": ptt, "tnt_max": tnt, "wbc_max": wbc, "hr_max": hr,
        "sbp_min": sbp, "dbp_min": dbp, "map_min": mapp, "resp_max": rr, "temp_max": temp,
        "o2sat_min": o2sat, "fio2_max": fio2, "urine_24h": urine, "outcome": outcome,
    }

    # ------------------------------------------------------- ordering model
    # all draws below use rng_o only
    u = lambda: rng_o.random(n)
    sick = sev + 0.5 * np.clip(shock, 0, None)
    meas = {}

    def panel(p):
        return u() < p

    # basic metabolic panel: drawn together on essentially every ICU patient
    bmp = panel(0.985)
    for c in ["na_min", "k_max", "cl_max", "bicar_min", "bun_max", "crea_max", "glu_max"]:
        meas[c] = bmp & (u() < 0.997)
    # CBC with indices (always reported together)
    cbc = panel(0.98)
    for c in ["hgb_min", "plt_min", "wbc_max"]:
        meas[c] = cbc & (u() < 0.998)
    idx = cbc & (u() < 0.985)
    for c in ["mch_mean", "mchc_mean", "mcv_mean"]:
        meas[c] = idx
    # automated differential: ordered with suspicion of infection / sicker patients
    diff = cbc & (u() < sigmoid(0.1 + 0.8 * infl + 0.8 * is_g["SEPSIS"] + 0.3 * sick
                                - 0.9 * is_g["CSURG"] + 0.5 * (temp > 38.3)))
    meas["neut_max"] = diff & (u() < 0.99)
    meas["lymph_min"] = diff & (u() < 0.99)
    # bands only on manual smear (left shift, atypical counts)
    meas["bnd_max"] = diff & (u() < sigmoid(-1.6 + 0.6 * infl + 0.8 * ((wbc > 20) | (wbc < 3))
                                           + 0.3 * sick))
    # Ca / Mg / Phos: routine morning add-ons to the BMP
    ext = bmp & (u() < 0.93)
    meas["mg_min"] = ext & (u() < 0.98)
    meas["ca_min"] = ext & (u() < 0.96)
    meas["phos_max"] = ext & (u() < 0.90)
    # coagulation: PT/INR and PTT drawn together
    pcoag = sigmoid(0.4 + 3.5 * is_g["CSURG"] + 1.5 * (gib | is_g["TRAUMA"]) + 1.2 * cirr
                    + 1.0 * anticoag + 0.9 * hepar + 0.6 * is_g["SEPSIS"] + 0.5 * sick
                    + 0.8 * is_g["NEURO"] * ich)
    coagp = u() < pcoag
    meas["inr_max"] = coagp & (u() < 0.99)
    meas["ptt_max"] = coagp & (u() < np.where(hepar, 0.99, 0.90))
    # fibrinogen: bleeding / DIC / post-bypass suspicion
    meas["fgn_min"] = u() < sigmoid(-3.2 + 2.6 * is_g["CSURG"] + 1.6 * (gib | is_g["TRAUMA"])
                                    + 1.2 * liverfail + 0.8 * np.clip(coag, 0, None)
                                    + 0.4 * sick + 0.6 * (plt < 80))
    # liver panel: ordered on suspicion (sepsis, GI/liver, shock, abdominal)
    lft = u() < sigmoid(-0.5 + 2.0 * is_g["GI"] + 1.0 * is_g["SEPSIS"] + 1.0 * cirr
                        + 0.5 * sick - 0.9 * is_g["CSURG"] + 0.5 * tox - 0.3 * is_g["NEURO"])
    for c in ["alt_max", "ast_max", "alp_max", "bili_max"]:
        meas[c] = lft & (u() < 0.985)
    meas["alb_min"] = (lft & (u() < 0.78)) | (~lft & (u() < 0.08))
    meas["bili_dir_max"] = meas["bili_max"] & (u() < sigmoid(-2.6 + 1.2 * (bili > 2.0)
                                                             + 1.2 * is_g["GI"]))
    # arterial blood gas panel (pH, pCO2, pO2, BE together)
    abg = u() < sigmoid(-0.6 + 3.2 * vent + 3.0 * is_g["CSURG"] + 1.0 * resp
                        + 0.6 * np.clip(shock, 0, None) + 1.5 * dka + 0.3 * sick)
    for c in ["ph_min", "pco2_max", "po2_min"]:
        meas[c] = abg & (u() < 0.995)
    meas["be_min"] = abg & (u() < 0.97)
    meas["cai_min"] = (abg & (u() < 0.72)) | (~abg & (u() < 0.05))
    meas["methb_max"] = abg & (u() < 0.35)  # co-oximetry reported only on some analysers/orders
    meas["lact_max"] = u() < np.where(abg, 0.78, sigmoid(-1.5 + 1.8 * is_g["SEPSIS"]
                                                         + 0.8 * np.clip(shock, 0, None)))
    # cardiac markers: on suspicion
    trop = u() < sigmoid(-1.4 + 3.0 * is_g["CARD"] + 1.2 * is_g["CSURG"] + 0.6 * is_g["SEPSIS"]
                         + 0.4 * sick + 0.4 * chf + 0.3 * a10 - 0.5 * is_g["TRAUMA"])
    meas["tnt_max"] = trop
    meas["ckmb_max"] = trop & (u() < sigmoid(-0.9 + 1.2 * (acs | is_g["CSURG"])))
    meas["ck_max"] = meas["ckmb_max"] & (u() < 0.85) | (u() < sigmoid(
        -2.6 + 1.6 * is_g["TRAUMA"] + 1.6 * tox + 0.8 * arrest + 0.3 * sick))
    meas["crp_max"] = u() < sigmoid(-3.3 + 0.8 * is_g["SEPSIS"] + 0.5 * is_g["SURG"])
    # vitals and charted values
    meas["hr_max"] = u() < 0.997
    nibp = u() < 0.995
    meas["sbp_min"] = nibp
    meas["dbp_min"] = nibp & (u() < 0.998)
    meas["map_min"] = nibp & (u() < 0.995)
    meas["resp_max"] = u() < 0.995
    meas["temp_max"] = u() < 0.98
    meas["o2sat_min"] = u() < 0.995
    meas["fio2_max"] = u() < np.where(vent, 0.96, np.where(o2, 0.30, 0.05))
    meas["urine_24h"] = u() < sigmoid(2.4 + 0.4 * sick + 0.6 * vent)
    meas["height"] = u() < sigmoid(0.3 + 1.6 * is_g["CSURG"] + 0.3 * is_g["SURG"])
    meas["weight"] = u() < 0.93

    return vals, meas, g


FMT = {
    "age": 0, "male": None, "height": 0, "weight": 1, "alb_min": 1, "alp_max": 0,
    "alt_max": 0, "ast_max": 0, "be_min": 0, "bicar_min": 0, "bili_max": 1,
    "bili_dir_max": 1, "bnd_max": 0, "bun_max": 0, "ca_min": 1, "cai_min": 2, "ck_max": 0,
    "ckmb_max": 0, "cl_max": 0, "crea_max": 1, "crp_max": 1, "fgn_min": 0, "glu_max": 0,
    "hgb_min": 1, "inr_max": 1, "k_max": 1, "lact_max": 1, "lymph_min": 1, "mch_mean": 1,
    "mchc_mean": 1, "mcv_mean": 0, "methb_max": 1, "mg_min": 1, "na_min": 0, "neut_max": 1,
    "pco2_max": 0, "ph_min": 2, "phos_max": 1, "plt_min": 0, "po2_min": 0, "ptt_max": 1,
    "tnt_max": 2, "wbc_max": 1, "hr_max": 0, "sbp_min": 0, "dbp_min": 0, "map_min": 0,
    "resp_max": 0, "temp_max": 1, "o2sat_min": 0, "fio2_max": 0, "urine_24h": 0,
    "outcome": None,
}


def fmt(v, d):
    if d is None:
        return str(int(v))
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N output.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    vals, meas, _ = simulate(n)
    cols = []
    for c in COLUMNS:
        d = FMT[c]
        arr = vals[c]
        m = meas.get(c, np.ones(n, dtype=bool))
        cols.append([fmt(arr[i], d) if m[i] else "" for i in range(n)])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow([col[i] for col in cols])


if __name__ == "__main__":
    main()
