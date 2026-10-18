"""
Knowledge-only simulator of an unselected adult ICU cohort (US tertiary academic
hospital, patients still in the ICU 30 h after admission). Variables summarise the
first 24 h; outcome = death in the ICU during this stay.

Generative structure
    1. Case mix (admission group + subtype), age, sex, comorbidities.
    2. Global severity S and organ-dysfunction latents (shock, respiratory, renal,
       hepatic, coagulation, inflammation/infection, neurologic, bleeding,
       myocardial injury), each softplus(group intercept + b*S + noise).
       Mechanical ventilation as a latent treatment state.
    3. Labs and vitals conditional on the latents, mostly log-normal (right
       skewed), with physiological coupling (Henderson-Hasselbalch for the blood
       gas, anion gap for chloride, MCH = MCV*MCHC, MAP from SBP/DBP, AST/ALT,
       direct/total bilirubin, BUN/creatinine) and clipping to plausible bounds.
    4. Outcome: Bernoulli(logistic(latent state + selected true lab values)).
    5. Test ordering: separate random stream; panels drawn together go missing
       together; suspicion-driven tests depend on group and on the latents.

Usage: python simulador.py N output.csv
Only Python standard library + numpy. Fixed seed -> deterministic output.
"""
import sys
import csv
import numpy as np

SEED = 20261016

COLUMNS = [
    "age", "male", "height", "weight", "alb_min", "alp_max", "alt_max", "ast_max",
    "be_min", "bicar_min", "bili_max", "bili_dir_max", "bnd_max", "bun_max",
    "ca_min", "cai_min", "ck_max", "ckmb_max", "cl_max", "crea_max", "crp_max",
    "fgn_min", "glu_max", "hgb_min", "inr_max", "k_max", "lact_max", "lymph_min",
    "mch_mean", "mchc_mean", "mcv_mean", "methb_max", "mg_min", "na_min",
    "neut_max", "pco2_max", "ph_min", "phos_max", "plt_min", "po2_min", "ptt_max",
    "tnt_max", "wbc_max", "hr_max", "sbp_min", "dbp_min", "map_min", "resp_max",
    "temp_max", "o2sat_min", "fio2_max", "urine_24h", "outcome",
]

# decimals used when writing each column
DEC = {
    "age": 0, "male": 0, "height": 1, "weight": 1, "alb_min": 1, "alp_max": 0,
    "alt_max": 0, "ast_max": 0, "be_min": 1, "bicar_min": 0, "bili_max": 1,
    "bili_dir_max": 1, "bnd_max": 0, "bun_max": 0, "ca_min": 1, "cai_min": 2,
    "ck_max": 0, "ckmb_max": 1, "cl_max": 0, "crea_max": 1, "crp_max": 1,
    "fgn_min": 0, "glu_max": 0, "hgb_min": 1, "inr_max": 1, "k_max": 1,
    "lact_max": 1, "lymph_min": 1, "mch_mean": 1, "mchc_mean": 1, "mcv_mean": 1,
    "methb_max": 1, "mg_min": 1, "na_min": 0, "neut_max": 1, "pco2_max": 0,
    "ph_min": 2, "phos_max": 1, "plt_min": 0, "po2_min": 0, "ptt_max": 1,
    "tnt_max": 2, "wbc_max": 1, "hr_max": 0, "sbp_min": 0, "dbp_min": 0,
    "map_min": 0, "resp_max": 0, "temp_max": 1, "o2sat_min": 0, "fio2_max": 0,
    "urine_24h": 0, "outcome": 0,
}

# admission groups
G_SEPSIS, G_CARDSURG, G_SURG, G_CARDMED, G_RESP, G_NEURO, G_GI, G_OTHER = range(8)
G_PROB = np.array([0.22, 0.11, 0.15, 0.13, 0.11, 0.12, 0.09, 0.07])

OUTCOME_INTERCEPT = -5.80  # calibrated once (fixed), not re-fitted per run


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def lognorm(rng, logmean, sd):
    return np.exp(logmean + rng.normal(0.0, sd, size=np.shape(logmean)))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_clin, s_ord = ss.spawn(2)
    rng = np.random.default_rng(s_clin)      # clinical / outcome stream
    rng_o = np.random.default_rng(s_ord)     # test-ordering stream (independent)

    # ------------------------------------------------------------------ 1. case mix
    g = rng.choice(8, size=n, p=G_PROB)
    is_ = lambda k: (g == k).astype(float)
    sep, csurg, surg, cmed, resp_g, neu, gi, oth = (is_(k) for k in range(8))

    u = rng.random(n)
    trauma = surg * (u < 0.35)                     # trauma within surgical
    arrest = cmed * (u < 0.18)                     # post cardiac arrest
    acs = cmed * (u >= 0.18) * (u < 0.55)          # ACS / cardiogenic
    ich = neu * (u < 0.45)                         # ICH/SAH/TBI vs stroke/seizure
    pancreat = gi * (u < 0.20)
    gib = gi * (u >= 0.20) * (u < 0.75)
    liverfail = gi * (u >= 0.75)
    dka = oth * (u < 0.30)
    overdose = oth * (u >= 0.30) * (u < 0.60)

    age_mu = np.array([66, 66, 60, 67, 67, 63, 58, 50], float)[g]
    age_mu = age_mu - 22 * trauma - 12 * dka - 15 * overdose
    age = np.clip(rng.normal(age_mu, 15.5), 18, 91).round()
    pmale = np.array([0.53, 0.70, 0.58, 0.60, 0.50, 0.53, 0.60, 0.52])[g]
    pmale = np.where(trauma > 0, 0.72, pmale)
    male = (rng.random(n) < pmale).astype(float)

    a10 = (age - 63) / 10.0
    diabetes = (rng.random(n) < sigmoid(-1.0 + 0.2 * a10 + 0.5 * cmed + 0.4 * csurg + 3.5 * dka)).astype(float)
    ckd = (rng.random(n) < sigmoid(-1.8 + 0.35 * a10 + 0.5 * diabetes + 0.4 * cmed)).astype(float)
    esrd = ckd * (rng.random(n) < 0.18)
    chf = (rng.random(n) < sigmoid(-1.7 + 0.4 * a10 + 1.4 * cmed + 0.6 * csurg + 0.3 * resp_g)).astype(float)
    copd = (rng.random(n) < sigmoid(-2.0 + 0.3 * a10 + 1.8 * resp_g)).astype(float)
    cirrh = (rng.random(n) < sigmoid(-3.6 + 2.6 * gi + 3.0 * liverfail + 0.8 * gib)).astype(float)
    cancer = (rng.random(n) < sigmoid(-1.9 + 0.2 * a10 + 0.4 * sep + 0.3 * resp_g + 0.3 * surg)).astype(float)
    anticoag = (rng.random(n) < sigmoid(-2.6 + 0.3 * a10 + 0.8 * cmed + 0.4 * neu)).astype(float)

    # ------------------------------------------------------------------ 2. latents
    s_mu = np.array([0.35, -0.55, -0.15, 0.10, 0.30, 0.05, 0.20, -0.25])[g]
    s_mu = s_mu + 0.12 * a10 + 0.15 * (chf + ckd + cirrh + cancer) + 0.9 * arrest - 0.5 * dka - 0.3 * overdose
    S = rng.normal(s_mu, 1.0)

    def organ(a_by_g, b, extra, sd=0.8):
        return softplus(np.asarray(a_by_g, float)[g] + b * S + extra + rng.normal(0, sd, n))

    shock = organ([0.0, -0.3, -0.8, -0.4, -1.0, -1.6, -0.6, -1.0], 0.9, 0.9 * arrest + 0.4 * acs + 0.3 * gib)
    resp = organ([-0.3, -0.4, -0.8, -0.6, 0.9, -0.8, -1.0, -1.1], 0.8, 0.5 * copd + 0.4 * arrest + 0.3 * pancreat + 0.3 * overdose)
    renal = organ([-0.2, -0.8, -1.0, -0.6, -1.0, -1.6, -0.6, -0.4], 0.7, 0.9 * dka + 0.4 * ckd + 0.4 * chf)
    liver = organ([-1.5, -2.0, -2.0, -2.0, -2.3, -2.6, -0.6, -1.9], 0.5, 1.4 * cirrh + 1.8 * liverfail + 1.0 * arrest + 0.4 * pancreat)
    coag = organ([-0.8, -0.6, -1.2, -1.6, -1.7, -1.9, -0.6, -1.7], 0.7, 1.0 * cirrh + 0.8 * liverfail + 0.4 * trauma)
    infl = organ([1.4, 0.0, 0.2, -0.6, 0.6, -0.7, 0.1, -0.6], 0.4, 1.2 * pancreat + 0.3 * trauma + 0.3 * dka)
    neuro = organ([-1.3, -1.6, -1.6, -1.3, -1.3, 0.9, -1.4, -0.4], 0.6, 2.2 * arrest + 1.4 * overdose + 0.8 * ich + 0.6 * liverfail)
    bleed = organ([-2.6, -0.2, -0.8, -2.6, -2.8, -2.6, -2.0, -2.6], 0.3, 1.0 * trauma + 2.6 * gib + 0.5 * cirrh)
    myo = organ([-1.2, 0.3, -1.6, 0.0, -1.3, -1.7, -1.9, -1.8], 0.5, 1.6 * acs + 1.0 * arrest)

    vent = (rng.random(n) < sigmoid(-2.2 + 1.4 * resp + 1.1 * neuro + 0.5 * shock + 2.6 * csurg + 1.0 * trauma + 0.6 * ich - 0.8 * dka)).astype(float)

    # ------------------------------------------------------------------ 3. labs / vitals
    z = lambda sd=1.0: rng.normal(0.0, sd, n)

    # anthropometry
    height = np.clip(np.where(male > 0, 176.0, 162.5) + z(7.3) - 0.08 * np.maximum(age - 50, 0), 140, 205)
    bmi = np.clip(np.exp(np.log(27.8) + 0.07 * diabetes - 0.05 * cancer + z(0.21)), 14, 70)
    weight = np.clip(bmi * (height / 100.0) ** 2, 33, 250)

    # acid-base / lactate
    lact = np.clip(lognorm(rng, np.log(1.25) + 0.38 * shock + 0.18 * liver + 0.08 * S
                           + 0.35 * csurg + 0.45 * dka + 0.75 * arrest + 0.2 * trauma, 0.38), 0.3, 25)
    hypercap = (copd * (rng.random(n) < 0.45)) + overdose * (rng.random(n) < 0.3)
    hypercap = np.clip(hypercap, 0, 1)
    bicar = (25.0 - 0.85 * (lact - 1.3) - 1.6 * renal - 2.5 * esrd - 10.0 * dka * (0.6 + 0.4 * rng.random(n))
             + 4.0 * hypercap - 1.0 * csurg + z(2.4))
    bicar = np.clip(bicar, 4, 48)
    pco2 = np.clip(1.5 * bicar + 9 + 14 * hypercap + 3.0 * resp * vent + 1.5 * neuro + z(5.5), 14, 130)
    ph = np.clip(6.1 + np.log10((bicar + z(1.0)) / (0.0307 * pco2)) - 0.015 + z(0.025), 6.70, 7.70)
    hco3_gas = np.clip(bicar + z(1.3), 3, 50)
    be = np.clip(0.93 * (hco3_gas - 24.4 + 14.8 * (ph - 7.40)) - 0.5 + z(1.0), -32, 25)

    # oxygenation
    po2 = np.clip(lognorm(rng, np.log(88) - 0.22 * resp + 0.15 * vent + 0.35 * csurg, 0.32), 22, 550)
    o2def = lognorm(rng, np.log(4.5) + 0.35 * resp + 0.15 * shock + 0.2 * copd - 0.15 * vent, 0.45)
    o2sat = np.clip(100.5 - o2def, 50, 100)
    fio2_v = 40 + 18 * resp + 8 * shock + z(12)
    fio2_nv = 28 + 7 * resp + z(5)
    fio2 = np.where(vent > 0, fio2_v, fio2_nv)
    fio2 = np.clip(np.round(fio2 / 5.0) * 5.0, 21, 100)

    # renal / electrolytes
    rn = z(1.0)  # shared renal noise (BUN and creatinine co-vary)
    crea = np.clip(lognorm(rng, np.log(0.68) + 0.15 * male + 0.55 * renal + 0.75 * ckd + 1.6 * esrd + 0.15 * rn, 0.25), 0.2, 20)
    bun = np.clip(lognorm(rng, np.log(13.5) + 0.06 * a10 + 0.42 * renal + 0.6 * ckd + 1.0 * esrd + 0.55 * gib
                          + 0.1 * shock + 0.2 * chf + 0.15 * rn, 0.35), 2, 250)
    k = np.clip(4.2 + 0.25 * renal + 0.35 * esrd + 0.6 * dka + 0.12 * shock + 0.15 * (crea > 2)
                + lognorm(rng, np.log(0.25), 0.6) - 0.25 + z(0.35), 2.0, 9.0)
    na_low_tail = (rng.random(n) < 0.10 + 0.15 * cirrh + 0.05 * chf) * lognorm(rng, np.log(5), 0.6)
    na = np.clip(137.8 - 1.5 * dka - 1.5 * cirrh - na_low_tail + 2.0 * neu * (rng.random(n) < 0.15) * 4 + z(3.2), 105, 172)
    agap = 11.5 + 0.9 * (lact - 1.3) + 9.0 * dka + 1.5 * renal + z(2.0)
    cl = np.clip(na + 3.5 - bicar - agap + 1.5 * csurg + z(2.5), 75, 140)
    glu = np.clip(lognorm(rng, np.log(135) + 0.28 * diabetes + 0.07 * S + 0.12 * shock + 1.25 * dka
                          + 0.2 * csurg + 0.1 * neu, 0.27), 35, 1500)
    mg = np.clip(1.85 + 0.15 * renal + 0.25 * esrd - 0.15 * cirrh + 0.3 * csurg + z(0.26), 0.6, 5.0)
    phos = np.clip(lognorm(rng, np.log(3.2) + 0.25 * renal + 0.55 * esrd + 0.12 * shock + 0.35 * dka
                           + 0.2 * arrest, 0.27), 0.5, 20)
    alb = np.clip(3.4 - 0.22 * infl - 0.5 * cirrh - 0.25 * liver - 0.1 * S - 0.25 * cancer - 0.15 * bleed
                  + 0.1 * csurg + z(0.42), 1.0, 5.3)
    ca = np.clip(8.6 + 0.65 * (alb - 3.4) - 0.6 * pancreat - 0.25 * renal + z(0.45), 4.0, 14.0)
    cai = np.clip(1.13 + 0.05 * (ca - 8.6) - 0.035 * shock - 0.04 * csurg - 0.03 * bleed + z(0.055), 0.5, 1.6)

    # hematology
    mcv = np.clip(90.0 + 4.5 * cirrh + 0.75 * a10 + z(5.0), 60, 125)
    mchc = np.clip(33.2 - 0.04 * (mcv - 90) + z(1.0), 26, 38)
    mch = np.clip(mcv * mchc / 100.0 + z(0.35), 17, 42)
    hgb = np.clip(10.8 + 0.9 * male - 1.4 * bleed - 0.9 * ckd - 0.8 * esrd - 1.5 * csurg - 0.25 * S
                  - 0.6 * cancer - 0.5 * cirrh + 0.6 * dka + 0.8 * resp_g * copd + z(1.5), 3.0, 20.0)
    plt = np.clip(lognorm(rng, np.log(205) - 0.32 * coag - 0.6 * cirrh - 0.55 * csurg - 0.15 * bleed
                          + 0.06 * infl, 0.42), 2, 1200)
    leukopenic = sep * (rng.random(n) < 0.07) + cancer * (rng.random(n) < 0.05)
    wbc = lognorm(rng, np.log(9.5) + 0.28 * infl + 0.08 * S + 0.3 * csurg + 0.25 * dka + 0.25 * arrest, 0.4)
    wbc = np.where(leukopenic > 0, lognorm(rng, np.log(2.0) + np.zeros(n), 0.6), wbc)
    wbc = np.clip(wbc, 0.1, 150)
    neut = np.clip(77.0 + 4.5 * infl + 1.0 * S + 4 * csurg + z(7.0) - 15 * (leukopenic > 0) * rng.random(n), 15, 98)
    lymph = np.clip(lognorm(rng, np.log(8.5) - 0.22 * infl - 0.1 * S - 0.25 * csurg, 0.5), 0.3, 70)
    lymph = np.minimum(lymph, np.maximum(99.5 - neut, 0.3))
    bands_any = rng.random(n) < sigmoid(-0.9 + 0.7 * infl + 0.2 * S)
    bnd = np.where(bands_any, np.clip(lognorm(rng, np.log(5) + 0.35 * infl, 0.75), 1, 60), 0.0)
    bnd = np.minimum(bnd, np.maximum(100 - neut - lymph, 0))

    # coagulation
    inr = np.clip(lognorm(rng, np.log(1.2) + 0.2 * coag + 0.35 * cirrh + 0.25 * liver + 0.55 * anticoag
                          + 0.1 * csurg, 0.12), 0.8, 15)
    hep = (rng.random(n) < (0.18 + 0.5 * csurg + 0.25 * acs + 0.15 * arrest)).astype(float)
    ptt = np.clip(lognorm(rng, np.log(30) + 0.12 * coag + 0.12 * cirrh + 0.45 * hep * rng.random(n) + 0.1 * csurg, 0.14), 18, 150)
    fgn = np.clip(lognorm(rng, np.log(360) + 0.18 * infl - 0.22 * coag - 0.3 * csurg - 0.2 * bleed
                          - 0.25 * cirrh, 0.32), 30, 1200)

    # liver
    bili = np.clip(lognorm(rng, np.log(0.65) + 0.65 * liver + 0.7 * cirrh + 0.12 * shock + 0.15 * csurg, 0.45), 0.1, 50)
    dfrac = np.clip(sigmoid(-0.7 + 0.45 * liver + 0.3 * cirrh + z(0.5)), 0.08, 0.9)
    bili_dir = np.clip(bili * dfrac, 0.1, 40)
    ast = np.clip(lognorm(rng, np.log(24) + 0.55 * liver + 0.35 * shock ** 1.3 + 1.0 * arrest + 0.8 * csurg
                          + 0.4 * trauma + 0.3 * pancreat + 0.3 * cirrh + 0.6 * myo * acs, 0.6), 6, 15000)
    alt = np.clip(ast * np.exp(-0.15 - 0.35 * cirrh - 0.4 * csurg + z(0.35)), 4, 12000)
    alp = np.clip(lognorm(rng, np.log(82) + 0.35 * cirrh + 0.25 * liver + 0.25 * cancer - 0.2 * csurg + 0.06 * a10, 0.4), 15, 2500)

    # muscle / heart / inflammation
    ck = np.clip(lognorm(rng, np.log(140) + 1.0 * trauma + 1.0 * arrest + 1.4 * csurg + 0.8 * overdose
                         + 0.5 * surg + 0.4 * acs * myo + 0.15 * shock - 0.15 * (age > 75), 0.95), 8, 100000)
    ckmb = np.clip(lognorm(rng, np.log(2.8) + 1.0 * myo + 1.9 * csurg + 0.25 * renal + 0.3 * trauma, 0.75), 0.3, 600)
    tnt = np.clip(lognorm(rng, np.log(0.015) + 1.3 * myo + 0.45 * renal + 0.7 * ckd + 0.3 * shock + 0.25 * S
                          + 2.4 * csurg + 0.4 * sep, 0.9), 0.01, 25)
    crp = np.clip(lognorm(rng, np.log(35) + 0.9 * infl + 0.1 * S, 0.8), 0.3, 500)
    methb = np.clip(lognorm(rng, np.log(0.75) + 0.1 * sep, 0.38), 0.1, 25)

    # vitals
    hr = np.clip(93 + 9 * infl + 6 * shock + 2.5 * S + 6 * resp_g + 4 * csurg - 6 * (cmed * (1 - arrest)) + z(15), 35, 230)
    sbp = np.clip(99 - 11 * shock - 2 * S + 12 * ich + 6 * neu + z(13), 30, 210)
    dbp = np.clip(7 + 0.43 * sbp - 2 * shock + z(6.5), 12, 140)
    mapv = np.clip((sbp + 2 * dbp) / 3.0 - 2 + z(3.5), 18, 160)
    mapv = np.minimum(np.maximum(mapv, dbp + 1), sbp - 1)
    rr = np.clip(23.5 + 3.5 * resp + 1.8 * infl + 2.5 * dka + 1.0 * S - 1.5 * vent + z(5), 8, 60)
    temp = np.clip(37.25 + 0.55 * infl + 0.25 * sep - 0.3 * arrest + 0.2 * ich + z(0.5), 33.0, 42.0)
    urine = lognorm(rng, np.log(2350) - 0.45 * renal - 0.3 * shock + 0.25 * csurg - 0.15 * ckd + 0.2 * dka, 0.45)
    urine = np.where(esrd > 0, urine * np.exp(-2.0 + z(0.8)), urine)
    urine = np.clip(urine, 0, 9000)

    # ------------------------------------------------------------------ 4. outcome
    lp = (OUTCOME_INTERCEPT
          + 0.035 * (age - 63)
          + 0.45 * S
          + 0.35 * shock + 0.25 * resp + 0.2 * renal + 0.25 * liver + 0.25 * coag + 0.55 * neuro
          + 0.3 * vent
          + 0.45 * np.log(lact / 1.3)
          + 3.0 * np.maximum(7.35 - ph, 0)   # acidaemia adds risk
          + 0.35 * np.log(bun / 18)
          + 0.25 * np.log(bili / 0.7)
          - 0.15 * (alb - 3.3)
          - 0.004 * (plt - 200) * (plt < 200)
          + 0.6 * cancer + 0.45 * cirrh + 0.15 * chf
          - 1.8 * csurg - 1.6 * dka - 1.1 * overdose - 0.3 * trauma
          + 0.6 * arrest + 0.5 * ich + 0.3 * liverfail
          - 0.5 * cmed * (1 - arrest) - 0.4 * gib)
    death = (rng.random(n) < sigmoid(lp)).astype(int)

    # ------------------------------------------------------------------ 5. test ordering
    ro = rng_o
    R = lambda: ro.random(n)
    sick = S + 0.5 * shock  # perceived acuity driving intensity of testing

    def take(p):
        return R() < np.clip(p, 0, 1)

    vals = {
        "age": age, "male": male, "height": height, "weight": weight, "alb_min": alb,
        "alp_max": alp, "alt_max": alt, "ast_max": ast, "be_min": be, "bicar_min": bicar,
        "bili_max": bili, "bili_dir_max": bili_dir, "bnd_max": bnd, "bun_max": bun,
        "ca_min": ca, "cai_min": cai, "ck_max": ck, "ckmb_max": ckmb, "cl_max": cl,
        "crea_max": crea, "crp_max": crp, "fgn_min": fgn, "glu_max": glu, "hgb_min": hgb,
        "inr_max": inr, "k_max": k, "lact_max": lact, "lymph_min": lymph, "mch_mean": mch,
        "mchc_mean": mchc, "mcv_mean": mcv, "methb_max": methb, "mg_min": mg, "na_min": na,
        "neut_max": neut, "pco2_max": pco2, "ph_min": ph, "phos_max": phos, "plt_min": plt,
        "po2_min": po2, "ptt_max": ptt, "tnt_max": tnt, "wbc_max": wbc, "hr_max": hr,
        "sbp_min": sbp, "dbp_min": dbp, "map_min": mapv, "resp_max": rr, "temp_max": temp,
        "o2sat_min": o2sat, "fio2_max": fio2, "urine_24h": urine, "outcome": death,
    }
    meas = {c: np.ones(n, bool) for c in COLUMNS}

    # anthropometry: height often not charted, weight almost always (dosing)
    meas["height"] = take(0.66 + 0.15 * csurg - 0.1 * (vent * (1 - csurg)))
    meas["weight"] = take(0.95 + 0.04 * csurg)

    # basic metabolic panel (drawn together, nearly universal)
    bmp = take(0.985)
    for c in ["na_min", "k_max", "cl_max", "bicar_min", "bun_max", "crea_max", "glu_max"]:
        meas[c] = bmp & take(0.996)
    meas["ca_min"] = bmp & take(0.90 + 0.04 * sigmoid(sick))
    # Mg / phosphate: daily electrolyte add-ons, usually ordered together
    lytes = take(0.90 + 0.06 * sigmoid(sick) + 0.04 * csurg)
    meas["mg_min"] = lytes & take(0.98)
    meas["phos_max"] = lytes & take(0.86 + 0.06 * (renal > 1) + 0.05 * dka)

    # complete blood count
    cbc = take(0.988)
    for c in ["hgb_min", "plt_min", "wbc_max"]:
        meas[c] = cbc & take(0.997)
    idx = cbc & take(0.985)
    for c in ["mch_mean", "mchc_mean", "mcv_mean"]:
        meas[c] = idx
    # differential: on infection suspicion / sicker patients; bands only if manual diff
    diff = cbc & take(sigmoid(-0.2 + 0.7 * infl + 0.25 * sick + 0.8 * sep + 0.3 * resp_g - 0.6 * csurg))
    meas["neut_max"] = diff
    meas["lymph_min"] = diff & take(0.99)
    manual = diff & take(sigmoid(-1.7 + 0.5 * infl + 0.3 * sick + 0.5 * sep))
    meas["bnd_max"] = manual

    # coagulation panel
    coagp = take(sigmoid(0.7 + 0.45 * sick + 0.7 * coag + 2.5 * csurg + 1.0 * surg + 1.2 * gi
                         + 0.9 * cmed + 0.8 * anticoag + 0.5 * neu))
    meas["inr_max"] = coagp & take(0.995)
    meas["ptt_max"] = coagp & take(0.93 + 0.05 * hep)
    meas["fgn_min"] = take(sigmoid(-2.6 + 2.6 * csurg + 0.9 * bleed + 0.8 * coag + 0.9 * cirrh
                                   + 0.9 * trauma + 0.6 * ich + 0.2 * sick))

    # liver panel (hepatic function panel drawn together)
    lft = take(sigmoid(-0.5 + 0.45 * sick + 0.9 * liver + 0.9 * sep + 2.2 * gi + 0.5 * resp_g
                       - 0.9 * csurg - 0.7 * neu + 0.6 * overdose + 0.3 * cmed))
    for c in ["alt_max", "ast_max", "alp_max", "bili_max"]:
        meas[c] = lft & take(0.985)
    meas["alb_min"] = (lft & take(0.62 + 0.1 * gi)) | take(0.06)
    meas["bili_dir_max"] = lft & meas["bili_max"] & take(sigmoid(-2.0 + 0.9 * liver + 1.0 * gi + 0.5 * cirrh))

    # arterial blood gas (ventilated, shocked, cardiac surgery, DKA)
    abg = take(sigmoid(-0.6 + 3.0 * vent + 0.9 * resp + 0.7 * shock + 2.0 * csurg + 1.5 * dka
                       + 0.8 * arrest + 0.3 * sick))
    for c in ["ph_min", "pco2_max", "po2_min"]:
        meas[c] = abg & take(0.995)
    meas["be_min"] = abg & take(0.95)
    meas["cai_min"] = (abg & take(0.78 + 0.15 * csurg)) | take(0.06)
    meas["methb_max"] = abg & take(0.30 + 0.3 * csurg)   # only on co-oximetry gases
    meas["lact_max"] = take(sigmoid(-0.6 + 1.1 * shock + 1.0 * sep + 1.6 * abg + 0.35 * sick
                                    + 1.5 * arrest + 1.0 * dka + 0.5 * trauma))

    # cardiac markers: troponin on chest-pain / ECG suspicion, CK +/- CK-MB on rhabdo or cardiac suspicion
    meas["tnt_max"] = take(sigmoid(-1.5 + 2.8 * cmed + 0.9 * myo + 0.3 * sick + 0.6 * neu + 0.4 * sep
                                   + 0.5 * resp_g + 0.6 * csurg))
    ckp = take(sigmoid(-2.0 + 1.6 * trauma + 1.5 * arrest + 1.3 * cmed + 1.6 * overdose + 1.2 * csurg
                       + 0.3 * sick + 0.3 * neu))
    meas["ck_max"] = ckp
    meas["ckmb_max"] = ckp & take(0.25 + 0.5 * cmed + 0.45 * csurg + 0.2 * myo)
    # CRP: uncommon in US ICUs, ordered on specific suspicion
    meas["crp_max"] = take(sigmoid(-3.4 + 0.7 * infl + 0.6 * sep + 0.8 * pancreat))

    # vitals / nursing charting
    meas["hr_max"] = take(0.998)
    bp = take(0.996)
    meas["sbp_min"] = bp
    meas["dbp_min"] = bp
    meas["map_min"] = bp & take(0.99)
    meas["resp_max"] = take(0.995)
    meas["temp_max"] = take(0.985)
    meas["o2sat_min"] = take(0.995)
    meas["fio2_max"] = take(sigmoid(-0.6 + 3.5 * vent + 1.0 * resp))
    meas["urine_24h"] = take(0.96 - 0.25 * esrd * (urine < 300))

    for c in ["age", "male", "outcome"]:
        meas[c][:] = True

    aux = {"group": g, "vent": vent, "S": S}
    return vals, meas, aux


def fmt(x, d):
    if d == 0:
        return str(int(round(float(x))))
    return f"{float(x):.{d}f}"


def write_csv(path, vals, meas, n):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        cols = [(vals[c], meas[c], DEC[c]) for c in COLUMNS]
        for i in range(n):
            w.writerow([fmt(v[i], d) if m[i] else "" for v, m, d in cols])


def main(argv):
    if len(argv) != 3:
        print("usage: python simulador.py N output.csv")
        return 2
    n = int(argv[1])
    out = argv[2]
    vals, meas, _ = simulate(n)
    write_csv(out, vals, meas, n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
