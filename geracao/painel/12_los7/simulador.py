#!/usr/bin/env python3
"""Knowledge-only simulator: adult ICU patients still in the ICU at 30 h,
first-24h most-abnormal labs, outcome = ICU length of stay > 7 days.

Usage: python simulador.py 20000 saida.csv

Structure (generative / causal):
  1. latents: admission group, severity, chronic state, organ dysfunctions
  2. labs conditional on the latents (log-normal / bounded normal, shared causes)
  3. outcome = Bernoulli(logistic(latents + a few lab residuals))
  4. test-ordering model on a SEPARATE random stream (panels go missing together)
No patient data of any kind is used.
"""
import sys
import numpy as np

SEED_PATIENT = 20261011
SEED_ORDER = 77120407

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

# admission groups ---------------------------------------------------------
G_CSURG, G_SEPSIS, G_RESP, G_CARD, G_NEURO, G_TRAUMA, G_GI, G_SURG, G_METAB = range(9)
#            csurg sepsis resp  card  neuro trauma GI    surg  metab
G_PROB = [0.14, 0.17, 0.13, 0.13, 0.13, 0.08, 0.09, 0.08, 0.05]
G_AGE_MU = [67, 66, 65, 70, 62, 48, 60, 64, 47]
G_AGE_SD = [11, 16, 15, 14, 17, 21, 15, 15, 17]
G_MALE = [0.70, 0.54, 0.52, 0.60, 0.52, 0.68, 0.60, 0.55, 0.52]
G_SEV = [-0.35, 0.45, 0.25, -0.10, -0.15, -0.05, 0.15, 0.05, -0.20]
G_VENT = [-1.0, 0.2, 1.5, -0.6, 0.5, 0.6, -0.4, 0.3, -0.6]
G_LOS = [-1.05, 0.15, 0.45, -0.45, 0.45, 0.50, -0.30, 0.05, -0.95]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return rng.random(np.shape(p)) < p


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)   # patient / physiology stream
    rng_o = np.random.default_rng(SEED_ORDER)   # test-ordering stream

    # ------------------------------------------------------------ 1. latents
    g = rng.choice(9, size=n, p=G_PROB)
    is_ = [g == k for k in range(9)]
    age = np.rint(np.clip(rng.normal(np.take(G_AGE_MU, g), np.take(G_AGE_SD, g)), 18, 97))
    male = bern(rng, np.take(G_MALE, g)).astype(int)
    age_z = (age - 63.0) / 16.0

    sev = rng.normal(np.take(G_SEV, g) + 0.12 * age_z, 1.0)   # acute severity

    # chronic state
    diabetes = bern(rng, sig(-1.1 + 0.35 * age_z + 0.5 * is_[G_CSURG] + 0.4 * is_[G_CARD]
                             + 1.2 * is_[G_METAB] - 0.6 * is_[G_TRAUMA]))
    ckd = bern(rng, sig(-2.3 + 0.6 * age_z + 0.6 * diabetes + 0.4 * is_[G_CARD]
                        + 0.6 * is_[G_METAB] - 0.8 * is_[G_TRAUMA]))
    esrd = ckd & bern(rng, np.full(n, 0.22))
    cirrhosis = bern(rng, sig(-3.6 + 2.6 * is_[G_GI] + 0.7 * is_[G_SEPSIS] - 0.3 * age_z
                              + 0.3 * male - 1.0 * is_[G_CSURG]))
    chf = bern(rng, sig(-2.0 + 0.6 * age_z + 1.6 * is_[G_CARD] + 0.5 * is_[G_CSURG] + 0.5 * ckd))
    warfarin = bern(rng, sig(-2.9 + 0.6 * age_z + 1.0 * chf + 0.5 * is_[G_CARD]))
    copd_co2 = bern(rng, sig(-3.0 + 2.0 * is_[G_RESP] + 0.3 * age_z))   # chronic CO2 retainer
    heme_malig = bern(rng, sig(-4.3 + 1.2 * is_[G_SEPSIS] + 0.6 * is_[G_RESP]))

    # acute syndromes / organ dysfunction
    inflam = bern(rng, sig(-1.2 + 0.5 * sev + 2.6 * is_[G_SEPSIS] + 1.3 * is_[G_RESP]
                           + 0.8 * is_[G_SURG] + 0.5 * is_[G_GI] + 0.4 * is_[G_TRAUMA]))
    shock = bern(rng, sig(-2.5 + 1.25 * sev + 1.1 * is_[G_SEPSIS] + 0.4 * is_[G_CSURG]
                          + 0.4 * is_[G_CARD] + 0.5 * is_[G_GI] + 0.3 * is_[G_TRAUMA]))
    vent = bern(rng, sig(-0.75 + 0.95 * sev + np.take(G_VENT, g) + 0.5 * shock))  # needs MV beyond day 1
    aki = bern(rng, sig(-1.9 + 0.75 * sev + 1.0 * shock + 0.6 * ckd + 0.4 * cirrhosis
                        + 0.3 * age_z + 0.4 * is_[G_SEPSIS] + 0.5 * is_[G_METAB]
                        - 0.5 * is_[G_NEURO])) & ~esrd
    bleed = bern(rng, sig(-3.0 + 2.6 * is_[G_GI] + 1.7 * is_[G_TRAUMA] + 1.1 * is_[G_CSURG]
                          + 1.0 * is_[G_SURG] + 0.3 * sev))
    pancreatitis = bern(rng, np.where(is_[G_GI], 0.15, 0.006))
    dka = bern(rng, np.where(is_[G_METAB], 0.34, 0.004) * np.where(diabetes, 1.0, 0.12))
    toxic = is_[G_METAB] & ~dka & bern(rng, np.full(n, 0.45))            # overdose / alcohol
    shock_liver = bern(rng, sig(-4.3 + 2.3 * shock + 0.6 * sev + 0.8 * chf * is_[G_CARD]
                                + 1.5 * (toxic & bern(rng, np.full(n, 0.2)))))
    mi = is_[G_CARD] & bern(rng, np.full(n, 0.45))
    rhabdo = bern(rng, sig(-4.2 + 1.8 * is_[G_TRAUMA] + 1.2 * toxic + 0.4 * sev))
    dic = bern(rng, sig(-5.0 + 1.5 * shock + 1.0 * inflam + 0.5 * sev + 1.0 * heme_malig))

    # ------------------------------------------------------------- 2. labs
    def ln(mu_log, sd):
        return np.exp(rng.normal(mu_log, sd, n))   # always one draw per patient

    # CBC
    wbc = ln(np.log(10.0) + 0.38 * inflam + 0.07 * sev + 0.20 * is_[G_CSURG] + 0.22 * is_[G_TRAUMA]
             + 0.12 * is_[G_SURG] + 0.25 * dka + 0.20 * pancreatitis - 0.15 * cirrhosis, 0.38)
    neutropenic = heme_malig & bern(rng, np.full(n, 0.45))
    wbc = np.where(neutropenic, wbc * ln(np.log(0.08), 0.9), wbc)
    wbc = np.where(heme_malig & ~neutropenic & bern(rng, np.full(n, 0.15)), wbc * ln(np.log(5), 0.7), wbc)
    wbc = np.clip(wbc, 0.1, 250)

    hct = rng.normal(33.5 + 2.2 * male - 1.6 * sev - 6.0 * bleed - 4.5 * is_[G_CSURG]
                     - 2.5 * ckd - 2.0 * esrd - 2.5 * cirrhosis - 3.5 * heme_malig
                     - 1.0 * inflam - 0.8 * age_z + 2.5 * copd_co2 + 3.0 * dka
                     + 2.0 * is_[G_NEURO] + 1.5 * is_[G_CARD], 4.8)
    hct = np.clip(hct, 11, 58)

    plt_ = ln(np.log(205) - 0.60 * cirrhosis - 0.10 * sev - 0.14 * shock - 0.28 * is_[G_CSURG]
              - 0.15 * bleed - 0.9 * dic - 0.9 * heme_malig - 0.05 * age_z
              + 0.10 * inflam * (sev < 0), 0.42)
    plt_ = np.clip(plt_, 3, 1100)

    # kidney
    creat_base = ln(np.log(0.80) + 0.16 * male + 0.05 * age_z, 0.22)
    creat = creat_base * np.where(ckd & ~esrd, ln(0.65, 0.40), 1.0) \
        * np.where(aki, 1.0 + ln(-0.1 + 0.20 * sev, 0.75), 1.0) \
        * np.where(rhabdo, ln(0.3, 0.4), 1.0)
    creat = np.where(esrd, ln(np.log(6.2), 0.38), creat)
    creat = np.clip(creat, 0.2, 20)
    bun_ratio = ln(np.log(17.0) + 0.14 * age_z + 0.30 * (bleed & is_[G_GI]) + 0.12 * sev
                   + 0.18 * chf + 0.15 * aki - 0.20 * cirrhosis - 0.75 * esrd
                   - 0.25 * ckd * ~esrd, 0.33)
    bun = np.clip(creat * bun_ratio, 2, 250)

    # glucose
    glu = ln(np.log(138) + 0.30 * diabetes + 0.07 * sev + 0.10 * is_[G_CSURG] + 0.06 * inflam
             + 0.08 * pancreatitis + 0.05 * is_[G_NEURO], 0.27)
    glu = np.where(dka, ln(np.log(520), 0.35), glu)
    glu = np.clip(glu, 45, 1600)

    # albumin drives total calcium and the anion gap
    alb = rng.normal(3.35 - 0.24 * sev - 0.55 * cirrhosis - 0.30 * inflam - 0.25 * is_[G_SURG]
                     - 0.15 * is_[G_CSURG] - 0.10 * age_z - 0.25 * heme_malig - 0.15 * pancreatitis
                     + 0.35 * is_[G_NEURO] + 0.30 * is_[G_METAB] + 0.20 * is_[G_CARD]
                     + 0.25 * is_[G_TRAUMA] - 0.25 * bleed, 0.48)
    alb = np.clip(alb, 1.0, 5.3)

    # perfusion / acid-base
    lact = ln(np.log(1.55) + 0.62 * shock + 0.20 * sev + 0.45 * shock_liver + 0.22 * cirrhosis
              + 0.28 * is_[G_CSURG] + 0.15 * is_[G_TRAUMA] + 0.25 * dka + 0.20 * toxic
              + 0.15 * bleed, 0.42)
    lact = np.clip(lact, 0.4, 28)
    ketones = np.where(dka, ln(np.log(11), 0.45), 0.0) + np.where(toxic, ln(np.log(1.5), 0.9), 0.0)
    uremic = 2.2 * aki * np.clip(np.log(creat / 1.5), 0, 2.5) + 2.5 * esrd
    ag = rng.normal(12.3 + 0.85 * (lact - 1.5) + ketones + uremic + 1.6 * (alb - 3.3)
                    + 0.3 * sev, 2.1)
    ag = np.clip(ag, 3, 48)
    bicarb = rng.normal(24.2 - 0.80 * (lact - 1.5) - 0.92 * ketones - 0.9 * uremic - 0.6 * sev
                        + 5.5 * copd_co2 + 1.2 * chf - 1.2 * is_[G_CSURG] * 0.5
                        - 1.0 * (inflam & ~copd_co2), 3.0)
    bicarb = np.clip(bicarb, 3, 48)

    ca = rng.normal(8.45 + 0.72 * (alb - 3.35) - 0.12 * sev - 0.75 * pancreatitis - 0.30 * aki
                    - 0.25 * bleed - 0.20 * inflam - 0.15 * is_[G_CSURG] - 0.45 * rhabdo
                    + 0.25 * esrd, 0.52)
    hyperca = bern(rng, np.where(heme_malig, 0.08, 0.006))
    ca = np.clip(np.where(hyperca, ca + ln(np.log(2.5), 0.4), ca), 4.0, 16)

    na = rng.normal(138.2 - 4.0 * cirrhosis - 1.8 * chf - 0.4 * sev - 2.0 * dka
                    - 0.9 * (glu > 300) - 1.2 * is_[G_RESP] * 0.5 - 0.6 * age_z
                    + 1.0 * is_[G_CSURG] + 0.5 * is_[G_TRAUMA], 3.9)
    na = np.where(bern(rng, sig(-3.9 + 0.6 * sev + 0.8 * is_[G_NEURO] + 0.4 * age_z)),
                  na + ln(np.log(8), 0.4), na)                          # dehydration / DI
    na = np.where(bern(rng, sig(-4.2 + 0.5 * age_z + 0.8 * is_[G_NEURO])),
                  na - ln(np.log(12), 0.35), na)                        # SIADH / thiazide
    na = np.clip(na, 102, 172)

    k = 4.25 + 0.42 * aki + 0.75 * esrd + 0.20 * (ckd & ~esrd) + 0.70 * dka + 0.10 * sev \
        + 0.50 * rhabdo + 0.35 * is_[G_CSURG] + 0.04 * (24 - bicarb) + 0.10 * shock \
        - 0.15 * is_[G_NEURO] + rng.normal(0, 0.42, n) + rng.exponential(0.14, n)
    k = np.clip(k, 2.4, 9.5)

    # liver / tissue injury (shared hepatocellular factor for AST and ALT)
    hep = rng.normal(0, 1, n)
    sl_mag = np.where(shock_liver, ln(np.log(18), 1.0), 1.0)
    ast = ln(np.log(30) + 0.42 * hep + 0.75 * cirrhosis + 0.14 * sev + 0.40 * is_[G_CSURG]
             + 0.55 * is_[G_TRAUMA] + 0.85 * mi + 1.7 * rhabdo + 0.35 * toxic + 0.20 * inflam
             + 0.35 * pancreatitis + 0.20 * shock, 0.36) * sl_mag
    alt = ln(np.log(24) + 0.50 * hep + 0.35 * cirrhosis + 0.10 * sev + 0.10 * is_[G_CSURG]
             + 0.40 * is_[G_TRAUMA] + 0.25 * mi + 0.8 * rhabdo + 0.20 * toxic + 0.12 * inflam
             + 0.40 * pancreatitis + 0.12 * shock - 0.12 * age_z, 0.38) * sl_mag ** 0.85
    ast = np.clip(ast, 5, 25000)
    alt = np.clip(alt, 3, 18000)
    bili = ln(np.log(0.55) + 1.35 * cirrhosis + 0.30 * inflam + 0.14 * sev + 0.55 * shock_liver
              + 0.45 * pancreatitis + 0.25 * is_[G_CSURG] + 0.20 * chf + 0.6 * dic
              + 0.15 * hep + 0.20 * bleed * is_[G_TRAUMA], 0.52)
    bili = np.clip(bili, 0.1, 55)
    ldh = ln(np.log(225) + 0.38 * np.log(ast / 30.0) + 0.14 * sev + 0.22 * is_[G_RESP] + 0.15 * inflam
             + 0.75 * heme_malig + 0.6 * dic + 0.25 * mi + 0.20 * is_[G_CSURG] + 0.30 * pancreatitis
             + 0.15 * shock, 0.33)
    ldh = np.clip(ldh, 70, 30000)
    inr = 0.9 + ln(np.log(0.24) + 0.95 * cirrhosis + 0.16 * sev + 0.9 * shock_liver + 0.30 * is_[G_CSURG]
                   + 0.25 * bleed + 0.9 * dic + 0.20 * inflam + 0.15 * shock + 0.5 * (2.8 - np.minimum(alb, 2.8)),
                   0.45)
    inr = np.where(warfarin, inr + ln(np.log(1.4), 0.55), inr)
    inr = np.clip(inr, 0.8, 18)
    lip = ln(np.log(30) + 0.35 * aki + 0.45 * esrd + 0.25 * dka + 0.15 * sev + 0.15 * cirrhosis, 0.65)
    lip = np.where(pancreatitis, ln(np.log(650), 0.95), lip)
    lip = np.clip(lip, 3, 12000)

    # ---------------------------------------------------------- 3. outcome
    # Long stay needs (a) something keeping the patient in the unit (ventilator,
    # ongoing organ support) and (b) survival past the first week: the most
    # extreme severity shortens the stay through early death / comfort care.
    excess = np.clip(sev - 1.6, 0, None)
    logit = (-2.87 + np.take(G_LOS, g) + 1.45 * vent + 0.42 * sev - 0.45 * excess ** 2
             + 0.38 * aki + 0.25 * shock + 0.40 * inflam + 0.65 * pancreatitis
             + 0.30 * (vent & inflam) + 0.25 * bleed * is_[G_TRAUMA]
             - 0.50 * dka - 0.35 * toxic + 0.20 * esrd * 0.5 + 0.15 * cirrhosis
             - 0.20 * shock_liver
             - 0.06 * age_z - 0.25 * np.clip(age_z - 1.4, 0, None)
             + 0.05 * male
             # lab residuals carrying information beyond the latents
             + 0.22 * (3.3 - alb) + 0.12 * np.log(np.clip(wbc, 1, None) / 10.0)
             - 0.10 * np.log(plt_ / 200.0) + 0.012 * (na - 138) * (na > 145)
             + rng.normal(0, 0.55, n))                     # unexplained heterogeneity
    y = bern(rng, sig(logit)).astype(int)

    # ---------------------------------------------- 4. test-ordering model
    u = rng_o.normal(0, 1, n)                 # clinician / unit propensity to order
    sv = np.clip(sev, -2.5, 3.0)

    def ordered(p):
        return rng_o.random(n) < p

    m = {}
    cbc = ordered(np.full(n, 0.988))
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        m[c] = cbc & ordered(np.full(n, 0.997))
    m["hematocrit_min"] |= ordered(np.full(n, 0.5)) & ~cbc      # spun Hct / blood gas Hct alone
    bmp = ordered(np.full(n, 0.990))
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        m[c] = bmp & ordered(np.full(n, 0.997))
    m["aniongap_max"] = m["sodium_min"] & m["bicarbonate_min"] & ordered(np.full(n, 0.995))
    # Ca/Mg/Phos add-on: near-routine in ICU, less so in the well; cardiac surgery follows ionized Ca
    m["calcium_min"] = bmp & ordered(sig(2.0 + 0.45 * sv + 0.4 * u - 0.7 * is_[G_CSURG]
                                         + 0.5 * aki + 0.8 * pancreatitis - 0.3 * is_[G_CARD]))
    # lactate: on suspicion of hypoperfusion; protocolised in sepsis and after cardiac surgery
    m["lactate_max"] = ordered(sig(-0.75 + 0.75 * sv + 1.3 * shock + 1.1 * is_[G_SEPSIS]
                                   + 1.5 * is_[G_CSURG] + 0.7 * vent + 0.6 * is_[G_TRAUMA]
                                   + 0.5 * is_[G_SURG] + 0.4 * is_[G_GI] + 0.9 * dka
                                   - 0.5 * is_[G_NEURO] - 0.4 * is_[G_CARD] + 0.5 * u))
    # hepatic panel: AST/ALT/bilirubin drawn together
    lft = ordered(sig(-0.75 + 0.40 * sv + 2.3 * is_[G_GI] + 0.9 * is_[G_SEPSIS] + 0.9 * is_[G_METAB]
                      + 0.3 * is_[G_RESP] + 0.3 * is_[G_SURG] + 0.2 * is_[G_CARD]
                      - 0.9 * is_[G_CSURG] - 0.6 * is_[G_NEURO] - 0.2 * is_[G_TRAUMA]
                      + 1.2 * cirrhosis + 0.6 * shock + 1.5 * pancreatitis + 0.7 * u))
    m["ast_max"] = lft & ordered(np.full(n, 0.995))
    m["alt_max"] = lft & ordered(np.full(n, 0.995))
    m["bilirubin_max"] = lft & ordered(np.full(n, 0.985))
    m["albumin_min"] = np.where(lft, ordered(sig(0.7 + 0.3 * sv + 0.5 * u + 0.6 * cirrhosis)),
                                ordered(sig(-3.0 + 0.3 * sv + 0.4 * u)))
    m["ldh_max"] = ordered(sig(-3.1 + 0.30 * sv + 1.3 * lft + 0.5 * is_[G_RESP] + 2.2 * heme_malig
                               + 0.5 * mi + 0.6 * pancreatitis + 0.5 * dic + 0.7 * u))
    # coagulation: routine pre/post procedure, bleeding, anticoagulation, liver disease
    m["inr_max"] = ordered(sig(1.05 + 0.40 * sv + 1.8 * is_[G_CSURG] + 1.0 * is_[G_GI]
                               + 0.8 * is_[G_SURG] + 0.8 * is_[G_TRAUMA] + 0.5 * is_[G_NEURO]
                               + 0.3 * is_[G_CARD] - 0.6 * is_[G_METAB] + 2.0 * warfarin
                               + 1.0 * bleed + 1.0 * cirrhosis + 0.5 * shock + 0.4 * u))
    # lipase: only on abdominal suspicion, usually alongside the hepatic panel
    m["lipase_max"] = ordered(sig(-3.9 + 1.6 * lft + 1.0 * is_[G_GI] + 3.5 * pancreatitis
                                  + 0.6 * dka + 0.5 * toxic + 0.3 * is_[G_SEPSIS]
                                  + 0.15 * sv + 0.6 * u))

    vals = {"wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt_, "bun_max": bun,
            "creatinine_max": creat, "glucose_max": glu, "calcium_min": ca, "sodium_min": na,
            "potassium_max": k, "bicarbonate_min": bicarb, "aniongap_max": ag,
            "lactate_max": lact, "ast_max": ast, "alt_max": alt, "bilirubin_max": bili,
            "albumin_min": alb, "ldh_max": ldh, "inr_max": inr, "lipase_max": lip}
    return age.astype(int), male, vals, m, y


def write_csv(path, n):
    age, male, vals, m, y = simulate(n)
    labs = COLS[2:-1]
    cols = []
    for c in labs:
        d = DECIMALS[c]
        v = np.round(vals[c], d)
        s = np.array([("%.*f" % (d, x)) for x in v], dtype=object)
        s[~np.asarray(m[c], dtype=bool)] = ""
        cols.append(s)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(",".join(COLS) + "\n")
        for i in range(n):
            f.write("%d,%d,%s,%d\n" % (age[i], male[i], ",".join(col[i] for col in cols), y[i]))


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(out, n_rows)
