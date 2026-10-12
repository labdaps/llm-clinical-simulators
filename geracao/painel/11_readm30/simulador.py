#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Knowledge-only simulator: adult ICU patients discharged alive, outcome = 30-day
readmission to the same hospital. No patient data was used; every number below is a
prior taken from clinical knowledge (ICU case mix, pathophysiology, ordering practice).

Usage:  python simulador.py 20000 saida.csv [seed]

Generative structure
  1. latents : admission category -> age/sex -> chronic comorbidities -> chronic burden
               -> acute severity -> organ dysfunctions / subtypes
  2. labs    : most-abnormal value in the -6h..+24h window, conditional on the latents
  3. outcome : logistic function of chronic state (dominant), category, labs, severity
  4. ordering: separate random stream; panel-level measurement indicators
"""
import csv
import sys
import numpy as np

SEED = 20261011

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

# admission categories (first ICU stay, tertiary academic centre, survivors to discharge)
CATS = ["cardiac_surgery", "cardiac_medical", "sepsis_infection", "respiratory",
        "neuro", "gi_hepatic", "trauma", "metabolic_tox", "other_surgical"]
P_CAT = np.array([0.15, 0.14, 0.14, 0.10, 0.13, 0.09, 0.08, 0.07, 0.10])
AGE_MU = np.array([67, 69, 66, 66, 62, 59, 47, 43, 64], float)
AGE_SD = np.array([11, 14, 16, 15, 17, 15, 20, 15, 15], float)
P_MALE = np.array([0.68, 0.60, 0.53, 0.52, 0.53, 0.60, 0.68, 0.55, 0.55])
SEV_MU = np.array([-0.30, 0.00, 0.55, 0.30, -0.10, 0.25, -0.05, 0.05, -0.15])
# category offset on the readmission logit
CAT_READM = np.array([-0.25, 0.10, 0.15, 0.15, -0.35, 0.30, -0.60, -0.10, 0.05])


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # clinical state + labs + outcome
    rng_ord = np.random.default_rng(seed + 7919)  # test-ordering model only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    def ln(sd):
        return np.exp(rng.normal(0.0, sd, n))

    # ---------------- 1. latents ----------------
    cat = rng.choice(len(CATS), size=n, p=P_CAT)
    is_ = [(cat == k).astype(float) for k in range(len(CATS))]
    csurg, cmed, seps, resp, neuro, gi, trauma, mtox, osurg = is_

    age = rng.normal(AGE_MU[cat], AGE_SD[cat])
    # second mode of young trauma / overdose patients
    young = (rng.random(n) < 0.35) & ((trauma + mtox) > 0)
    age = np.where(young, rng.normal(29, 8, n), age)
    age = np.clip(np.round(age), 18, 95)
    male = bern(P_MALE[cat])
    a = (age - 65.0) / 15.0

    # chronic comorbidities
    dm = bern(sig(-1.05 + 0.35 * a - 0.10 * a ** 2 + 0.35 * csurg + 0.25 * cmed + 0.9 * mtox * (age < 45)))
    hf = bern(sig(-2.1 + 0.70 * a + 1.3 * cmed + 0.5 * csurg + 0.4 * resp + 0.3 * dm))
    ckd = bern(sig(-2.2 + 0.70 * a + 0.7 * dm + 0.7 * hf + 0.2 * seps))
    esrd = ckd * bern(0.17)
    cirr = bern(sig(-3.6 + 2.6 * gi + 0.6 * seps + 0.5 * mtox + 0.25 * male - 0.25 * a ** 2 - 1.5 * csurg))
    cancer = bern(sig(-2.5 + 0.35 * a + 1.3 * osurg + 0.6 * seps + 0.4 * resp - 0.8 * trauma - 1.0 * csurg))
    heme = cancer * bern(0.18)            # haematological malignancy / marrow suppression
    copd = bern(sig(-2.3 + 0.45 * a + 1.5 * resp + 0.3 * cmed))
    warf = bern(sig(-3.3 + 0.8 * a + 1.0 * hf + 0.5 * cmed - 0.8 * trauma * (age < 50)))
    etoh = bern(sig(-2.6 + 1.6 * cirr + 1.2 * mtox + 0.7 * trauma + 0.5 * male - 0.4 * a))

    # chronic burden / frailty (malnutrition, inflammation, dependence)
    frail = (rng.normal(0, 1, n) + 0.35 * a + 0.5 * ckd + 0.5 * esrd + 0.7 * cirr + 0.7 * cancer
             + 0.4 * hf + 0.3 * copd + 0.2 * dm - 0.4 * csurg - 0.3 * trauma)

    # acute severity (survivors only -> upper tail trimmed)
    sev = rng.normal(SEV_MU[cat], 0.9) + 0.15 * frail
    sev = np.minimum(sev, 2.6 + 0.3 * rng.random(n))
    sp = np.maximum(sev, 0.0)             # positive part: where organ failure starts

    # subtypes / organ dysfunctions
    infl = 0.9 * seps + 0.5 * resp + 0.35 * csurg + 0.3 * trauma + 0.3 * osurg + 0.3 * gi + 0.35 * sp \
        + rng.normal(0, 0.5, n)                                   # systemic inflammation
    shock = bern(sig(-2.9 + 1.25 * sev + 0.8 * seps + 0.4 * csurg + 0.4 * gi * 1.0))
    bleed = bern(sig(-3.0 + 2.3 * gi * (1 - 0.35) + 1.2 * trauma + 0.7 * csurg + 0.5 * osurg + 0.4 * warf + 0.3 * sev))
    pancr = bern(0.14 * gi + 0.006)                               # acute pancreatitis
    dka = mtox * bern(0.30 * dm + 0.03) * (1 - pancr)             # DKA / HHS
    overdose = mtox * (1 - dka) * bern(0.45)
    apap = overdose * bern(0.15)                                  # hepatotoxic ingestion
    aki = bern(sig(-2.5 + 0.9 * sev + 0.9 * shock + 0.7 * ckd + 0.5 * seps + 0.5 * cirr + 0.4 * hf
                   + 0.3 * csurg + 0.5 * dka)) * (1 - esrd)
    hypoxic_liver = bern(sig(-4.6 + 1.6 * shock + 0.9 * hf * cmed + 0.6 * sev))
    alc_hep = cirr * etoh * bern(0.25)
    biliary = bern(0.05 * gi + 0.35 * pancr + 0.015 * seps)       # cholangitis / obstruction
    hemolysis = bern(0.012 + 0.04 * heme + 0.03 * csurg)
    rhabdo = bern(0.01 + 0.07 * trauma + 0.08 * overdose)

    # shared lab noise factors (haemoconcentration/dilution, catabolism)
    f_vol = rng.normal(0, 1, n)       # + = dehydrated / concentrated
    f_dil = 0.5 * csurg + 0.4 * bleed + 0.35 * shock + 0.25 * seps + 0.2 * osurg  # resuscitation

    # ---------------- 2. labs ----------------
    # --- CBC
    wbc = 9.2 * np.exp(0.33 * infl + 0.10 * dka + 0.10 * pancr + 0.08 * bleed) * ln(0.33)
    neutropenic = heme * bern(0.35) + (1 - heme) * cancer * bern(0.06)
    wbc = np.where(neutropenic > 0, rng.gamma(1.5, 0.9, n) + 0.1, wbc)
    blast = heme * (1 - np.minimum(neutropenic, 1)) * bern(0.15)
    wbc = np.where(blast > 0, wbc * np.exp(rng.gamma(2.0, 0.6, n)), wbc)
    wbc = np.where(cirr > 0, wbc * 0.85, wbc)
    wbc = np.clip(wbc, 0.1, 400)

    hct = (34.8 + 2.6 * male - 0.9 * np.maximum(a, -1) + 1.3 * f_vol + rng.normal(0, 3.6, n)
           - 3.3 * ckd - 2.5 * esrd - 4.0 * cirr - 3.5 * cancer - 3.0 * heme - 1.3 * hf
           - 1.2 * np.maximum(frail, 0) - 7.0 * bleed * rng.gamma(2.0, 0.5, n) - 5.5 * f_dil
           - 1.0 * sp + 2.5 * copd * resp + 3.0 * dka)
    hct = np.clip(hct, 12, 58)

    plt = 218 * np.exp(0.10 * infl * (1 - shock) - 0.30 * shock - 0.22 * f_dil - 0.12 * sp
                       - 0.75 * cirr - 0.15 * etoh - 0.10 * a * 0.5 + 0.12 * cancer * (1 - heme)) * ln(0.36)
    plt = np.where(heme > 0, plt * np.exp(-rng.gamma(2.0, 0.55, n)), plt)
    plt = np.clip(plt, 3, 1200)

    # --- renal / chemistry
    gfr_hit = (0.55 * ckd * rng.gamma(2.0, 0.5, n) + 0.60 * aki * rng.gamma(2.0, 0.5, n))
    creat = (0.80 + 0.14 * male - 0.05 * (frail > 1.2)) * np.exp(gfr_hit + 0.06 * a + 0.05 * f_vol
                                                                 + 0.20 * rhabdo) * ln(0.20)
    creat = np.where(esrd > 0, rng.gamma(9.0, 0.72, n) + 1.5, creat)
    creat = np.clip(creat, 0.2, 22)
    # BUN: follows creatinine plus pre-renal / catabolic / GI-blood-load excess
    bun = 15.5 * (creat / 0.9) ** 0.80 * np.exp(0.14 * a + 0.16 * f_vol + 0.30 * hf * cmed
                                                + 0.35 * bleed * gi + 0.12 * sp + 0.10 * infl * 0.5
                                                - 0.25 * cirr * (1 - aki) - 0.10 * (frail > 1.2)) * ln(0.30)
    bun = np.where(esrd > 0, rng.gamma(6.0, 9.0, n) + 12, bun)
    bun = np.clip(bun, 2, 260)
    uremia = np.log(np.maximum(creat, 1.0))                 # 0 when normal

    glu = 128 * np.exp(0.30 * dm + 0.11 * sp + 0.10 * infl * 0.6 + 0.12 * csurg + 0.10 * pancr) * ln(0.24)
    glu = np.where(dm > 0, glu * np.exp(rng.gamma(1.2, 0.18, n)), glu)
    glu = np.where(dka > 0, rng.gamma(4.5, 115, n) + 250, glu)
    glu = np.clip(glu, 45, 1600)

    alb = (3.55 - 0.33 * np.maximum(frail, -1) - 0.38 * infl - 0.55 * cirr - 0.20 * cancer
           - 0.30 * f_dil - 0.10 * a + 0.12 * f_vol - 0.15 * ckd + 0.35 * mtox * (1 - cirr)
           + 0.25 * cmed + rng.normal(0, 0.42, n))
    alb = np.clip(alb, 1.0, 5.3)

    # lactate (hypoperfusion, epinephrine/bypass, liver clearance, metformin/seizure/ethanol)
    lact = 1.45 * np.exp(0.22 * sp + 0.75 * shock * rng.gamma(2.0, 0.5, n) + 0.30 * csurg + 0.30 * cirr
                         + 0.25 * bleed + 0.30 * dka + 0.20 * overdose + 0.35 * hypoxic_liver
                         + 0.15 * etoh) * ln(0.40)
    lact = np.clip(lact, 0.4, 25)

    ketones = dka * rng.gamma(4.0, 3.2, n) + etoh * mtox * (1 - dka) * bern(0.2) * rng.gamma(2.0, 2.5, n)
    toxic_ag = overdose * bern(0.08) * rng.gamma(2.0, 5.0, n)       # salicylate / toxic alcohols
    ag = (12.8 + 0.85 * np.maximum(lact - 1.5, 0) + ketones + toxic_ag + 3.3 * uremia + 3.0 * esrd
          + 1.6 * (alb - 3.3) * 0.8 + 0.5 * f_vol + rng.normal(0, 2.1, n))
    ag = np.clip(ag, 3, 48)

    nonag_acid = 1.8 * f_dil + 1.2 * uremia + 0.8 * seps + 1.5 * (gi * bern(0.2))   # saline, RTA, diarrhoea
    co2_ret = copd * resp * rng.gamma(2.0, 2.6, n) + copd * (1 - resp) * rng.gamma(1.5, 1.0, n)
    contraction = 1.2 * hf * rng.random(n) * 2 + 2.0 * (gi * bern(0.12))            # diuretics, vomiting
    bic = (25.2 - 0.85 * np.maximum(ag - 13.5, 0) - nonag_acid + co2_ret + contraction
           - 0.6 * sp + rng.normal(0, 2.3, n))
    bic = np.clip(bic, 3, 48)

    na = (138.6 - 2.6 * cirr - 1.4 * hf - 0.9 * np.maximum(frail, 0) - 0.7 * infl * 0.6
          - 1.6 * np.maximum(glu - 200, 0) / 100.0 - 0.4 * a * (a > 0) + 0.9 * f_vol
          + 0.8 * neuro + 0.6 * csurg - 1.0 * cancer * 0.6 + rng.normal(0, 3.0, n))
    siadh = bern(0.025 + 0.03 * neuro + 0.03 * resp + 0.03 * cancer + 0.02 * (age > 75))
    na = na - siadh * rng.gamma(2.0, 4.0, n)
    na = np.clip(na, 104, 168)

    k = (4.25 + 0.42 * uremia + 0.55 * esrd + 0.035 * (24 - bic) + 0.30 * dka + 0.35 * rhabdo
         + 0.25 * csurg + 0.10 * sp + 0.12 * dm * ckd + 0.15 * hemolysis
         + rng.gamma(2.0, 0.17, n) - 0.34 + rng.normal(0, 0.38, n))
    k = np.clip(k, 2.4, 9.0)

    ca = (9.05 + 0.75 * (alb - 3.5) - 0.30 * f_dil - 0.22 * sp - 0.45 * uremia * 0.6 - 0.9 * pancr * bern(0.5)
          - 0.4 * rhabdo - 0.25 * shock + 0.12 * f_vol + rng.normal(0, 0.48, n))
    hyperca = cancer * bern(0.05) + bern(0.004)
    ca = ca + hyperca * rng.gamma(2.0, 1.2, n)
    ca = np.clip(ca, 4.5, 16.5)

    # --- liver panel
    hep = (0.55 * cirr * rng.random(n) * 2 + 0.9 * alc_hep + 0.45 * biliary * rng.gamma(2.0, 0.5, n)
           + 0.30 * etoh + 0.15 * sp + 0.25 * shock + 0.15 * hf * cmed + 0.25 * csurg * 0.5
           + 0.9 * rhabdo * rng.gamma(2.0, 0.5, n) + 0.25 * trauma)
    surge = hypoxic_liver * rng.gamma(2.2, 1.3, n) + apap * rng.gamma(2.5, 1.5, n)   # x10..x100
    ast = 27 * np.exp(hep + surge + 0.35 * cmed * bern(0.35) * rng.gamma(2.0, 0.6, n)) * ln(0.45)
    # ALT lags AST in alcohol, shock, muscle injury; mirrors it in hepatocellular injury
    alt = 23 * np.exp(0.55 * hep - 0.35 * alc_hep - 0.25 * etoh - 0.45 * rhabdo * 0.8
                      + 0.90 * surge + 0.2 * biliary - 0.10 * a) * ln(0.50)
    ast = np.clip(ast, 5, 25000)
    alt = np.clip(alt, 3, 18000)

    bili = 0.55 * np.exp(0.95 * cirr * rng.gamma(2.0, 0.5, n) + 1.1 * alc_hep + 1.0 * biliary * rng.gamma(2.0, 0.5, n)
                         + 0.25 * surge + 0.30 * shock + 0.15 * sp + 0.6 * hemolysis + 0.20 * hf * cmed
                         + 0.15 * csurg + 0.10 * seps + 0.08 * male) * ln(0.45)
    bili = np.clip(bili, 0.1, 45)

    synth = 0.30 * cirr * rng.gamma(2.0, 0.5, n) + 0.25 * alc_hep + 0.12 * surge + 0.10 * shock \
        + 0.07 * sp + 0.10 * f_dil + 0.05 * np.maximum(3.0 - alb, 0)
    inr = 1.08 * np.exp(synth) * ln(0.09)
    inr = np.where(warf > 0, inr * np.exp(rng.gamma(3.0, 0.27, n)) , inr)
    inr = np.clip(inr, 0.8, 15)

    ldh = 215 * np.exp(0.18 * sp + 0.20 * infl * 0.6 + 0.45 * surge + 0.9 * hemolysis * rng.gamma(2.0, 0.5, n)
                       + 0.8 * heme * rng.gamma(2.0, 0.5, n) + 0.25 * cancer + 0.7 * rhabdo
                       + 0.35 * cmed * bern(0.3) + 0.25 * resp + 0.2 * csurg) * ln(0.33)
    ldh = np.clip(ldh, 70, 20000)

    lip = 33 * np.exp(0.35 * uremia + 0.25 * etoh * bern(0.4) + 0.15 * sp + 0.3 * dka + 0.25 * biliary) * ln(0.60)
    lip = np.where(pancr > 0, lip * np.exp(rng.gamma(5.0, 0.6, n) + 1.0), lip)
    lip = np.clip(lip, 4, 12000)

    # ---------------- 3. outcome: 30-day readmission ----------------
    # Readmission among ICU survivors is driven by chronic disease burden far more than by
    # acute physiology; discriminative ability of any model here is modest by design.
    lin = (-2.98
           + CAT_READM[cat]
           + 0.33 * ckd + 0.45 * esrd + 0.50 * cirr + 0.33 * hf + 0.50 * cancer + 0.30 * heme
           + 0.15 * dm + 0.22 * copd + 0.15 * warf + 0.15 * etoh * mtox
           + 0.24 * frail
           + 0.07 * a - 0.10 * np.maximum(a - 1.2, 0)          # flattens in the very old
           + 0.06 * sev
           + 0.20 * np.maximum(3.5 - alb, 0)                   # hypoalbuminaemia
           + 0.020 * np.maximum(33.0 - hct, 0)                 # anaemia at admission
           + 0.025 * np.maximum(136.0 - na, 0)                 # hyponatraemia
           + 0.10 * np.log(bun / 16.0)                         # azotaemia beyond the CKD flag
           + 0.08 * np.log(np.maximum(bili, 0.6) / 0.6)
           - 0.20 * dka * (age < 40) * 0                        # (kept neutral: DKA recurs)
           + 0.25 * dka
           + rng.normal(0, 0.55, n))                           # unmeasured social / post-discharge factors
    y = (rng.random(n) < sig(lin)).astype(int)

    # ---------------- 4. test-ordering model (separate stream) ----------------
    def obern(p):
        return rng_ord.random(n) < np.clip(p, 0.0, 1.0)

    thorough = rng_ord.normal(0, 1, n)        # clinician/unit propensity to order broadly
    sick = sev + 0.8 * shock
    # stays with almost no bloodwork in the window (brief observation, late labs, transfers)
    nolabs = obern(0.008 + 0.01 * neuro + 0.008 * trauma)

    m_cbc = obern(0.992) & ~nolabs                              # CBC: one tube, three columns
    m_chem = obern(0.990) & ~nolabs                             # basic metabolic panel, seven columns
    m_hct_extra = obern(0.25 + 0.4 * bleed)                     # isolated serial Hct when CBC absent
    m_glu_extra = obern(0.5)                                    # lab glucose from another draw
    # Ca/Mg/Phos "extended lytes": routine in ICU order sets, less so in short neuro/obs stays
    m_ca = m_chem & obern(sig(2.0 + 0.5 * sick + 0.5 * thorough + 0.6 * csurg - 0.5 * neuro
                              - 0.4 * trauma + 0.8 * aki + 0.8 * pancr + 0.5 * esrd))
    # coagulation panel: peri-procedural, bleeding, liver disease, anticoagulation
    m_inr = ~nolabs & obern(sig(1.1 + 0.4 * sick + 0.4 * thorough + 1.6 * csurg + 1.2 * bleed + 1.5 * cirr
                                + 2.0 * warf + 0.8 * trauma + 0.7 * osurg + 0.5 * neuro + 0.5 * seps
                                + 0.6 * cmed - 0.4 * mtox))
    # lactate: ordered on suspicion of hypoperfusion/sepsis; rides on the blood gas after cardiac surgery
    m_lact = ~nolabs & obern(sig(-0.75 + 0.9 * sick + 0.3 * thorough + 1.4 * seps + 1.3 * csurg + 0.8 * gi
                                 + 0.7 * trauma + 0.6 * resp + 0.5 * osurg + 0.9 * dka + 0.4 * overdose
                                 - 0.5 * neuro - 0.2 * cmed + 0.8 * cirr))
    # hepatic panel (AST, ALT, bilirubin together): suspicion-driven
    m_lft = ~nolabs & obern(sig(-0.75 + 0.45 * sick + 0.6 * thorough + 1.5 * gi + 1.1 * seps + 1.2 * mtox
                                + 1.5 * cirr + 0.4 * resp + 0.3 * cmed - 0.7 * csurg - 0.3 * neuro
                                + 0.2 * trauma + 0.5 * cancer + 1.5 * pancr + 1.0 * hypoxic_liver
                                + 0.6 * etoh))
    m_bili = m_lft & obern(0.985)
    # albumin: usually an add-on to the hepatic panel; alone for nutrition/oedema/calcium correction
    m_alb = ~nolabs & np.where(m_lft, obern(sig(0.55 + 0.4 * thorough + 0.3 * sick + 0.8 * cirr + 0.3 * (frail > 1))),
                               obern(sig(-2.9 + 0.5 * thorough + 0.3 * sick + 0.4 * (frail > 1) + 0.5 * ckd)))
    # LDH: haemolysis, lymphoma/tumour lysis, PCP, unexplained illness; rarely routine
    m_ldh = ~nolabs & obern(sig(-3.1 + 0.9 * m_lft + 0.6 * thorough + 0.3 * sick + 1.4 * heme + 0.5 * cancer
                                + 1.3 * hemolysis + 0.5 * resp + 0.4 * seps + 0.6 * cmed * 0.5 + 0.5 * rhabdo
                                - 0.6 * csurg))
    # lipase: abdominal pain / suspected pancreatitis, usually alongside the hepatic panel
    m_lip = ~nolabs & obern(sig(-3.6 + 1.3 * m_lft + 0.4 * thorough + 1.5 * gi + 4.5 * pancr + 0.9 * dka
                                + 0.5 * etoh + 0.4 * seps + 0.2 * sick - 0.8 * csurg - 0.5 * neuro))

    meas = {
        "wbc_max": m_cbc, "platelets_min": m_cbc, "hematocrit_min": m_cbc | (~nolabs & m_hct_extra & ~m_cbc),
        "bun_max": m_chem, "creatinine_max": m_chem, "sodium_min": m_chem, "potassium_max": m_chem,
        "bicarbonate_min": m_chem, "aniongap_max": m_chem,
        "glucose_max": m_chem | (~nolabs & m_glu_extra & ~m_chem),
        "calcium_min": m_ca, "lactate_max": m_lact, "ast_max": m_lft, "alt_max": m_lft,
        "bilirubin_max": m_bili, "albumin_min": m_alb, "ldh_max": m_ldh, "inr_max": m_inr,
        "lipase_max": m_lip,
    }
    vals = {
        "wbc_max": (wbc, 1), "hematocrit_min": (hct, 1), "platelets_min": (plt, 0), "bun_max": (bun, 0),
        "creatinine_max": (creat, 1), "glucose_max": (glu, 0), "calcium_min": (ca, 1),
        "sodium_min": (na, 0), "potassium_max": (k, 1), "bicarbonate_min": (bic, 0),
        "aniongap_max": (ag, 0), "lactate_max": (lact, 1), "ast_max": (ast, 0), "alt_max": (alt, 0),
        "bilirubin_max": (bili, 1), "albumin_min": (alb, 1), "ldh_max": (ldh, 0), "inr_max": (inr, 1),
        "lipase_max": (lip, 0),
    }
    return age.astype(int), male.astype(int), vals, meas, y


def fmt(v, dec):
    return str(int(round(v))) if dec == 0 else f"{v:.{dec}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else SEED
    age, male, vals, meas, y = simulate(n, seed)
    labs = COLS[2:-1]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [str(age[i]), str(male[i])]
            for c in labs:
                v, dec = vals[c]
                row.append(fmt(v[i], dec) if meas[c][i] else "")
            row.append(str(y[i]))
            w.writerow(row)


if __name__ == "__main__":
    main()
