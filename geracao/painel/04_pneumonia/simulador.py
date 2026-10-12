"""Knowledge-only simulator: adult ICU pneumonia cohort (still in ICU at 30 h).

Usage: python simulador.py 20000 saida.csv

Structure (generative / causal):
  1. latents: pneumonia subtype, chronic comorbid state, acute severity,
     organ dysfunctions (shock, AKI, hypoxic hepatitis, coagulopathy)
  2. labs (worst value in first 24 h) conditional on latents, log-normal where
     the biology is right-skewed, with shared noise terms for correlated labs
  3. outcome (hospital death) = logistic(latents + labs)
  4. test-ordering model on a SEPARATE random stream: panels go missing
     together, suspicion-driven tests depend on the latent state

No patient data were used; every number below is a textbook-level prior.
Only the standard library and numpy.
"""
import sys
import csv
import numpy as np

SEED_STATE = 20261011
SEED_ORDER = 77040411

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
           "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
           "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
           "inr_max", "lipase_max", "outcome"]

# decimals written per lab column
DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0}

OUTCOME_INTERCEPT = -3.15  # calibrated once so that hospital mortality is ~17-18 %


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_STATE)     # patient state, labs, outcome
    rng_ord = np.random.default_rng(SEED_ORDER)  # test ordering only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    def z():
        return rng.standard_normal(n)

    # ------------------------------------------------------------------ 1. latents
    # subtype: 0 community-acquired bacterial/unspecified, 1 healthcare-associated /
    # hospital-type (gram-negative, MRSA), 2 viral (influenza etc.),
    # 3 immunocompromised host (heme malignancy, transplant, HIV/PCP, chemo)
    subtype = rng.choice(4, size=n, p=[0.50, 0.24, 0.13, 0.13])
    cap, hcap, viral, immuno = [(subtype == k).astype(float) for k in range(4)]

    age_mu = np.array([67.0, 71.0, 61.0, 58.0])[subtype]
    age = np.clip(np.rint(age_mu + 16.0 * z()), 18, 95)
    # left tail: young patients do exist (influenza, substance use, immunosuppression)
    agec = (age - 65.0) / 10.0
    male = bern(0.56 + 0.02 * hcap)

    # chronic comorbid state
    frailty = 0.35 * agec + 0.6 * hcap + 0.3 * immuno + z()          # malnutrition / frailty
    ckd = bern(sig(-1.75 + 0.35 * agec + 0.3 * hcap))
    esrd = ckd * bern(0.20)
    cirrh = bern(sig(-2.9 - 0.15 * agec + 0.25 * male))
    alcohol = np.maximum(cirrh * bern(0.5), bern(sig(-2.6 - 0.2 * agec + 0.5 * male)))
    diab = bern(sig(-0.95 + 0.12 * agec - 0.02 * agec ** 2 + 0.4 * ckd))
    copd = bern(sig(-1.25 + 0.25 * agec - 0.5 * immuno))
    hypercap = copd * bern(0.40)                                      # chronic CO2 retainer
    chf = bern(sig(-1.4 + 0.45 * agec + 0.5 * ckd))
    malig = np.maximum(immuno * bern(0.60), bern(sig(-2.5 + 0.2 * agec)))
    hememalig = immuno * malig * bern(0.6)
    warfarin = bern(sig(-3.1 + 0.45 * agec + 0.9 * chf))
    steroid = np.maximum(immuno * bern(0.5), copd * bern(0.45))

    # acute severity and organ dysfunctions
    sev = z() + 0.15 * hcap + 0.25 * immuno + 0.10 * viral + 0.10 * agec * 0.5
    shock = bern(sig(-1.45 + 0.95 * sev + 0.4 * cirrh + 0.2 * hcap))
    aki = bern(sig(-1.55 + 0.65 * sev + 0.9 * shock + 0.6 * ckd + 0.15 * agec + 0.4 * cirrh)) * (1 - esrd)
    aki_sev = aki * np.exp(0.45 * z())                                # graded AKI
    hyp_hep = bern(sig(-4.6 + 0.5 * sev + 1.9 * shock + 0.6 * chf + 0.7 * cirrh))  # shock liver
    coag = bern(sig(-3.6 + 0.7 * sev + 1.5 * shock + 0.8 * hememalig + 0.8 * hyp_hep))  # DIC-like
    neutropenic = immuno * bern(0.14 + 0.25 * hememalig)
    pancreatitis = bern(0.012 + 0.03 * alcohol)
    abdo = np.maximum(pancreatitis, bern(0.08 + 0.05 * cirrh))        # abdominal complaint
    volume_depl = bern(sig(-1.4 + 0.3 * agec + 0.4 * hcap + 0.3 * sev))

    # shared noise terms that tie labs together
    e_renal, e_liver, e_inflam, e_acid = z(), z(), z(), z()

    # ------------------------------------------------------------------ 2. labs
    lab = {}

    # albumin first (drives calcium and anion gap)
    alb = (3.05 - 0.22 * sev - 0.22 * frailty - 0.55 * cirrh - 0.15 * malig - 0.12 * shock
           - 0.05 * agec + 0.45 * z())
    alb = np.clip(alb, 1.0, 5.0)
    lab["albumin_min"] = alb

    # WBC: leukocytosis with bacterial infection, steroids; lower in viral;
    # neutropenia in chemo patients; sepsis-related leukopenia in the sickest
    lw = (np.log(13.0) + 0.10 * cap + 0.12 * hcap - 0.30 * viral - 0.25 * immuno
          + 0.14 * sev + 0.15 * steroid + 0.20 * e_inflam + 0.42 * z())
    wbc = np.exp(lw)
    leukopenic = bern(sig(-4.0 + 0.8 * sev + 0.6 * shock + 0.6 * cirrh))
    wbc = np.where(leukopenic == 1, np.exp(np.log(2.6) + 0.4 * z()), wbc)
    wbc = np.where(neutropenic == 1, np.exp(np.log(0.7) + 0.9 * z()), wbc)
    cll = hememalig * bern(0.08)
    wbc = np.where(cll == 1, wbc * np.exp(1.2 + 0.6 * np.abs(z())), wbc)
    lab["wbc_max"] = np.clip(wbc, 0.1, 250.0)

    # hematocrit (min): anemia of chronic disease, CKD, malignancy, dilution with resuscitation
    hct = (32.5 + 1.5 * male - 1.3 * frailty - 3.0 * ckd - 2.5 * malig - 2.5 * hememalig
           - 2.5 * cirrh - 1.0 * sev - 1.5 * shock + 2.5 * hypercap + 1.5 * volume_depl
           - 0.4 * agec + 5.0 * z())
    lab["hematocrit_min"] = np.clip(hct, 12.0, 60.0)

    # platelets (min)
    lp = (np.log(205.0) + 0.10 * e_inflam - 0.07 * sev - 0.60 * cirrh - 0.75 * coag
          - 0.55 * hememalig - 0.35 * neutropenic - 0.12 * shock - 0.10 * viral
          - 0.03 * agec + 0.46 * z())
    lab["platelets_min"] = np.clip(np.exp(lp), 3.0, 1200.0)

    # renal pair: BUN and creatinine share e_renal
    lcr = (np.log(0.85) + 0.17 * male - 0.10 * frailty * 0.5 + 0.62 * ckd + 1.35 * esrd
           + 0.75 * aki_sev + 0.08 * sev + 0.08 * volume_depl + 0.22 * e_renal + 0.20 * z())
    creat = np.clip(np.exp(lcr), 0.2, 20.0)
    lbun = (np.log(18.0) + 0.10 * agec + 0.50 * ckd + 0.55 * esrd + 0.62 * aki_sev
            + 0.12 * sev + 0.22 * volume_depl + 0.18 * steroid + 0.10 * chf - 0.20 * cirrh * (1 - aki)
            + 0.24 * e_renal + 0.30 * z())
    bun = np.clip(np.exp(lbun), 2.0, 250.0)
    lab["creatinine_max"] = creat
    lab["bun_max"] = bun

    # glucose (max): stress hyperglycaemia, diabetes, steroids
    lg = (np.log(132.0) + 0.38 * diab + 0.10 * sev + 0.14 * steroid + 0.06 * shock
          + (0.26 + 0.14 * diab) * z())
    glu = np.exp(lg)
    dka_hhs = diab * bern(0.02)
    glu = np.where(dka_hhs == 1, glu * np.exp(0.7 + 0.3 * np.abs(z())), glu)
    lab["glucose_max"] = np.clip(glu, 45.0, 1500.0)

    # lactate (max)
    ll = (np.log(1.45) + 0.16 * sev + 0.55 * shock + 0.30 * cirrh + 0.65 * hyp_hep
          + 0.10 * (lg - np.log(132.0)) + 0.15 * e_acid + 0.42 * z())
    lact = np.clip(np.exp(ll), 0.4, 28.0)
    lab["lactate_max"] = lact

    # bicarbonate (min): metabolic acidosis (lactate, uraemia) vs chronic hypercapnia
    renal_acid = np.clip(np.log(creat / 1.0), 0.0, None)
    bic = (24.0 + 5.0 * hypercap * np.exp(0.3 * z()) + 1.0 * copd - 1.1 * np.clip(lact - 1.5, 0, 12)
           - 2.4 * renal_acid - 0.5 * sev - 1.2 * dka_hhs * 6.0 + 0.8 * chf
           - 1.2 * e_acid + 3.0 * z())
    bic = np.clip(bic, 4.0, 50.0)
    lab["bicarbonate_min"] = bic

    # anion gap (max): lactate, uraemia, ketoacids; lowered by hypoalbuminaemia
    ag = (13.0 + 0.95 * np.clip(lact - 1.5, 0, 14) + 2.6 * renal_acid + 9.0 * dka_hhs
          + 1.0 * (alb - 3.0) + 0.9 * e_acid + 0.3 * sev + 2.2 * z())
    lab["aniongap_max"] = np.clip(ag, 3.0, 50.0)

    # sodium (min): SIADH / CHF / cirrhosis hyponatraemia; dehydration hypernatraemia
    na = 138.0 - 1.0 * cirrh - 0.6 * chf - 0.012 * (lab["glucose_max"] - 130.0) + 3.6 * z()
    hypo = bern(sig(-2.0 + 0.5 * cirrh + 0.3 * chf + 0.3 * cap + 0.2 * agec))
    hyper = bern(sig(-3.1 + 0.9 * volume_depl + 0.5 * hcap + 0.3 * agec)) * (1 - hypo)
    na = na - hypo * rng.gamma(2.0, 3.0, n) + hyper * rng.gamma(2.0, 3.5, n)
    lab["sodium_min"] = np.clip(na, 105.0, 175.0)

    # potassium (max)
    k = (4.25 + 0.38 * renal_acid + 0.35 * esrd + 0.15 * aki - 0.035 * (bic - 24.0)
         + 0.10 * diab + 0.08 * sev + 0.45 * z() + 0.25 * np.clip(z(), 0, None))
    lab["potassium_max"] = np.clip(k, 2.4, 9.5)

    # calcium (min, total): tracks albumin; lower with sepsis, AKI; rare hypercalcaemia of malignancy
    ca = (8.35 + 0.62 * (alb - 3.0) - 0.14 * sev - 0.18 * shock - 0.20 * aki
          - 0.15 * pancreatitis * 4.0 + 0.10 * ckd * (1 - esrd) + 0.55 * z())
    hyperca = malig * bern(0.04)
    ca = ca + hyperca * rng.gamma(2.0, 0.9, n)
    lab["calcium_min"] = np.clip(ca, 4.5, 16.0)

    # liver panel: AST / ALT share e_liver; hypoxic hepatitis gives the long right tail
    hh_mult = hyp_hep * (2.3 + 1.1 * np.abs(z()))                    # log-multiplier
    last = (np.log(34.0) + 0.50 * cirrh + 0.35 * alcohol + 0.12 * sev + 0.22 * shock
            + 0.20 * viral + hh_mult + 0.15 * pancreatitis + 0.42 * e_liver + 0.38 * z())
    lalt = (np.log(25.0) + 0.15 * cirrh + 0.05 * alcohol + 0.08 * sev + 0.15 * shock
            + 0.18 * viral + 0.85 * hh_mult - 0.08 * agec + 0.45 * e_liver + 0.40 * z())
    lab["ast_max"] = np.clip(np.exp(last), 5.0, 25000.0)
    lab["alt_max"] = np.clip(np.exp(lalt), 3.0, 15000.0)

    lbil = (np.log(0.60) + 1.15 * cirrh + 0.14 * sev + 0.20 * shock + 0.75 * hyp_hep
            + 0.35 * coag + 0.20 * chf * 0.5 + 0.18 * e_liver + 0.48 * z())
    lab["bilirubin_max"] = np.clip(np.exp(lbil), 0.1, 50.0)

    # LDH: lung injury, PCP / haematological disease, hypoxic hepatitis, haemolysis
    lldh = (np.log(255.0) + 0.14 * sev + 0.30 * immuno + 0.30 * hememalig + 0.12 * viral
            + 0.10 * shock + 0.75 * hh_mult * 0.6 + 0.25 * coag + 0.10 * e_liver + 0.36 * z())
    lab["ldh_max"] = np.clip(np.exp(lldh), 70.0, 20000.0)

    # INR: warfarin, synthetic failure, consumptive coagulopathy, malnutrition (vit K)
    linr = (np.log(1.16) + 0.75 * warfarin * np.exp(0.35 * z()) + 0.30 * cirrh + 0.26 * coag
            + 0.38 * hyp_hep + 0.05 * sev + 0.07 * shock + 0.035 * frailty
            - 0.05 * (alb - 3.0) + 0.11 * z() + 0.10 * np.clip(z(), 0, None))
    lab["inr_max"] = np.clip(np.exp(linr), 0.8, 18.0)

    # lipase: mostly normal; reduced renal clearance raises it; rare true pancreatitis
    llip = (np.log(27.0) + 0.35 * renal_acid + 0.15 * shock + 0.10 * alcohol
            + pancreatitis * (2.6 + 0.8 * z()) + 0.65 * z())
    lab["lipase_max"] = np.clip(np.exp(llip), 3.0, 8000.0)

    # ------------------------------------------------------------------ 3. outcome
    # hospital death; cohort already survived 30 h in ICU, so very early deaths are gone.
    # Latent part (what the labs do not fully reveal) + direct lab part.
    do_not_escalate = bern(sig(-2.6 + 0.75 * agec + 0.5 * frailty + 0.6 * malig))  # goals of care
    lin = (OUTCOME_INTERCEPT
           + 0.33 * agec
           + 0.40 * sev
           + 0.35 * shock
           + 0.15 * aki
           + 0.45 * cirrh
           + 0.55 * malig + 0.30 * hememalig
           + 0.30 * immuno + 0.20 * hcap - 0.10 * viral
           + 0.18 * frailty
           + 0.50 * hyp_hep + 0.35 * coag
           + 0.80 * do_not_escalate
           + 0.15 * chf - 0.10 * copd + 0.05 * male - 0.25 * esrd
           # direct lab terms (centred)
           + 0.38 * (ll - np.log(1.45))
           + 0.28 * (lbun - np.log(18.0))
           - 0.30 * (alb - 3.05)
           - 0.18 * (lp - np.log(205.0))
           + 0.22 * (lbil - np.log(0.60))
           + 0.25 * np.clip(linr - np.log(1.16), -0.3, 0.6) * (1 - 0.6 * warfarin)
           - 0.025 * np.clip(bic - 24.0, -15, 0)
           + 0.035 * np.clip(lab["sodium_min"] - 145.0, 0, 20)
           + 0.020 * np.clip(132.0 - lab["sodium_min"], 0, 20)
           + 0.30 * (lab["wbc_max"] < 4.0)
           + 0.08 * (lldh - np.log(255.0)))
    p = sig(lin)
    outcome = (rng.random(n) < p).astype(int)

    # ------------------------------------------------------------------ 4. test ordering
    # Separate random stream. Panels are drawn together; suspicion-driven tests depend on
    # how sick the patient looks and on the suspected organ problem.
    def obern(prob):
        return rng_ord.random(n) < prob

    measured = {}
    # CBC: practically universal on ICU admission
    cbc = obern(0.996)
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[c] = cbc & obern(0.999)
    # basic metabolic panel (chem-7): universal, all analytes together; anion gap is derived
    bmp = obern(0.995)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        measured[c] = bmp & obern(0.9985)
    measured["aniongap_max"] &= measured["bicarbonate_min"] & measured["sodium_min"]
    # calcium: part of the usual ICU "lytes + Ca/Mg/Phos" add-on, a bit less universal
    measured["calcium_min"] = bmp & obern(sig(2.3 + 0.35 * sev + 0.5 * aki + 0.4 * shock + 0.4 * ckd))
    # lactate: ordered on suspicion of sepsis / hypoperfusion, usually with a blood gas
    measured["lactate_max"] = obern(sig(0.15 + 0.75 * sev + 1.5 * shock + 0.5 * cirrh
                                        + 0.6 * hyp_hep + 0.2 * immuno))
    # hepatic panel (AST, ALT, bilirubin together); albumin often rides on it
    lft = obern(sig(-0.25 + 0.40 * sev + 0.7 * shock + 1.6 * cirrh + 2.0 * hyp_hep + 0.5 * alcohol
                    + 0.5 * immuno + 0.9 * abdo + 0.3 * coag))
    measured["ast_max"] = lft & obern(0.995)
    measured["alt_max"] = lft & obern(0.995)
    measured["bilirubin_max"] = lft & obern(0.985)
    measured["albumin_min"] = np.where(lft, obern(sig(0.3 + 0.25 * frailty + 0.5 * cirrh + 0.2 * sev)),
                                       obern(sig(-2.6 + 0.3 * frailty)))
    # LDH: targeted test (PCP work-up, haemolysis, haematology patients, effusion criteria)
    measured["ldh_max"] = obern(sig(-2.9 + 1.9 * immuno + 0.8 * hememalig + 0.4 * malig * (1 - immuno)
                                    + 0.25 * sev + 0.7 * lft + 0.6 * coag))
    # coagulation: common before lines/procedures, near-universal on warfarin or liver disease
    measured["inr_max"] = obern(sig(0.85 + 0.45 * sev + 0.9 * shock + 2.6 * warfarin + 1.5 * cirrh
                                    + 1.2 * coag + 0.4 * hyp_hep))
    # lipase: only with abdominal complaint / suspicion, usually together with liver tests
    measured["lipase_max"] = obern(sig(-3.9 + 2.6 * abdo + 1.3 * lft + 0.5 * alcohol + 0.3 * shock))

    return age.astype(int), male.astype(int), lab, measured, outcome


def write_csv(n, path):
    age, male, lab, measured, outcome = simulate(n)
    labcols = COLUMNS[2:-1]
    rounded = {c: np.round(lab[c], DECIMALS[c]) for c in labcols}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [int(age[i]), int(male[i])]
            for c in labcols:
                if measured[c][i]:
                    d = DECIMALS[c]
                    v = rounded[c][i]
                    row.append(str(int(v)) if d == 0 else f"{v:.{d}f}")
                else:
                    row.append("")
            row.append(int(outcome[i]))
            w.writerow(row)


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_rows, out)
