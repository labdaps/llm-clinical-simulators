"""Knowledge-only simulator: SIVEP-Gripe, hospitalised SARI with RT-PCR-confirmed
SARS-CoV-2, Brazil, late Feb to Sep 2020, in-hospital death vs discharge.

Usage:  python simulador.py N saida.csv

Generative structure (all parameters are author's prior knowledge, no real data):
  1. Setting latents: macro-region, month of notification, local hospital strain
     (region x month epidemic curve), socioeconomic position (SES), private vs
     public hospital, rural residence.
  2. Patient latents: case mix (infant / child / adult; obstetric women),
     metabolic-cardiovascular latent, frailty latent, days from onset to
     admission, GI-phenotype latent, presentation severity.
  3. Recorded variables conditional on latents.
  4. Outcome: logistic function of latents and recorded variables.
  5. Recording model (separate RNG stream): form-quality latent per case driven by
     setting, severity, and post-mortem/late notification; section-level blanks
     (risk-factor block, symptom block), filler style ("mark everything" vs
     "mark only the yes"), form-version availability of the 2020 new symptom
     fields, and field-specific missingness.
"""
import csv
import sys

import numpy as np

SEED = 20200226

COLUMNS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana",
    "nosocomial", "cardiopati", "hematologi", "sind_down", "hepatica", "asma",
    "diabetes", "neurologic", "pneumopati", "imunodepre", "renal", "obesidade",
    "puerpera", "febre", "tosse", "garganta", "dispneia", "desc_resp",
    "saturacao", "diarreia", "vomito", "dor_abd", "fadiga", "perd_olft",
    "perd_pala", "outcome",
]

COMORB = ["cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes",
          "neurologic", "pneumopati", "imunodepre", "renal", "obesidade", "puerpera"]
SYMPT = ["febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao",
         "diarreia", "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala"]
SYMPT_CORE = {"febre", "tosse", "dispneia", "desc_resp", "saturacao"}
SYMPT_NEW = {"dor_abd", "fadiga", "perd_olft", "perd_pala"}  # added in the 2020 form revision

MONTHS = np.arange(3, 10)  # March..September (late-Feb cases folded into March)

# Share of each region's hospitalised confirmed cases by month (epidemic timing):
# North/Northeast peak Apr-May, Southeast May-Jul, South/Centre-West Jul-Aug.
MONTH_DIST = {
    1: [0.03, 0.20, 0.35, 0.21, 0.11, 0.06, 0.04],
    2: [0.02, 0.12, 0.29, 0.26, 0.16, 0.09, 0.06],
    3: [0.05, 0.12, 0.20, 0.21, 0.18, 0.14, 0.10],
    4: [0.02, 0.04, 0.07, 0.13, 0.27, 0.27, 0.20],
    5: [0.01, 0.03, 0.07, 0.16, 0.27, 0.27, 0.19],
}
# Hospital strain index 0..1 by region x month (bed occupancy / collapse).
STRAIN = {
    1: [0.10, 0.85, 0.95, 0.50, 0.30, 0.20, 0.20],
    2: [0.05, 0.55, 0.90, 0.70, 0.45, 0.30, 0.20],
    3: [0.15, 0.45, 0.70, 0.70, 0.60, 0.45, 0.35],
    4: [0.02, 0.05, 0.10, 0.30, 0.65, 0.60, 0.40],
    5: [0.02, 0.05, 0.15, 0.40, 0.70, 0.65, 0.45],
}
REGION_P = [0.08, 0.22, 0.51, 0.09, 0.10]
SES_SHIFT = {1: -0.45, 2: -0.50, 3: 0.20, 4: 0.30, 5: 0.05}

# Race log-weights by region: white, black, amarela, parda, indigenous
RACE_W = {
    1: [0.18, 0.07, 0.015, 0.71, 0.025],
    2: [0.26, 0.10, 0.015, 0.62, 0.005],
    3: [0.55, 0.10, 0.020, 0.33, 0.001],
    4: [0.76, 0.05, 0.010, 0.18, 0.003],
    5: [0.40, 0.08, 0.020, 0.49, 0.010],
}

# Logit of availability of the 4 new symptom fields by month (form version roll-out)
NEWFIELD_AVAIL = [-2.2, -1.2, -0.1, 1.0, 2.0, 2.8, 3.2]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(np.int8)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_clin, s_rec = ss.spawn(2)
    rng = np.random.default_rng(s_clin)   # clinical / latent stream
    rr = np.random.default_rng(s_rec)     # recording stream (separate)

    # ---------------- 1. setting latents ----------------
    regiao = rng.choice(np.arange(1, 6), size=n, p=REGION_P)
    month = np.empty(n, dtype=np.int64)
    strain = np.empty(n)
    for r in range(1, 6):
        idx = np.where(regiao == r)[0]
        mi = rng.choice(len(MONTHS), size=idx.size, p=MONTH_DIST[r])
        month[idx] = MONTHS[mi]
        strain[idx] = np.array(STRAIN[r])[mi]
    strain = np.clip(strain + rng.normal(0, 0.10, n), 0, 1)  # hospital-level variation
    isN, isNE, isSE, isS, isCW = [(regiao == k).astype(float) for k in range(1, 6)]

    ses = rng.normal(0, 1, n) + np.vectorize(SES_SHIFT.get)(regiao)
    rural = bern(rng, sig(-2.7 - 0.55 * ses + 0.55 * (isN + isNE) + 0.25 * isS
                          + 0.14 * (month - 3)))  # interiorisation over time
    private = bern(rng, sig(-1.15 + 0.95 * ses + 0.25 * isSE - 0.6 * rural))

    # ---------------- 2. case mix / demographics ----------------
    u = rng.random(n)
    infant = u < 0.007
    child = (u >= 0.007) & (u < 0.025)
    adult = ~(infant | child)
    age = np.zeros(n, dtype=np.int64)
    k = rng.random(n)
    ch_age = np.where(k < 0.40, rng.integers(1, 5, n),
                      np.where(k < 0.62, rng.integers(5, 12, n), rng.integers(12, 18, n)))
    age[child] = ch_age[child]
    mu = 61.5 - 3.0 * (isN + isNE) + 1.5 * isS + 1.0 * private
    a_age = rng.normal(mu, 17.5)
    bad = (a_age < 18) | (a_age >= 106)
    while bad.any():
        a_age[bad] = rng.normal(mu[bad], 17.5)
        bad = (a_age < 18) | (a_age >= 106)
    age[adult] = np.floor(a_age[adult]).astype(np.int64)
    a = (age - 60) / 10.0

    p_male = np.where(age < 18, 0.53, np.where(age >= 80, 0.47, 0.57))
    male = bern(rng, p_male)
    fertile_f = (male == 0) & (age >= 14) & (age <= 49)
    obstetric = fertile_f & (rng.random(n) < 0.10)
    puerp_true = (obstetric & (rng.random(n) < 0.40)).astype(np.int8)

    # race (nominal), shaped by region, SES, rurality
    W = np.log(np.array([RACE_W[r] for r in regiao]))
    W[:, 0] += 0.55 * ses
    W[:, 1] -= 0.20 * ses
    W[:, 3] -= 0.10 * ses
    W[:, 4] += 2.0 * rural
    P = np.exp(W)
    P /= P.sum(1, keepdims=True)
    cum = P.cumsum(1)
    raca = 1 + (rng.random(n)[:, None] > cum).sum(1)
    raca = np.minimum(raca, 5)

    # schooling: ordinal latent for adults; age-determined for school-age children
    lat = 0.9 * ses - 0.03 * (age - 50) + 0.5 * private - 0.4 * rural + rng.normal(0, 0.8, n)
    esc = np.digitize(lat, [-1.95, -0.65, 0.05, 1.20])
    esc_child = np.where(age <= 10, 1, np.where(age <= 14, 2, np.where(rng.random(n) < 0.6, 3, 2)))
    esc = np.where(age >= 18, esc, esc_child)
    esc_na = age < 7  # not applicable

    # ---------------- 3. comorbidities ----------------
    m_lat = rng.normal(0, 1, n) - 0.15 * ses              # metabolic / cardiovascular
    f_lat = 0.3 * m_lat + np.sqrt(1 - 0.09) * rng.normal(0, 1, n)  # frailty
    f_lat = f_lat + 0.15 * np.maximum(a, 0)
    ped = age < 18
    female = 1 - male

    def comorb(adult_logit, ped_logit):
        lg = np.where(ped, ped_logit, adult_logit)
        return bern(rng, sig(lg))

    C = {}
    C["cardiopati"] = comorb(-0.85 + 0.55 * a + 0.65 * m_lat + 0.30 * f_lat,
                             -3.2 + 0.3 * f_lat)
    C["diabetes"] = comorb(-1.15 + 0.35 * a - 0.10 * a ** 2 + 0.75 * m_lat,
                           -5.0 + 0.5 * m_lat)
    C["obesidade"] = comorb(-2.45 - 0.25 * a - 0.08 * a ** 2 + 0.95 * m_lat + 0.2 * female,
                            -3.3 + 0.8 * m_lat)
    C["renal"] = comorb(-3.35 + 0.35 * a + 0.5 * m_lat + 0.5 * f_lat, -4.2 + 0.5 * f_lat)
    C["neurologic"] = comorb(-3.45 + 0.55 * a + 0.7 * f_lat, -2.3 + 0.6 * f_lat)
    C["pneumopati"] = comorb(-3.3 + 0.35 * a + 0.5 * f_lat, -3.0 + 0.5 * f_lat)
    C["imunodepre"] = comorb(-3.3 + 0.05 * a + 0.5 * f_lat, -2.7 + 0.5 * f_lat)
    C["asma"] = comorb(-3.3 - 0.15 * a + 0.3 * female + 0.2 * m_lat, -2.0)
    C["hematologi"] = comorb(-4.9 + 0.10 * a + 0.4 * f_lat, -3.3 + 0.4 * f_lat)
    C["hepatica"] = comorb(-4.8 + 0.05 * a + 0.3 * f_lat + 0.35 * male, -4.6)
    C["sind_down"] = comorb(-6.2 - 0.6 * a, -3.9)
    C["puerpera"] = puerp_true
    ncom = sum(C[c] for c in COMORB if c != "puerpera").astype(float)

    # nosocomial acquisition
    nosoc = bern(rng, sig(-3.6 + 0.2 * a + 0.6 * C["imunodepre"] + 0.5 * C["renal"]
                          + 0.4 * C["neurologic"] + 0.7 * C["hematologi"] + 0.3 * f_lat
                          + 0.4 * strain + 0.3 * obstetric))

    # ---------------- 4. presentation ----------------
    days = rng.gamma(3.0, 2.3, n) + 0.6 * np.maximum(-ses, 0) + 1.2 * strain
    days = np.where(nosoc == 1, rng.gamma(2.0, 1.5, n), days)  # detected in hospital
    sev = (rng.normal(0, 1, n) + 0.18 * a + 0.12 * ncom + 0.04 * (days - 7)
           + 0.35 * strain - 0.10 * ses - 0.6 * ped + 0.25 * C["obesidade"])
    g_lat = rng.normal(0, 1, n)
    kid = ped.astype(float)
    inf = infant.astype(float)

    S = {}
    S["febre"] = bern(rng, sig(1.0 - 0.15 * a + 0.10 * sev - 0.03 * (days - 7) + 0.6 * kid
                               - 0.3 * nosoc))
    S["tosse"] = bern(rng, sig(1.2 - 0.12 * a + 0.15 * sev - 0.3 * inf - 0.3 * nosoc))
    S["garganta"] = bern(rng, sig(-1.25 - 0.22 * a - 0.15 * sev - 0.6 * inf))
    S["dispneia"] = bern(rng, sig(1.45 + 1.10 * sev - 0.6 * kid))
    S["desc_resp"] = bern(rng, sig(0.20 + 1.20 * sev + 0.3 * inf))
    S["saturacao"] = bern(rng, sig(0.60 + 1.40 * sev - 0.3 * kid))
    S["diarreia"] = bern(rng, sig(-1.75 - 0.15 * a + 0.8 * g_lat))
    S["vomito"] = bern(rng, sig(-2.45 - 0.20 * a + 0.8 * g_lat + 0.9 * kid))
    S["dor_abd"] = bern(rng, sig(-2.55 - 0.15 * a + 0.8 * g_lat + 0.8 * kid))
    S["fadiga"] = bern(rng, sig(-0.65 + 0.20 * sev - 0.05 * a + 0.2 * g_lat))
    olf = bern(rng, sig(-1.85 - 0.35 * a - 0.30 * sev + 0.06 * (days - 7) - 1.8 * kid))
    S["perd_olft"] = olf
    S["perd_pala"] = bern(rng, sig(np.where(olf == 1, 1.3, -3.2) - 0.1 * a + 0.2 * g_lat))

    # ---------------- 5. outcome ----------------
    age_term = np.where(age >= 18, 0.040 * (age - 60),
                        np.where(infant, -0.55, np.where(age >= 12, -0.65, -1.15)))
    race_eff = np.array([0.0, 0.0, 0.08, 0.05, 0.12, 0.30])[raca]
    lin = (-2.2 + age_term + 0.18 * male + 0.55 * sev
           + 0.10 * C["cardiopati"] + 0.25 * C["diabetes"] + 0.30 * C["obesidade"]
           + 0.50 * C["renal"] + 0.55 * C["neurologic"] + 0.30 * C["pneumopati"]
           + 0.45 * C["imunodepre"] - 0.05 * C["asma"] + 0.25 * C["hematologi"]
           + 0.45 * C["hepatica"] + 1.00 * C["sind_down"] + 0.0 * C["puerpera"]
           + 0.65 * S["saturacao"] + 0.45 * S["desc_resp"] + 0.30 * S["dispneia"]
           - 0.05 * S["febre"] - 0.10 * S["tosse"] - 0.20 * S["garganta"]
           - 0.15 * S["diarreia"] - 0.05 * S["vomito"] - 0.10 * S["fadiga"]
           - 0.35 * S["perd_olft"] - 0.10 * S["perd_pala"]
           + 0.50 * nosoc
           + 0.30 * isN + 0.35 * isNE - 0.20 * isS + 0.0 * isCW
           + 0.60 * strain - 0.50 * private + 0.15 * rural - 0.15 * ses + race_eff
           + 0.08 * (6 - month))
    outcome = bern(rng, sig(lin))

    # ---------------- 6. recording model (separate stream rr) ----------------
    late = bern(rr, sig(-2.6 + 1.1 * outcome + 0.9 * strain - 0.3 * private))  # post-mortem / late notification
    q = (0.8 * rr.normal(0, 1, n) + 0.45 * private - 0.30 * isN - 0.20 * isNE + 0.15 * isS
         + 0.05 * isCW - 0.5 * strain + 0.06 * (month - 6) - 0.15 * sev - 0.7 * late)

    rec = {}
    rec["idade"] = age.astype(float)
    rec["sexo_masc"] = male.astype(float)
    rec["regiao"] = regiao.astype(float)
    rec["outcome"] = outcome.astype(float)

    def blank_where(vals, pmiss):
        v = vals.astype(float).copy()
        v[rr.random(n) < pmiss] = np.nan
        return v

    rec["raca"] = blank_where(raca, sig(-1.25 - 0.55 * q + 0.55 * private + 0.15 * isSE
                                        - 1.5 * (raca == 5)))
    p_esc = np.where(age >= 18, sig(0.55 - 0.65 * q + 0.35 * private + 0.3 * (age >= 80)),
                     sig(1.2 - 0.6 * q))
    p_esc = np.where(esc_na, 1.0, p_esc)
    rec["escolaridade"] = blank_where(esc, p_esc)
    rec["zona_urbana"] = blank_where(1 - rural, sig(-2.1 - 0.6 * q + 0.2 * private + 0.3 * late))
    rec["nosocomial"] = blank_where(nosoc, sig(-0.55 - 0.7 * q - 1.0 * nosoc))

    # risk-factor block: FATOR_RISC (yes/no/ignored) gates the 12 check boxes
    any_c = sum(C[c] for c in COMORB) > 0
    sec_blank = rr.random(n) < sig(-2.5 - 0.7 * q + 0.5 * late)
    marked_yes = any_c & (rr.random(n) < sig(2.2 + 0.4 * q - 0.5 * late)) & ~sec_blank
    complete = rr.random(n) < sig(0.3 + 0.6 * q)
    for c in COMORB:
        tv = C[c]
        v = np.full(n, np.nan)
        uu = rr.random(n)
        p_yes_rec = 0.80 if c == "obesidade" else 0.93
        # true positives: recorded 1, small chance blank or wrongly 0
        pos = marked_yes & (tv == 1)
        v[pos & (uu < p_yes_rec)] = 1
        v[pos & (uu >= p_yes_rec) & (uu < p_yes_rec + 0.02)] = 0
        neg = marked_yes & (tv == 0)
        p0 = np.where(complete, 0.92, 0.25)
        if c == "puerpera":
            p0 = np.where(fertile_f, p0, np.where(male == 1, 0.45 * p0, 0.75 * p0))
        if c == "sind_down":
            p0 = 0.85 * p0
        v[neg & (uu < p0)] = 0
        rec[c] = v

    # symptom block
    sblank = rr.random(n) < sig(-3.3 - 0.6 * q + 0.8 * late)
    scomplete = rr.random(n) < sig(0.8 + 0.7 * q)
    avail_new = rr.random(n) < sig(np.array(NEWFIELD_AVAIL)[month - 3] + 0.4 * q)
    sat_unmeasured = rr.random(n) < sig(-2.3 - 0.5 * q + 0.5 * late)
    for c in SYMPT:
        tv = S[c]
        v = np.full(n, np.nan)
        uu = rr.random(n)
        if c in SYMPT_CORE:
            p_part = 0.55
        elif c in SYMPT_NEW:
            p_part = 0.25
        else:
            p_part = 0.35
        p0 = np.where(scomplete, 0.93, p_part)
        ok = ~sblank
        if c in SYMPT_NEW:
            ok = ok & avail_new
        if c == "saturacao":
            ok = ok & ~sat_unmeasured
        v[ok & (tv == 1) & (uu < 0.96)] = 1
        v[ok & (tv == 0) & (uu < p0)] = 0
        rec[c] = v

    return rec


def write_csv(rec, path):
    n = len(rec["idade"])
    cols = [rec[c] for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for col in cols:
                x = col[i]
                row.append("" if np.isnan(x) else str(int(x)))
            w.writerow(row)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    write_csv(simulate(n), sys.argv[2])


if __name__ == "__main__":
    main()
