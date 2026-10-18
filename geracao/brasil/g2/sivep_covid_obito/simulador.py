#!/usr/bin/env python
"""Knowledge-only simulator: hospitalised SARI with RT-PCR-confirmed SARS-CoV-2,
SIVEP-Gripe, Brazil, late Feb - Sep 2020, outcome = in-hospital death.

Usage: python simulador.py N saida.csv

Structure (all parameters are author's prior knowledge, no real data used):
  1. Latent context: region, notification month, health-system strain (region x month),
     rural residence, race, socioeconomic position (SES), public vs private hospital,
     case-mix subtype (infant / child / adolescent / obstetric / adult).
  2. Latent clinical state: frailty f, cardiometabolic load m, delay from onset to
     admission, severity at admission s (hypoxaemia), upper-airway/mucosal phenotype v,
     gastrointestinal phenotype g, inability to self-report symptoms (nr).
  3. True values of the recorded variables given the latents.
  4. Outcome: logistic function of latents + true variables.
  5. Recording model (separate random stream): form diligence per record, section-level
     blanking, "positives-only" filling of check-box blocks, form-version availability of
     the 2020 symptom fields, subjective symptoms unknown in patients who cannot report.
"""
import csv
import sys

import numpy as np

SEED = 20200226

COLUMNS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial",
    "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic",
    "pneumopati", "imunodepre", "renal", "obesidade", "puerpera",
    "febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia",
    "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala",
    "outcome",
]
COMORB = ["cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes",
          "neurologic", "pneumopati", "imunodepre", "renal", "obesidade", "puerpera"]
SYMPT_CORE = ["febre", "tosse", "dispneia", "desc_resp", "saturacao"]
SYMPT_SEC = ["garganta", "diarreia", "vomito"]
SYMPT_NEW = ["dor_abd", "fadiga", "perd_olft", "perd_pala"]   # added in the 2020 form
SUBJECTIVE = {"garganta", "dor_abd", "fadiga", "perd_olft", "perd_pala"}

# ---------------------------------------------------------------- context tables
# regions: 0 North, 1 Northeast, 2 Southeast, 3 South, 4 Centre-West
REGION_P = np.array([0.10, 0.22, 0.49, 0.08, 0.11])
# notification month weights Feb..Sep (first wave timing differs by region)
MONTH_W = np.array([
    [0.000, 0.020, 0.250, 0.330, 0.200, 0.100, 0.060, 0.040],  # N  (Manaus/Belem Apr-May)
    [0.000, 0.030, 0.180, 0.300, 0.250, 0.130, 0.070, 0.040],  # NE (May peak)
    [0.002, 0.080, 0.160, 0.210, 0.210, 0.180, 0.100, 0.060],  # SE (long plateau)
    [0.000, 0.030, 0.050, 0.060, 0.180, 0.320, 0.220, 0.140],  # S  (late wave Jul-Aug)
    [0.000, 0.020, 0.050, 0.100, 0.220, 0.300, 0.190, 0.120],  # CW (Jul-Aug)
])
MONTH_W = MONTH_W / MONTH_W.sum(1, keepdims=True)
FRAGILITY = np.array([1.00, 0.85, 0.60, 0.50, 0.70])  # health-system capacity deficit
RURAL_P = np.array([0.16, 0.16, 0.04, 0.09, 0.06])
RACE_P = np.array([  # white, black, amarela, parda, indigenous
    [0.150, 0.060, 0.010, 0.750, 0.030],
    [0.250, 0.100, 0.010, 0.635, 0.005],
    [0.520, 0.100, 0.015, 0.360, 0.005],
    [0.800, 0.050, 0.010, 0.135, 0.005],
    [0.380, 0.070, 0.015, 0.530, 0.005],
])
SES_REG = np.array([-0.50, -0.50, 0.30, 0.35, 0.10])
SES_RACE = np.array([0.35, -0.30, 0.40, -0.25, -0.80])
OUT_REG = np.array([0.40, 0.45, 0.00, -0.20, 0.05])
OUT_RACE = np.array([0.00, 0.05, 0.00, 0.05, 0.30])
OUT_MONTH = {2: 0.20, 3: 0.20, 4: 0.20, 5: 0.10, 6: 0.00, 7: -0.10, 8: -0.20, 9: -0.25}
OUT_COMORB = {"cardiopati": 0.12, "hematologi": 0.35, "sind_down": 1.00, "hepatica": 0.55,
              "asma": -0.05, "diabetes": 0.22, "neurologic": 0.55, "pneumopati": 0.35,
              "imunodepre": 0.45, "renal": 0.60, "obesidade": 0.45, "puerpera": 0.35}
OUT_B0 = -1.72

# recording model tables
Q_REG = np.array([-0.30, -0.20, 0.15, 0.35, 0.00])
Q_MONTH = {2: -0.40, 3: -0.40, 4: -0.20, 5: -0.10, 6: 0.00, 7: 0.10, 8: 0.15, 9: 0.20}
# share of forms in use that already carried the new symptom check-boxes
NEWFORM_P = {2: 0.10, 3: 0.15, 4: 0.50, 5: 0.75, 6: 0.88, 7: 0.92, 8: 0.94, 9: 0.95}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def draw_cat(rng, P):
    P = P / P.sum(1, keepdims=True)
    c = np.cumsum(P, 1)
    u = rng.random(P.shape[0])[:, None]
    return np.minimum((u > c).sum(1), P.shape[1] - 1)


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(np.int8)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_true, s_rec = ss.spawn(2)
    rt = np.random.default_rng(s_true)   # data-generating stream
    rr = np.random.default_rng(s_rec)    # recording (missingness) stream

    # ------------------------------------------------------------ 1. context latents
    reg = rt.choice(5, size=n, p=REGION_P)
    mi = draw_cat(rt, MONTH_W[reg])
    month = mi + 2
    wave = MONTH_W[reg, mi] / MONTH_W.max(1)[reg]
    strain = FRAGILITY[reg] * wave                              # 0..1
    early = (month <= 3).astype(float)

    rural_p = RURAL_P[reg] * np.where(month <= 3, 0.35, np.where(month == 4, 0.7, 1.0))
    rural = bern(rt, rural_p)

    rp = RACE_P[reg].copy()
    rp[:, 4] *= np.where(rural == 1, 5.0, 1.0)
    rp[:, 0] *= np.where(rural == 1, 0.8, 1.0)
    race = draw_cat(rt, rp)

    ses = SES_REG[reg] + SES_RACE[race] - 0.6 * rural + 0.5 * early + rt.normal(0, 0.85, n)
    private = bern(rt, sig(-1.25 + 0.85 * ses + 0.4 * early))

    # case-mix subtype
    sub = rt.choice(5, size=n, p=[0.010, 0.012, 0.006, 0.010, 0.962])
    # 0 infant, 1 child 1-11, 2 adolescent, 3 obstetric (postpartum), 4 adult
    age = np.empty(n)
    a = rt.normal(61.0 - 3.0 * np.isin(reg, [0, 1]) + 2.0 * early, 16.5)
    lo = a < 18
    a[lo] = 18 + rt.random(lo.sum()) * 14
    hi = a > 104
    a[hi] = 85 + rt.random(hi.sum()) * 17
    age[:] = a
    age[sub == 0] = 0
    age[sub == 1] = rt.integers(1, 12, (sub == 1).sum())
    age[sub == 2] = rt.integers(12, 18, (sub == 2).sum())
    ob = rt.normal(29.0, 6.5, (sub == 3).sum())
    ob = np.where(ob < 15, 15 + rt.random(ob.size) * 8, ob)
    ob = np.where(ob > 46, 38 + rt.random(ob.size) * 8, ob)
    age[sub == 3] = ob
    age = np.floor(age).astype(int)
    ped = (age < 18).astype(float)
    agez = (age - 60) / 10.0

    pmale = np.where(ped == 1, 0.54, np.where(age >= 80, 0.47, 0.57))
    male = bern(rt, pmale)
    male[sub == 3] = 0
    female = 1 - male

    # ------------------------------------------------------------ 2. clinical latents
    f = rt.normal(0, 1, n) + 0.25 * np.maximum(agez, 0)        # frailty
    m = rt.normal(0, 1, n) - 0.10 * ses                         # cardiometabolic load
    delay = rt.gamma(3.0, 2.4 * (1 + 0.15 * strain - 0.04 * agez).clip(0.6, 1.4))
    delay = delay + 0.6 * (ses < -0.5)

    # ------------------------------------------------------------ 3a. comorbidities
    true = {}
    ad = ped == 0
    lg = {
        "cardiopati": -0.45 + 0.45 * agez + 0.6 * m + 0.5 * f,
        "diabetes": -0.95 + 0.25 * agez - 0.08 * agez ** 2 + 0.8 * m + 0.2 * f - 0.1 * ses,
        "obesidade": -2.30 - 0.20 * agez - 0.06 * agez ** 2 + 0.9 * m + 0.15 * (reg == 3),
        "neurologic": -3.75 + 0.55 * agez + 0.7 * f,
        "pneumopati": -3.65 + 0.35 * agez + 0.6 * f - 0.15 * ses,
        "renal": -3.75 + 0.30 * agez + 0.6 * f + 0.4 * m,
        "imunodepre": -3.60 + 0.5 * f + 0.1 * ses,
        "asma": -3.70 - 0.10 * agez + 0.25 * m,
        "hepatica": -4.50 + 0.4 * f + 0.1 * male,
        "hematologi": -4.60 + 0.4 * f,
    }
    lg_ped = {"cardiopati": -3.0, "diabetes": -3.9, "obesidade": -3.2, "neurologic": -2.5,
              "pneumopati": -3.2, "renal": -3.9, "imunodepre": -3.0, "asma": -2.6,
              "hepatica": -4.6, "hematologi": -3.5}
    for k, v in lg.items():
        p = np.where(ad, sig(v), sig(lg_ped[k] + 0.6 * f))
        true[k] = bern(rt, p)
    true["sind_down"] = bern(rt, np.where(ped == 1, 0.012, np.where(age < 65, 0.003, 0.0005)))
    true["puerpera"] = (sub == 3).astype(np.int8)

    noso = bern(rt, sig(-4.2 + 0.25 * agez * ad + 0.5 * f + 0.7 * true["imunodepre"]
                        + 0.5 * true["renal"] + 0.4 * true["hematologi"] + 0.6 * strain
                        + 1.0 * (age == 0) + 0.4 * (sub == 3)))

    # ------------------------------------------------------------ 3b. clinical state
    s = (0.22 * agez * ad + 0.35 * f + 0.25 * m + 0.15 * male - 0.15 * ses + 0.45 * strain
         + 0.06 * (delay - 7) + 0.3 * noso - 0.8 * ped - 0.3 * (sub == 3)
         + rt.normal(0, 1, n))
    v = (-0.15 * agez * ad + 0.15 * female + 0.05 * (delay - 7) - 0.2 * s
         + rt.normal(0, 1, n))
    g = rt.normal(0, 1, n) + 0.1 * female
    nr = bern(rt, sig(-3.2 + 0.6 * agez * ad + 1.4 * true["neurologic"] + 0.6 * s
                      + 0.6 * true["sind_down"]))
    nr[age < 4] = 1   # infants/toddlers cannot report subjective symptoms

    sy = {}
    sy["febre"] = bern(rt, sig(1.1 - 0.12 * agez * ad + 0.2 * v - 0.4 * nr + 0.3 * ped))
    sy["tosse"] = bern(rt, sig(1.2 - 0.08 * agez * ad + 0.2 * v + 0.2 * s - 0.4 * nr
                               - 0.3 * (age == 0)))
    sy["garganta"] = bern(rt, sig(-1.4 - 0.25 * agez * ad + 0.7 * v - 0.2 * s))
    sy["dispneia"] = bern(rt, sig(0.9 + 1.0 * s - 0.3 * ped))
    sy["desc_resp"] = bern(rt, sig(0.2 + 1.2 * s))
    sy["saturacao"] = bern(rt, sig(0.5 + 1.5 * s - 0.5 * ped))
    sy["diarreia"] = bern(rt, sig(-1.7 + 0.8 * g + 0.2 * v - 0.06 * agez * ad))
    sy["vomito"] = bern(rt, sig(-2.4 + 0.8 * g + 0.9 * ped + 0.2 * female))
    sy["dor_abd"] = bern(rt, sig(-2.6 + 0.8 * g + 0.8 * ped + 0.1 * female))
    sy["fadiga"] = bern(rt, sig(-0.9 + 0.4 * v + 0.25 * s + 0.2 * g))
    sy["perd_olft"] = bern(rt, sig(-2.3 + 1.0 * v - 0.15 * agez * ad + 0.3 * female
                                   + 0.1 * (delay - 7) - 0.3 * s))
    sy["perd_pala"] = np.where(sy["perd_olft"] == 1,
                               bern(rt, sig(1.2 + 0.3 * v)),
                               bern(rt, sig(-3.3 + 0.6 * v + 0.3 * g))).astype(np.int8)
    for k in SUBJECTIVE:
        sy[k][age < 4] = 0

    # education (true), ordinal 0..4; children of school age by grade; <7 not applicable
    edu_raw = 0.7 * ses - 0.25 * agez + rt.normal(0, 0.6, n)
    edu = np.digitize(edu_raw, [-1.17, -0.25, 0.22, 1.13])
    edu = np.where((age >= 7) & (age <= 10), 1, edu)
    edu = np.where((age >= 11) & (age <= 14), 2, edu)
    edu = np.where((age >= 15) & (age <= 17), np.where(rt.random(n) < 0.6, 3, 2), edu)

    # ------------------------------------------------------------ 4. outcome
    age_term = np.where(age >= 18, 0.045 * (age - 60), np.where(age == 0, -2.2, -2.8))
    lo = (OUT_B0 + age_term + 0.18 * male + 0.85 * s + 0.55 * noso
          + OUT_REG[reg] + 0.7 * strain + np.vectorize(OUT_MONTH.get)(month)
          - 0.5 * private - 0.15 * ses + 0.15 * rural + OUT_RACE[race]
          - 0.20 * sy["perd_olft"] - 0.10 * sy["garganta"] - 0.05 * sy["febre"]
          + 0.10 * f)
    for k, b in OUT_COMORB.items():
        lo = lo + b * true[k]
    outcome = bern(rt, sig(lo))

    # ------------------------------------------------------------ 5. recording model
    q = rr.normal(Q_REG[reg] + 0.15 * private - 0.6 * strain
                  + np.vectorize(Q_MONTH.get)(month), 1.0)          # form diligence
    rec = {}
    nan = np.nan

    def keep(val, pmiss):
        out = val.astype(float)
        out[rr.random(n) < pmiss] = nan
        return out

    # demographic block
    dsec = rr.normal(0, 0.8, n)
    rec["raca"] = keep(race + 1, sig(-1.35 - 0.6 * q + 0.9 * dsec + 0.35 * private
                                     + 0.2 * (reg == 2)))
    pm_edu = np.where(age < 7, 1.0,
                      np.where(age < 18, sig(1.3 - 0.4 * q + 0.9 * dsec),
                               sig(0.45 - 0.6 * q + 0.9 * dsec + 0.3 * private
                                   + 0.4 * (age >= 80))))
    rec["escolaridade"] = keep(edu, pm_edu)
    rec["zona_urbana"] = keep(1 - rural, sig(-2.4 - 0.6 * q + 0.9 * dsec))

    # epidemiological block
    esec = rr.normal(0, 0.8, n)
    rec["nosocomial"] = keep(noso, sig(-0.5 - 0.6 * q + 0.4 * strain + esec - 1.2 * noso))

    # risk-factor block: "Fator de risco: nao" leaves the check-boxes blank;
    # with risk factors present, many forms tick only the positives.
    qc = q + 0.25 * outcome          # deaths are often reviewed by surveillance
    ntrue = sum(true[k] for k in COMORB)
    u = rr.random(n)
    blank_none = u < sig(1.1 - 0.4 * qc)
    p_b = sig(-2.4 - 0.5 * qc)
    p_po = (1 - p_b) * sig(-0.1 - 0.5 * qc)
    blank_any = u < p_b
    posonly = (u >= p_b) & (u < p_b + p_po)
    c_blank = np.where(ntrue == 0, blank_none, blank_any)
    c_posonly = (ntrue > 0) & posonly
    p_ign = sig(-3.0 - 0.5 * qc)
    for k in COMORB:
        t = true[k]
        ascert = 0.75 if k == "obesidade" else 0.92
        hit = rr.random(n) < ascert
        val = np.where(t == 1, np.where(hit, 1.0, np.where(c_posonly, nan, 0.0)), 0.0)
        val = np.where(c_posonly & (t == 0), nan, val)
        ign = rr.random(n) < (p_ign + (0.03 if k in ("sind_down", "hematologi") else 0.0))
        val = np.where(~c_posonly & (t == 0) & ign, nan, val)
        if k == "puerpera":
            na = (male == 1) | (age < 12) | (age > 50)
            val = np.where(na & (rr.random(n) < 0.6), nan, val)
        val = np.where(c_blank, nan, val)
        rec[k] = val

    # signs and symptoms block
    us = rr.random(n)
    s_blank = us < sig(-3.3 - 0.5 * q + 0.4 * outcome)
    s_posonly = (~s_blank) & (rr.random(n) < sig(-1.0 - 0.5 * q + 0.3 * outcome))
    newform = rr.random(n) < np.vectorize(NEWFORM_P.get)(month)
    sub_shift = {"core": rr.normal(0, 0.7, n), "sec": rr.normal(0, 0.7, n),
                 "new": rr.normal(0, 0.7, n)}
    u_smell = rr.random(n)                       # smell and taste go missing together
    for k in SYMPT_CORE + SYMPT_SEC + SYMPT_NEW:
        t = sy[k]
        grp = "core" if k in SYMPT_CORE else ("sec" if k in SYMPT_SEC else "new")
        base = {"core": -2.6, "sec": -2.0, "new": -1.4}[grp]
        p_neg = sig(base - 0.5 * q + sub_shift[grp]
                    + (0.5 * strain if k == "saturacao" else 0.0))
        uu = u_smell if k in ("perd_olft", "perd_pala") else rr.random(n)
        val = t.astype(float)
        miss = np.where(t == 1, uu < 0.03, s_posonly | (uu < p_neg))
        if k in SUBJECTIVE:
            unk = (nr == 1) & (rr.random(n) < 0.8)
            if k in ("perd_olft", "perd_pala"):
                unk = (nr == 1) & (u_smell < 0.85)
            miss = miss | unk
        if k in ("febre", "tosse"):
            miss = miss | ((nr == 1) & (t == 0) & (rr.random(n) < 0.3))
        if grp == "new":
            miss = miss | ~newform
        miss = miss | s_blank
        val[miss] = nan
        rec[k] = val

    cols = {
        "idade": age.astype(float), "sexo_masc": male.astype(float),
        "raca": rec["raca"], "escolaridade": rec["escolaridade"],
        "regiao": (reg + 1).astype(float), "zona_urbana": rec["zona_urbana"],
        "nosocomial": rec["nosocomial"], "outcome": outcome.astype(float),
    }
    for k in COMORB + SYMPT_CORE + SYMPT_SEC + SYMPT_NEW:
        cols[k] = rec[k]
    return cols


def write_csv(cols, path):
    n = len(cols["idade"])
    data = [cols[c] for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow(["" if np.isnan(col[i]) else str(int(col[i])) for col in data])


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    write_csv(simulate(n), sys.argv[2])


if __name__ == "__main__":
    main()
