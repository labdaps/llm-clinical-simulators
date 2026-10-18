#!/usr/bin/env python
"""Knowledge-only simulator: live births 2019-2023, mothers resident in Sao Paulo state (SINASC).

Outcome: low birth weight (< 2500 g). Predictors are pre-delivery information from the
Declaracao de Nascido Vivo (mother, obstetric history, multiple pregnancy, antenatal care).

Structure (every number below is an assumption from general clinical / epidemiological
knowledge; no real record was used):

  1. Setting and latent state, per pregnancy
       year, region (capital / rest of metro area / interior / coast + Vale do Ribeira),
       socioeconomic position (continuous), payer (SUS vs private / health plan),
       maternal age, obstetric frailty, BMI and height (maternal size), clinical subtypes
       (hypertensive disorder incl. severe pre-eclampsia, diabetes, smoking, heavy substance
       use, syphilis / infection, assisted reproduction), plurality.
  2. Recorded maternal variables conditional on the latents (race, schooling, marital status,
     reproductive history, antenatal care).
  3. Gestational age (latent) -> birth weight per baby via a growth z-score; outcome = BW<2500.
     Antenatal visits depend on gestational age, so they carry part of the preterm signal.
  4. Recording model on a separate random stream: facility completeness, form filler
     diligence, block (section) skips, zeros left blank in the reproductive-history block,
     structural blanks (no antenatal care -> no start month), period and region effects,
     plus a few typical filling errors (current pregnancy counted in qtdgestant).

Usage: python simulador.py N output.csv
"""
import csv
import math
import sys

import numpy as np

SEED = 20192023

COLS = ["idade_mae", "estado_civil", "escolaridade", "raca", "qtdfilvivo", "qtdfilmort",
        "qtdgestant", "qtdpartnor", "qtdpartces", "gravidez_multipla", "consultas_prenatal",
        "mes_inicio_prenatal", "outcome"]

_erf = np.vectorize(math.erf)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return math.log(p / (1.0 - p))


def cat_sample(rng, w):
    """Row-wise categorical draw; w is (n, k) non-negative weights."""
    w = np.asarray(w, dtype=float)
    c = np.cumsum(w / w.sum(1, keepdims=True), 1)
    u = rng.random(w.shape[0])[:, None]
    return np.minimum((u > c).sum(1), w.shape[1] - 1)


def rank_to_cat(z, cum):
    """Map a latent score to ordered categories with exact target cumulative shares."""
    u = (np.argsort(np.argsort(z)) + 0.5) / len(z)
    return np.searchsorted(np.asarray(cum), u, side="left")


def trunc_normal(rng, mean, sd, lo, hi):
    x = mean + sd * rng.standard_normal(mean.shape)
    bad = (x < lo) | (x > hi)
    for _ in range(50):
        if not bad.any():
            break
        x[bad] = mean[bad] + sd[bad] * rng.standard_normal(bad.sum())
        bad = (x < lo) | (x > hi)
    return np.clip(x, lo, hi)


def sched(w):
    """Cumulative number of antenatal visits scheduled by week w (monthly to 28 wk,
    fortnightly 28-36, weekly afterwards; Brazilian Ministry of Health routine)."""
    w = np.asarray(w, dtype=float)
    return np.where(w <= 28, w / 4.0,
                    np.where(w <= 36, 7.0 + (w - 28) / 2.0, 11.0 + (w - 36)))


# Median birth weight (g) by completed gestational week, live births (approximate).
GA_TAB = np.array([22, 24, 26, 28, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43], float)
BW_TAB = np.array([500, 650, 850, 1100, 1420, 1800, 2050, 2300, 2550, 2780, 2980, 3150,
                   3280, 3380, 3460, 3520, 3540], float)

# Maternal age density (relative), Sao Paulo state births ~2019-2023.
AGE_PTS = np.array([11, 13, 15, 17, 19, 22, 26, 30, 33, 36, 39, 42, 45, 48, 52], float)
AGE_DEN = np.array([0.0002, 0.0012, 0.007, 0.019, 0.029, 0.039, 0.047, 0.050, 0.046,
                    0.034, 0.020, 0.0075, 0.0018, 0.0004, 0.00004])


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_pop, s_rec, s_ord = ss.spawn(3)
    rng = np.random.default_rng(s_pop)   # latent state, recorded truth, outcome
    rr = np.random.default_rng(s_rec)    # recording model (missingness, filling errors)
    ro = np.random.default_rng(s_ord)    # output row order
    P = n + 64                            # pregnancies (multiples add rows; truncated to n)

    # ---------------- 1. setting ----------------
    year = 2019 + cat_sample(rng, np.tile([0.214, 0.204, 0.199, 0.193, 0.190], (P, 1)))
    yr = year - 2019
    region = cat_sample(rng, np.tile([0.27, 0.20, 0.47, 0.06], (P, 1)))
    ses = np.array([0.20, -0.15, 0.05, -0.40])[region] + rng.standard_normal(P)
    private = rng.random(P) < expit(-0.80 + 1.35 * ses
                                    + np.array([0.15, 0.0, 0.0, -0.25])[region] - 0.04 * yr)

    # maternal age: Gaussian-copula on SES / payer, marginal from AGE density
    ages = np.arange(11, 53)
    den = np.interp(ages, AGE_PTS, AGE_DEN)
    cdf = np.cumsum(den / den.sum())
    zage = 0.40 * ses + 0.30 * private + 0.05 * yr + 0.86 * rng.standard_normal(P)
    u = (np.argsort(np.argsort(zage)) + 0.5) / P
    age = ages[np.minimum(np.searchsorted(cdf, u), len(ages) - 1)]

    # race / colour (1 white, 2 black, 3 amarela, 4 parda, 5 indigenous)
    base = np.array([[0.46, 0.11, 0.012, 0.415, 0.003],
                     [0.40, 0.11, 0.006, 0.480, 0.004],
                     [0.55, 0.08, 0.006, 0.360, 0.002],
                     [0.42, 0.09, 0.004, 0.480, 0.006]])[region]
    beta = np.array([0.45, -0.25, 0.50, -0.35, -0.40])
    raca = 1 + cat_sample(rng, base * np.exp(np.outer(ses, beta)))
    nonwhite = np.isin(raca, [2, 4, 5])

    # reproductive history
    frail = rng.standard_normal(P)  # obstetric frailty (prior losses, preterm tendency)
    mu = 0.115 * np.maximum(age - 15.5, 0.3) * np.exp(-0.30 * ses + 0.10 * (region == 3)
                                                      - 0.15 * private)
    G = rng.poisson(mu * rng.gamma(1.6, 1 / 1.6, P))
    G = np.minimum(np.minimum(G, np.maximum(age - 13, 0)), 18)
    L = rng.binomial(G, expit(-1.9 + 0.80 * frail + 0.03 * (age - 28)))
    B = G - L
    SB = rng.binomial(B, np.clip(0.008 * np.exp(0.6 * frail), 0, 0.2))
    tw_prev = rng.binomial(B, 0.012)
    p1 = expit(-0.45 + 1.7 * private + 0.30 * ses + 0.03 * (age - 28))
    V = np.zeros(P, int)
    C = np.zeros(P, int)
    last_cs = np.zeros(P, bool)
    for k in range(int(B.max()) if P else 0):
        act = B > k
        p = p1 if k == 0 else np.where(last_cs, 0.88, p1 * 0.40)
        cs = (rng.random(P) < p) & act
        C += cs
        V += act & ~cs
        last_cs = np.where(act, cs, last_cs)
    filvivo = B - SB + tw_prev
    filmort = L + SB

    # schooling (0..5), ordinal latent with exact SP-like marginal, then age caps
    zs = (0.85 * ses + 0.25 * private - 0.18 * nonwhite + 0.04 * yr
          + 0.06 * np.clip(age - 22, -8, 0) + 0.55 * rng.standard_normal(P))
    esc = rank_to_cat(zs, [0.003, 0.025, 0.20, 0.745, 0.815, 1.0])
    esc = np.where(age <= 14, np.minimum(esc, 2), esc)
    esc = np.where(age <= 17, np.minimum(esc, 3), esc)
    esc = np.where(age <= 20, np.minimum(esc, 4), esc)

    # marital status (1 single, 2 married, 3 widowed, 4 separated, 5 consensual union)
    a = age - 27.0
    lg = np.column_stack([
        np.zeros(P),
        -0.65 + 0.45 * ses + 0.10 * np.clip(a, -12, 10) - 1.6 * (age < 18) + 0.3 * private,
        -6.0 + 0.09 * a,
        -4.0 + 0.09 * a,
        -0.40 + 0.03 * np.clip(a, -12, 10) - 0.10 * ses + 0.20 * (region == 3) + 0.2 * (G > 0),
    ])
    estciv = 1 + cat_sample(rng, np.exp(lg))
    single = estciv == 1

    # body size
    bmi_z = 0.03 * (age - 28) - 0.18 * ses + 0.10 * (G >= 2) + 0.97 * rng.standard_normal(P)
    height_z = 0.30 * ses - 0.15 * (raca == 3) + 0.95 * rng.standard_normal(P)

    # clinical subtypes
    smoke = rng.random(P) < expit(-2.85 - 0.50 * ses + 0.45 * single + 0.25 * (region == 0)
                                  - 1.0 * (raca == 3) + 0.25 * (G >= 3))
    heavy = smoke & (rng.random(P) < expit(-2.1 - 0.6 * ses + 0.4 * (region == 0)))
    diab = rng.random(P) < expit(-2.55 + 0.07 * (age - 28) + 0.6 * bmi_z + 0.4 * (raca == 3))
    art = rng.random(P) < expit(-6.3 + 0.22 * (age - 30) + 0.8 * ses + 1.4 * private
                                + 0.5 * (G == 0))
    p_tw = (0.0062 * np.exp(0.04 * (age - 28)) * (1 + 0.06 * np.minimum(G, 5))
            * np.where(raca == 2, 1.15, 1.0))
    uu = rng.random(P)
    nfet = np.where(art,
                    np.where(uu < 0.012, 3, np.where(uu < 0.18, 2, 1)),
                    np.where(uu < 0.00012, 3, np.where(uu < 0.00012 + p_tw, 2, 1)))
    mult = nfet > 1
    htn = rng.random(P) < expit(-2.75 + 0.05 * np.maximum(age - 30, 0)
                                + 0.08 * np.maximum(age - 35, 0) + 0.35 * (G == 0)
                                + 0.35 * (raca == 2) + 0.55 * bmi_z + 0.3 * diab + 0.8 * mult)
    pe = htn & (rng.random(P) < 0.22 + 0.10 * mult)        # severe / early pre-eclampsia
    htn_mild = htn & ~pe
    syph = rng.random(P) < expit(-3.9 - 0.6 * ses + 1.0 * heavy + 0.35 * (age < 20)
                                 + 0.4 * single - 1.3 * private)

    # ---------------- 3a. gestational age ----------------
    inc = (0.55 * (age < 18) + 0.20 * ((age >= 18) & (age < 20)) + 0.20 * (age >= 35)
           + 0.30 * (age >= 40) + 0.50 * smoke + 0.70 * heavy + 0.55 * htn_mild + 1.9 * pe
           + 0.35 * diab + 0.65 * syph + 0.45 * frail - 0.12 * ses + 0.15 * (raca == 2)
           + 0.12 * single + 0.20 * private + 0.30 * art + 0.10 * (G == 0)
           + 0.25 * (bmi_z < -1.3))
    lp = np.where(nfet == 1, logit(0.045) + inc,
                  np.where(nfet == 2, logit(0.55) + 0.5 * inc, logit(0.93) + 0.3 * inc))
    preterm = rng.random(P) < expit(lp)
    wts = np.tile([0.71, 0.12, 0.11, 0.06], (P, 1))
    wts[nfet == 2] = [0.62, 0.18, 0.13, 0.07]
    wts[pe | heavy] = [0.45, 0.22, 0.22, 0.11]
    wts[nfet == 3] = [0.35, 0.30, 0.25, 0.10]
    band = cat_sample(rng, wts)
    lo = np.array([34.0, 32.0, 28.0, 22.0])[band]
    hi = np.array([37.0, 34.0, 32.0, 28.0])[band]
    ga_pt = lo + (hi - lo) * rng.random(P) * 0.999
    tmean = np.where(private, 38.6, 39.3) - 0.4 * (htn | diab)
    tsd = np.where(private, 0.75, 1.10)
    thi = np.where(private, 41.5, 42.3)
    ga_t = trunc_normal(rng, tmean, tsd, 37.0, 42.3)
    ga_t = np.minimum(ga_t, thi)
    ga_t = np.where(nfet == 2, 37.0 + 1.6 * rng.random(P), ga_t)
    ga_t = np.where(nfet == 3, 37.0 + 0.5 * rng.random(P), ga_t)
    ga = np.where(preterm, ga_pt, ga_t)

    # ---------------- 2b. antenatal care ----------------
    out_hosp_lat = rng.random(P)
    nocare = rng.random(P) < expit(-5.4 - 0.6 * ses + 2.4 * heavy + 0.5 * smoke
                                   + 0.5 * (age < 18) + 0.35 * single - 1.6 * private
                                   + 0.25 * (G >= 4))
    zm = (-0.5 * ses - 0.55 * private + 0.35 * (age < 20) + 0.15 * (G >= 3) + 0.8 * heavy
          + 0.3 * smoke + 0.25 * single + 0.25 * (region == 3) - 0.5 * art - 0.05 * yr
          + 0.08 * ((year == 2020) | (year == 2021)) + rng.standard_normal(P))
    mes = 1 + rank_to_cat(zm, [0.22, 0.58, 0.82, 0.905, 0.945, 0.968, 0.985, 0.996, 1.0])
    sw = np.maximum(4.35 * (mes - 1) + 4.35 * rng.random(P), 4.5)
    nocare = nocare | (sw >= ga - 0.3)
    highrisk = htn | diab | mult | art
    adh = 0.76 * np.exp(0.10 * ses + 0.15 * private + 0.18 * highrisk - 0.45 * heavy
                        - 0.15 * smoke - 0.10 * (region == 3) - 0.08 * (year == 2020)
                        - 0.04 * (year == 2021) + 0.22 * rng.standard_normal(P))
    lam = adh * np.maximum(sched(ga) - sched(sw), 0)
    visits = np.minimum(1 + rng.poisson(lam), 40)
    visits = np.where(nocare, 0, visits)
    mes = np.where(nocare, 0, mes)
    out_hosp = out_hosp_lat < expit(-5.8 + 1.6 * heavy + 1.3 * nocare - 0.3 * ses
                                    + 0.3 * (G >= 3) - 1.0 * private)

    # ---------------- 3b. babies and birth weight ----------------
    pid = np.repeat(np.arange(P), nfet)
    order = np.concatenate([np.arange(k) for k in nfet]) if P else np.zeros(0, int)
    pid, order = pid[:n], order[:n]
    nb = len(pid)
    zp = rng.standard_normal(P)
    zb = rng.standard_normal(nb)
    sex = np.where(rng.random(nb) < 0.512, 1.0, -1.0)
    g = ga[pid]
    eff = (-0.45 * smoke - 0.30 * heavy - 0.35 * htn_mild - 0.95 * pe + 0.32 * diab
           + 0.22 * bmi_z + 0.28 * height_z - 0.15 * (G == 0) + 0.05 * np.minimum(B, 4)
           - 0.12 * (age < 18) - 0.10 * (age >= 40) - 0.12 * (raca == 2) - 0.05 * (raca == 3)
           + 0.06 * ses - 0.20 * syph)
    multeff = np.where(nfet == 2, -0.25 - 0.07 * np.maximum(ga - 32, 0),
                       np.where(nfet == 3, -0.45 - 0.09 * np.maximum(ga - 30, 0), 0.0))
    z = (eff + multeff)[pid] + 0.145 * sex + 0.92 * (0.7 * zp[pid] + 0.714 * zb)
    cv = 0.12 + 0.004 * np.maximum(37 - g, 0)
    bw = np.clip(np.interp(g, GA_TAB, BW_TAB) * (1 + cv * z), 280, 5800)
    outcome = (bw < 2500).astype(int)

    # ---------------- 4. recording model (separate stream rr) ----------------
    stratum = region * 2 + private.astype(int)
    share = np.bincount(stratum, minlength=8) / max(P, 1)
    nfac = np.maximum(5, np.round(700 * share)).astype(int)
    fac_off = np.concatenate([[0], np.cumsum(nfac)])
    F = int(fac_off[-1])
    fac_qual = rr.standard_normal(F)
    fac_zero = rr.random(F) < 0.30          # habit: zeros in reproductive history left blank
    fac_race = 0.9 * rr.standard_normal(F)  # habit: race not asked
    fac_curr = rr.random(F) < 0.07          # habit: current pregnancy counted in qtdgestant
    fac = np.zeros(P, int)
    for s in range(8):
        idx = np.flatnonzero(stratum == s)
        if len(idx) == 0:
            continue
        w = 1.0 / np.arange(1, nfac[s] + 1) ** 0.8   # few large maternity hospitals
        fac[idx] = fac_off[s] + cat_sample(rr, np.tile(w, (len(idx), 1)))

    year_eff = np.array([0.10, 0.20, 0.20, -0.05, -0.15])[yr]
    reg_eff = np.array([0.10, 0.15, -0.15, 0.35])[region]
    d = rr.standard_normal(P)              # form filler diligence (shared by co-twins)
    bs, bo, bp = rr.standard_normal((3, P))  # section-level latents
    common_p = (-0.55 * fac_qual[fac] - 0.45 * d + year_eff + reg_eff - 0.22 * ses
                + 0.5 * heavy + 0.25 * (ga < 32) + 1.6 * out_hosp)

    # filling errors (pregnancy level, so co-twins share them)
    gest_rec = G + ((fac_curr[fac] & (rr.random(P) < 0.6)) | (rr.random(P) < 0.01))
    filvivo_rec = filvivo + (rr.random(P) < 0.012)

    def prow(x):
        return x[pid]

    cm = prow(common_p)
    habit = prow(fac_zero[fac]).astype(float)
    U = lambda: rr.random(nb)
    soc_skip = U() < expit(-6.2 + cm)
    obs_skip = U() < expit(-5.0 + cm + 0.4 * prow(G == 0))
    pre_skip = U() < expit(-6.0 + cm)
    priv_r = prow(private).astype(float)
    yr_r = prow(yr)

    def zero_term(v, a0, a1):
        return np.where(prow(v) == 0, a0 + a1 * habit, 0.0)

    miss = {}
    miss["idade_mae"] = U() < expit(-9.5 + 0.5 * cm)
    miss["estado_civil"] = soc_skip | (U() < expit(-4.8 + cm + 0.6 * prow(bs)))
    miss["escolaridade"] = soc_skip | (U() < expit(-4.4 + cm + 0.45 * priv_r + 0.6 * prow(bs)))
    miss["raca"] = soc_skip | (U() < expit(-3.7 + cm + prow(fac_race[fac]) + 0.35 * priv_r
                                           - 0.12 * yr_r + 0.4 * prow(bs)))
    ob = 0.8 * prow(bo)
    miss["qtdfilvivo"] = obs_skip | (U() < expit(-5.0 + cm + ob + zero_term(filvivo_rec, 0.8, 1.2)))
    miss["qtdfilmort"] = obs_skip | (U() < expit(-4.4 + cm + ob + zero_term(filmort, 0.9, 1.7)))
    miss["qtdgestant"] = obs_skip | (U() < expit(-5.2 + cm + ob + zero_term(gest_rec, 0.5, 0.9)))
    miss["qtdpartnor"] = obs_skip | (U() < expit(-4.8 + cm + ob + zero_term(V, 0.7, 1.3)))
    miss["qtdpartces"] = obs_skip | (U() < expit(-4.8 + cm + ob + zero_term(C, 0.7, 1.3)))
    miss["gravidez_multipla"] = U() < expit(-7.0 + 0.6 * cm)
    nocare_r = prow(nocare)
    miss["consultas_prenatal"] = pre_skip | (U() < expit(-5.0 + cm + 0.5 * prow(bp)
                                                         + 0.8 * nocare_r))
    miss["mes_inicio_prenatal"] = (pre_skip | nocare_r
                                   | (miss["consultas_prenatal"] & (U() < 0.7))
                                   | (U() < expit(-3.4 + cm + 0.6 * prow(bp) + 0.25 * priv_r
                                                  - 0.12 * yr_r)))

    # co-twins: same filler usually copies the first declaration
    first = np.full(P, -1)
    f0 = np.flatnonzero(order == 0)
    first[pid[f0]] = f0
    copy = (order > 0) & (U() < 0.85)
    for k in miss:
        m = miss[k]
        m[copy] = m[first[pid[copy]]]

    vals = {
        "idade_mae": prow(age), "estado_civil": prow(estciv), "escolaridade": prow(esc),
        "raca": prow(raca), "qtdfilvivo": prow(filvivo_rec), "qtdfilmort": prow(filmort),
        "qtdgestant": prow(gest_rec), "qtdpartnor": prow(V), "qtdpartces": prow(C),
        "gravidez_multipla": prow(mult).astype(int), "consultas_prenatal": prow(visits),
        "mes_inicio_prenatal": prow(mes), "outcome": outcome,
    }
    perm = ro.permutation(nb)
    rows = []
    for i in perm:
        rows.append(["" if (c in miss and miss[c][i]) else str(int(vals[c][i])) for c in COLS])
    return rows


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N output.csv")
    n = int(sys.argv[1])
    rows = simulate(n)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


if __name__ == "__main__":
    main()
