"""Knowledge-only simulator: live births to mothers resident in Sao Paulo state,
SINASC 2019-2023, outcome = low birth weight (< 2500 g), predictors known before delivery.

Usage: python simulador.py N saida.csv

Structure
  1. Setting latents: year, region of residence, service type, hospital (with its own
     recording-quality effect), socioeconomic position (SES).
  2. Mother latents: age, parity history, clinical risk states (hypertensive disorder,
     smoking/substance use, infection), care engagement, multiple pregnancy.
  3. Unrecorded perinatal latents: gestational age at delivery and fetal growth;
     birth weight = f(GA, growth). Outcome = birth weight < 2500 g.
  4. Recorded variables (antenatal visits are truncated by the delivery date, start month
     of care depends on engagement, etc.).
  5. Recording model (separate RNG stream): field- and section-level blanking as a function
     of hospital, service type, region, year and patient state; plus a small rate of
     hospital-specific recording practice errors.

Only numpy + standard library. Fixed seeds, deterministic output.
"""
import csv
import sys

import numpy as np

SEED_MAIN = 20240611
SEED_RECORD = 99173

COLUMNS = ["idade_mae", "estado_civil", "escolaridade", "raca", "qtdfilvivo", "qtdfilmort",
           "qtdgestant", "qtdpartnor", "qtdpartces", "gravidez_multipla",
           "consultas_prenatal", "mes_inicio_prenatal", "outcome"]


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def categorical(rng, probs):
    """probs: (n, k) row-normalised -> index per row."""
    c = np.cumsum(probs, axis=1)
    c /= c[:, -1:]
    u = rng.random(probs.shape[0])[:, None]
    return (u > c).sum(axis=1)


# ---------------------------------------------------------------------------------------
# Hospitals (setting)
# ---------------------------------------------------------------------------------------
REGIONS = 4          # 0 capital, 1 rest of metro area, 2 interior, 3 coast / Vale do Ribeira
REGION_P = np.array([0.27, 0.22, 0.44, 0.07])
REGION_SES = np.array([0.10, -0.20, 0.05, -0.25])
# service types: 0 private / supplementary, 1 large public (reference, teaching), 2 small public
HOSP_PER_CELL = np.array([[60, 30, 25],
                          [30, 25, 40],
                          [90, 45, 140],
                          [12, 6, 20]])


def build_hospitals(rng):
    reg, typ, w = [], [], []
    for r in range(REGIONS):
        for t in range(3):
            n = HOSP_PER_CELL[r, t]
            reg += [r] * n
            typ += [t] * n
            size_sd = 0.9 if t != 1 else 0.6
            w += list(rng.lognormal(0.0, size_sd, n) * (2.5 if t == 1 else 1.0))
    return np.array(reg), np.array(typ), np.array(w)


# ---------------------------------------------------------------------------------------
# Birth weight reference (approximate median by completed GA, singleton, mixed sex, grams)
# ---------------------------------------------------------------------------------------
GA_KNOTS = np.array([22, 24, 26, 28, 30, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43], float)
BW_MED = np.array([500, 660, 880, 1150, 1450, 1800, 2250, 2480, 2720, 2940, 3130, 3280,
                   3390, 3480, 3530, 3560], float)


def simulate(n_rows):
    rng = np.random.default_rng(SEED_MAIN)
    rrng = np.random.default_rng(SEED_RECORD)   # recording model stream

    h_reg, h_typ, h_w = build_hospitals(rng)
    n_h = len(h_reg)

    # pregnancies: draw more than needed, expand multiples to babies, truncate
    n_p = int(n_rows * 1.0) + 50

    # ---------------- setting -----------------
    year = 2019 + categorical(rng, np.tile([0.215, 0.205, 0.197, 0.195, 0.188], (n_p, 1)))
    region = categorical(rng, np.tile(REGION_P, (n_p, 1)))
    ses = rng.normal(REGION_SES[region], 1.0)

    # ---------------- mother age -----------------
    # right-skewed age, older with higher SES; secular ageing over 2019-2023
    age_c = 26.2 + 2.6 * ses + 0.15 * (year - 2019) + rng.normal(0, 4.7, n_p) \
        + rng.gamma(2.6, 1.9, n_p) - 2.5
    # biological floor: the left tail is steeper than the right (few births under 15)
    age_c = np.where(age_c < 17.5, 17.5 - (17.5 - age_c) * 0.55, age_c)
    age = np.clip(np.floor(age_c), 11, 53).astype(int)

    # service type: private more likely with SES and age
    p_priv = logistic(-0.75 + 1.45 * ses + 0.04 * (age - 28) + np.array([0.25, -0.2, 0.0, -0.3])[region])
    priv = rng.random(n_p) < p_priv
    p_large = np.array([0.55, 0.40, 0.35, 0.30])[region]
    svc = np.where(priv, 0, np.where(rng.random(n_p) < p_large, 1, 2))
    nonhosp = rng.random(n_p) < logistic(-5.4 - 0.5 * ses + 0.6 * (region == 3))
    hosp = np.full(n_p, -1)
    for r in range(REGIONS):
        for t in range(3):
            idx = np.where((region == r) & (svc == t) & ~nonhosp)[0]
            cand = np.where((h_reg == r) & (h_typ == t))[0]
            if len(idx):
                pw = h_w[cand] / h_w[cand].sum()
                hosp[idx] = cand[categorical(rng, np.tile(pw, (len(idx), 1)))]

    # ---------------- social: marital status, schooling, race -----------------
    teen = age < 20
    a = (age - 28) / 6.0
    # columns: 1 single, 2 married, 3 widowed, 4 separated, 5 consensual union
    lm = np.stack([
        np.zeros(n_p) + 0.6 * teen - 0.1 * a,
        -0.35 + 0.75 * ses + 0.55 * a - 1.4 * teen,
        -5.6 + 0.4 * a,
        -3.9 + 0.5 * a,
        -0.45 - 0.25 * ses + 0.05 * a - 0.2 * teen + np.array([0.1, 0.25, 0.0, 0.2])[region],
    ], axis=1)
    est_civ = categorical(rng, np.exp(lm)) + 1

    lat_s = 1.05 * ses + 0.25 * np.clip(a, -2, 1.5) + rng.normal(0, 0.75, n_p)
    cuts = np.array([-3.6, -2.4, -1.2, 0.85, 1.1])
    esc = (lat_s[:, None] > cuts[None, :]).sum(axis=1)
    esc = np.where((age < 17) & (esc > 2), 2, esc)
    esc = np.where((age < 19) & (esc > 3), 3, esc)
    esc = np.where((age < 22) & (esc > 4), 4, esc)

    # race: 1 white, 2 black, 3 amarela, 4 parda, 5 indigenous
    lr = np.stack([
        0.35 + 0.55 * ses + np.array([0.0, -0.2, 0.25, -0.15])[region],
        -1.65 - 0.15 * ses + np.array([0.15, 0.1, -0.1, 0.1])[region],
        -4.0 + 0.6 * ses + np.array([0.6, 0.1, -0.1, 0.6])[region],
        np.zeros(n_p) - 0.15 * ses,
        -6.6 + np.array([0.0, 0.0, 0.0, 1.5])[region],
    ], axis=1)
    raca = categorical(rng, np.exp(lr)) + 1
    black = raca == 2

    # ---------------- obstetric history -----------------
    nullip = rng.random(n_p) < logistic(-0.25 - 0.19 * (age - 27) + 0.35 * ses)
    lam = np.exp(-1.0 + 0.065 * (age - 27) - 0.4 * ses)
    deliv = np.where(nullip, 0, 1 + rng.poisson(lam))
    deliv = np.minimum(deliv, np.maximum(0, (age - 13) // 1.3).astype(int))
    deliv = np.clip(deliv, 0, 14)
    abort_lam = 0.10 + 0.014 * np.maximum(age - 18, 0) + 0.04 * deliv - 0.02 * ses \
        + 0.10 * (rng.random(n_p) < 0.04)  # small group of recurrent loss
    abort = rng.poisson(np.maximum(abort_lam, 0.02))
    abort = np.clip(abort, 0, 8)
    still = rng.binomial(deliv, 0.009 + 0.004 * (ses < -1))
    twins_prev = rng.binomial(deliv, 0.012)
    filvivo = deliv - still + twins_prev
    filmort = abort + still
    gestant = deliv + abort
    # previous caesareans: propensity by SES / private, strong repetition
    pc = logistic(-0.35 + 0.9 * ses + 1.3 * priv + 0.03 * (age - 28))
    partces = np.zeros(n_p, int)
    prev_c = np.zeros(n_p, bool)
    for k in range(int(deliv.max())):
        act = deliv > k
        p_k = np.where(prev_c, 0.86, np.where(k == 0, pc, pc * 0.45))
        c = act & (rng.random(n_p) < p_k)
        partces += c
        prev_c = prev_c | c
    partnor = deliv - partces

    # ---------------- clinical latents -----------------
    older = age >= 35
    p_twin = logistic(-4.9 + 0.05 * np.clip(age - 25, -8, 15) + 0.25 * ses
                      + 0.55 * (age >= 38) * priv + 0.2 * (deliv >= 1))
    mult = rng.random(n_p) < p_twin
    n_babies = np.where(mult, np.where(rng.random(n_p) < 0.015, 3, 2), 1)

    hyp = rng.random(n_p) < logistic(-2.75 + 0.045 * (age - 28) + 0.55 * older + 0.45 * nullip
                                     + 0.3 * black + 0.7 * mult - 0.1 * ses)
    hyp_sev = hyp & (rng.random(n_p) < 0.3)   # preeclampsia with severe features / HELLP
    smoke = rng.random(n_p) < logistic(-2.8 - 0.55 * ses + 0.3 * teen + 0.35 * (est_civ == 1)
                                       + 0.15 * np.minimum(deliv, 4))
    infec = rng.random(n_p) < logistic(-2.4 - 0.35 * ses + 0.3 * teen)
    diab = rng.random(n_p) < logistic(-2.6 + 0.07 * (age - 28))   # gestational/pregestational

    covid = (year == 2020) | (year == 2021)
    engage = 0.55 * ses - 0.35 * teen - 0.35 * smoke - 0.12 * np.minimum(deliv, 5) \
        + 0.25 * nullip - 0.15 * covid + 0.2 * priv + rng.normal(0, 0.9, n_p)

    # ---------------- gestational age at delivery -----------------
    lp = (-2.45 + 0.30 * teen + 0.35 * (age < 16) + 0.25 * older - 0.12 * ses
          + 0.85 * hyp + 0.9 * hyp_sev + 0.45 * smoke + 0.40 * infec + 0.15 * diab
          + 0.25 * (abort >= 1) + 0.35 * (abort >= 2) + 0.6 * (still >= 1)
          + 0.12 * black - 0.18 * engage + 0.10 * priv + 0.08 * covid
          + 2.35 * mult + 0.8 * (n_babies == 3))
    preterm = rng.random(n_p) < logistic(lp)
    # preterm depth: 0 late (34-36.9), 1 moderate (32-33.9), 2 very (28-31.9), 3 extreme (<28)
    deep = 0.6 * hyp_sev + 0.4 * infec + 0.4 * (abort >= 2) + 0.4 * mult + 0.3 * (age < 16) \
        + rng.normal(0, 1, n_p)
    band = np.digitize(deep, [0.85, 1.55, 2.15])
    lo = np.array([34.0, 32.0, 28.0, 22.5])[band]
    hi = np.array([37.0, 34.0, 32.0, 28.0])[band]
    ga_pre = lo + (hi - lo) * rng.beta(1.6, 1.0, n_p)
    term_mu = 39.15 - 0.6 * priv - 0.25 * (partces >= 1) - 1.3 * mult - 0.3 * diab
    ga_term = np.clip(rng.normal(term_mu, 1.05), 37.0, 42.9)
    ga = np.where(preterm, ga_pre, ga_term)

    # ---------------- fetal growth / birth weight -----------------
    # growth z per pregnancy plus per-baby deviations (discordance in multiples)
    gz_preg = (-0.12 * nullip + 0.08 * np.minimum(deliv, 3) - 0.40 * smoke - 0.35 * hyp
               - 0.30 * hyp_sev - 0.20 * (age < 17) - 0.10 * (age >= 40) + 0.12 * ses
               - 0.10 * black - 0.18 * (raca == 3) - 0.08 * infec + 0.25 * diab
               - 0.07 * (engage < -1.2) - 0.15 * (still >= 1)
               + rng.normal(0, 0.8, n_p))
    mult_pen = np.where(mult, np.clip((ga - 29.0) / 7.0, 0, 1) * (0.75 + 0.35 * (n_babies == 3)), 0.0)

    # ---------------- antenatal care -----------------
    no_care = rng.random(n_p) < logistic(-5.3 - 0.85 * engage + 0.5 * smoke + 0.4 * nonhosp)
    ms = 1 + np.floor(np.exp(rng.normal(0.15 - 0.42 * engage + 0.25 * teen, 0.58)))
    ms = np.clip(ms, 1, 9)
    ms = np.minimum(ms, np.maximum(1, np.floor(ga / 4.35)))
    ws = 4.35 * (ms - 0.5)

    def sched(w):
        w = np.asarray(w, float)
        return np.minimum(w, 28) / 4.35 + np.clip(w - 28, 0, 8) / 2.0 + np.clip(w - 36, 0, 8)

    adher = np.clip(0.84 + 0.10 * engage + 0.12 * hyp + 0.08 * diab + 0.06 * mult, 0.25, 1.25)
    exp_vis = 1.0 + adher * np.maximum(sched(ga) - sched(ws), 0)
    vis = rng.poisson(exp_vis * rng.gamma(16.0, 1 / 16.0, n_p))
    vis = np.clip(vis, 1, 40)
    vis = np.where(no_care, 0, vis)

    # ---------------- expand to babies -----------------
    rep = np.repeat(np.arange(n_p), n_babies)[:n_rows]
    nb = len(rep)
    female = rng.random(nb) < 0.488
    gz = gz_preg[rep] - 0.14 * female + rng.normal(0, 0.45 * mult[rep] + 0.15, nb) - mult_pen[rep]
    med = np.interp(ga[rep], GA_KNOTS, BW_MED)
    bw = med * np.exp(0.125 * gz)
    lbw = (bw < 2500).astype(int)

    P = dict(age=age, est_civ=est_civ, esc=esc, raca=raca, filvivo=filvivo, filmort=filmort,
             gestant=gestant, partnor=partnor, partces=partces, mult=mult.astype(int),
             vis=vis, ms=ms.astype(int), no_care=no_care, ses=ses, region=region,
             svc=svc, nonhosp=nonhosp, hosp=hosp, year=year, ga=ga, deliv=deliv, teen=teen)
    B = {k: v[rep] for k, v in P.items()}

    # =========================================================================
    # Recording model (separate stream rrng)
    # =========================================================================
    # hospital-level completeness effects per form section (log-odds of blank)
    h_mom = rrng.normal(0, 0.7, n_h)
    h_obs = rrng.normal(0, 0.9, n_h)
    h_pre = rrng.normal(0, 0.8, n_h)
    h_count_current = rrng.random(n_h) < 0.07   # practice: counts current pregnancy in qtdgestant
    h_zero_blank = rrng.normal(0, 0.8, n_h)      # practice: leaves zero counts blank

    hb = B["hosp"]
    has_h = hb >= 0
    hsafe = np.where(has_h, hb, 0)
    nh = B["nonhosp"]

    def heff(arr, nonhosp_val):
        return np.where(has_h, arr[hsafe], nonhosp_val)

    setting = (np.array([-0.10, 0.20, -0.15, 0.30])[B["region"]]
               + np.select([B["year"] == 2019, B["year"] == 2020, B["year"] == 2021,
                            B["year"] == 2023], [0.10, 0.20, 0.20, -0.10], 0.0))
    svc_eff = np.array([-0.15, 0.0, 0.35])[B["svc"]]
    patient = -0.22 * B["ses"] + 0.35 * (B["ga"] < 30) + 0.15 * B["teen"]
    base_off = setting + svc_eff + patient + 1.6 * nh

    # pregnancy-level section shocks shared by co-twins (same clerk, copied form)
    u_mom_p = rrng.normal(0, 0.6, n_p)[rep]
    u_obs_p = rrng.normal(0, 0.7, n_p)[rep]
    u_pre_p = rrng.normal(0, 0.6, n_p)[rep]

    def blank(lo):
        return rrng.random(nb) < logistic(lo)

    out = {}
    out["idade_mae"] = np.where(blank(-8.6 + 0.5 * base_off), -1, B["age"])

    mom_off = base_off + heff(h_mom, 0.8) + u_mom_p
    out["estado_civil"] = np.where(blank(-4.7 + mom_off), -1, B["est_civ"])
    out["escolaridade"] = np.where(blank(-4.25 + mom_off - 0.15 * B["ses"]), -1, B["esc"])
    race_off = mom_off + 0.35 * (B["svc"] == 0)        # race historically worse in private
    out["raca"] = np.where(blank(-4.05 + race_off), -1, B["raca"])

    obs_off = base_off + heff(h_obs, 1.0) + u_obs_p
    zb = heff(h_zero_blank, 0.6)
    block = blank(-4.4 + obs_off)                        # whole history block left blank
    pair = rrng.normal(0, 0.8, nb)                       # partnor/partces filled together

    def obs_field(val, base, zero_add, extra=0.0):
        lo = base + obs_off + extra + (val == 0) * (zero_add + zb)
        return np.where(block | blank(lo), -1, val)

    gest_rec = B["gestant"] + (heff(h_count_current.astype(float), 0.0) > 0.5) \
        * (rrng.random(nb) < 0.8)
    out["qtdfilvivo"] = obs_field(B["filvivo"], -5.1, 0.9)
    out["qtdfilmort"] = obs_field(B["filmort"], -3.6, 1.1)
    out["qtdgestant"] = obs_field(gest_rec, -4.4, 0.7)
    nul = B["deliv"] == 0
    out["qtdpartnor"] = obs_field(B["partnor"], -4.5, 0.8, pair + 0.4 * nul)
    out["qtdpartces"] = obs_field(B["partces"], -4.5, 0.8, pair + 0.4 * nul)

    pre_off = base_off + heff(h_pre, 0.9) + u_pre_p
    out["gravidez_multipla"] = np.where(blank(-6.8 + 0.6 * pre_off), -1, B["mult"])
    out["consultas_prenatal"] = np.where(blank(-4.5 + pre_off), -1, B["vis"])
    ms_blank = blank(-3.4 + pre_off + 0.25 * (B["vis"] <= 3)) | B["no_care"]
    out["mes_inicio_prenatal"] = np.where(ms_blank, -1, B["ms"])
    out["outcome"] = lbw
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    out = simulate(n)
    cols = [np.asarray(out[c]).astype(int) for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow(["" if (c[i] < 0 and name != "outcome") else int(c[i])
                        for c, name in zip(cols, COLUMNS)])


if __name__ == "__main__":
    main()
