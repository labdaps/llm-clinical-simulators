"""Knowledge-only simulator: visceral leishmaniasis cases notified to SINAN (Brazil, 2007-2019),
outcome = death from VL (1) vs cure (0).

Uso: python simulador.py N saida.csv

Structure
  1. Latents: notification year, macro-region, type of notifying service, age-group case mix
     (infant / young child / school age / young adult / middle age / elderly), social
     vulnerability, child malnutrition, adult comorbidity (alcohol / liver disease / other),
     HIV infection, duration of illness before diagnosis, and a latent clinical severity.
  2. Recorded variables conditional on the latents (demographics, the 11 clinical items of the
     SINAN LV investigation form).
  3. Outcome: logistic function of latent state and of the true clinical signs.
  4. Recording model (separate random stream): a per-form completeness latent, a whole-block
     blank of the clinical-signs section, field-level blanks that are more frequent when the
     sign is absent ("only ticked what was present"), and separate models for race and HIV.

Everything (rates, distributions, effects) is the author's own assumption; no real data used.
"""
import csv
import sys

import numpy as np

SEED = 20070101

HEADER = [
    "idade", "sexo_masc", "raca", "regiao", "febre", "fraqueza", "edema", "emagrecimento",
    "tosse_diarreia", "palidez", "esplenomegalia", "quadro_infeccioso", "hemorragia",
    "hepatomegalia", "ictericia", "coinfeccao_hiv", "outcome",
]

SIGNS = ["febre", "fraqueza", "edema", "emagrecimento", "tosse_diarreia", "palidez",
         "esplenomegalia", "quadro_infeccioso", "hemorragia", "hepatomegalia", "ictericia"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(np.int64)


def cat_rows(rng, probs):
    """Sample one category per row from a (n, k) probability matrix."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    c = probs.cumsum(axis=1)
    u = rng.random((probs.shape[0], 1))
    return (u > c).sum(axis=1).clip(0, probs.shape[1] - 1)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_rec = ss.spawn(2)
    rng = np.random.default_rng(s_lat)    # latent + clinical + outcome stream
    rr = np.random.default_rng(s_rec)     # recording (missingness) stream

    # ---------------- 1. latent context ----------------
    years = np.arange(2007, 2020)
    yw = np.array([3.6, 3.9, 3.7, 3.5, 3.9, 3.1, 3.3, 3.5, 3.4, 3.3, 4.2, 3.5, 2.6])
    year = rng.choice(years, size=n, p=yw / yw.sum())
    t = (year - 2007) / 12.0                       # 0..1 over the period

    # macro-region: 1 N, 2 NE, 3 SE, 4 S, 5 CW. NE dominant, slow shift toward N/SE/CW.
    reg_base = np.array([0.16, 0.60, 0.14, 0.003, 0.097])
    reg_trend = np.array([0.03, -0.07, 0.03, 0.003, 0.007])
    rp = reg_base[None, :] + t[:, None] * reg_trend[None, :]
    regiao = cat_rows(rng, rp) + 1
    rN, rNE, rSE, rS, rCW = [(regiao == k).astype(float) for k in range(1, 6)]

    # notifying service: 1 = reference / larger hospital, 0 = small municipal unit
    p_ref = 0.42 + 0.18 * rSE + 0.08 * rCW + 0.15 * rS - 0.08 * rN + 0.10 * t
    servico_ref = bern(rng, np.clip(p_ref, 0.05, 0.95))

    # age-group case mix: 0 <1y, 1 1-4y, 2 5-14y, 3 15-39y, 4 40-59y, 5 60+
    base_age = {
        1: [0.10, 0.30, 0.17, 0.24, 0.13, 0.06],
        2: [0.10, 0.28, 0.16, 0.24, 0.15, 0.07],
        3: [0.06, 0.17, 0.10, 0.31, 0.24, 0.12],
        4: [0.05, 0.12, 0.08, 0.33, 0.28, 0.14],
        5: [0.06, 0.18, 0.10, 0.32, 0.23, 0.11],
    }
    A = np.array([base_age[int(r)] for r in regiao])
    shift = np.array([-0.55, -0.55, -0.35, 0.25, 0.35, 0.40])  # children share falls over time
    A = A * np.exp(t[:, None] * shift[None, :])
    agrp = cat_rows(rng, A)

    idade = np.zeros(n)
    m = agrp == 0
    months = rng.choice(np.arange(1, 12), size=m.sum(),
                        p=np.array([1, 2, 4, 6, 8, 9, 10, 10, 10, 10, 10.0]) / 80.0)
    idade[m] = np.round(months / 12.0, 2)
    m = agrp == 1
    idade[m] = rng.choice([1, 2, 3, 4], size=m.sum(), p=[0.36, 0.28, 0.20, 0.16])
    m = agrp == 2
    w = np.linspace(1.6, 0.6, 10)
    idade[m] = rng.choice(np.arange(5, 15), size=m.sum(), p=w / w.sum())
    m = agrp == 3
    idade[m] = rng.integers(15, 40, size=m.sum())
    m = agrp == 4
    idade[m] = rng.integers(40, 60, size=m.sum())
    m = agrp == 5
    idade[m] = np.minimum(60 + np.floor(rng.exponential(8.0, size=m.sum())), 98)

    child = (agrp <= 2).astype(float)
    infant = (agrp == 0).astype(float)
    adult = (agrp >= 3).astype(float)
    elderly = (agrp == 5).astype(float)
    midage = (agrp == 4).astype(float)

    p_male = np.select([agrp <= 2, agrp == 3, agrp == 4], [0.52, 0.70, 0.74], 0.66)
    sexo = bern(rng, p_male)

    # social vulnerability (higher in N/NE, small units)
    vul = rng.normal(0, 1, n) + 0.35 * rN + 0.30 * rNE - 0.25 * rSE - 0.4 * rS + 0.2 * (1 - servico_ref)

    # race/colour, conditional on region and vulnerability
    race_base = {
        1: [0.10, 0.06, 0.01, 0.79, 0.04],
        2: [0.12, 0.08, 0.01, 0.78, 0.01],
        3: [0.28, 0.12, 0.01, 0.59, 0.002],
        4: [0.70, 0.07, 0.01, 0.21, 0.01],
        5: [0.20, 0.08, 0.01, 0.67, 0.04],
    }
    R = np.array([race_base[int(r)] for r in regiao])
    R[:, 0] *= np.exp(-0.35 * vul)
    R[:, 4] *= np.exp(0.40 * vul)
    raca = cat_rows(rng, R) + 1

    # child malnutrition, adult comorbidity (alcohol/liver disease, diabetes, etc.)
    desnut = child * (0.55 * vul + rng.normal(0, 1, n)) + adult * 0.3 * (0.4 * vul + rng.normal(0, 1, n))
    comorb_lat = -1.8 + 0.9 * midage + 1.6 * elderly + 0.5 * sexo * adult + 0.2 * vul
    comorb = bern(rng, sig(comorb_lat)) * adult.astype(np.int64)

    # HIV infection
    hiv_lat = np.where(
        agrp <= 1, -6.0,
        np.where(agrp == 2, -5.0,
                 np.where(agrp == 5, -3.6,
                          -3.5 + 0.8 * sexo + 0.4 * (idade >= 25) * (idade < 50))))
    hiv_lat = hiv_lat + adult * (0.7 * rSE + 0.6 * rCW + 0.8 * rS - 0.15 * rN + 0.9 * t)
    hiv = bern(rng, sig(hiv_lat))

    # duration of illness before diagnosis (weeks): longer in vulnerable, small units, HIV
    logdur = (np.log(6.0) + 0.20 * vul + 0.20 * (1 - servico_ref) + 0.35 * hiv + 0.15 * adult
              - 0.25 * infant + rng.normal(0, 0.55, n))
    dz = (logdur - np.log(6.0)) / 0.6

    # latent clinical severity
    sev = (0.35 * dz + 0.40 * desnut + 0.70 * hiv + 0.50 * comorb + 0.45 * infant
           + 0.35 * elderly + rng.normal(0, 0.85, n))

    # ---------------- 2. clinical signs (true values) ----------------
    L = {
        "febre": 2.7 - 1.0 * hiv - 0.5 * elderly + 0.15 * sev,
        "fraqueza": 0.9 + 0.55 * sev + 0.5 * adult - 0.3 * infant,
        "edema": -1.9 + 0.75 * sev + 0.45 * desnut + 0.5 * comorb,
        "emagrecimento": 0.6 + 0.55 * dz + 0.5 * adult + 0.3 * desnut + 0.5 * hiv,
        "tosse_diarreia": -0.5 + 0.35 * child + 0.7 * hiv + 0.35 * sev,
        "palidez": 1.4 + 0.5 * sev + 0.3 * dz + 0.3 * child,
        "esplenomegalia": 2.2 + 0.6 * dz - 1.0 * hiv - 0.3 * infant,
        "quadro_infeccioso": -1.8 + 0.65 * sev + 0.5 * infant + 0.4 * hiv + 0.2 * desnut,
        "hemorragia": -2.6 + 0.85 * sev + 0.35 * comorb,
        "hepatomegalia": 0.5 + 0.35 * sev + 0.5 * child + 0.3 * comorb + 0.2 * dz,
        "ictericia": -2.6 + 0.85 * sev + 0.6 * comorb + 0.2 * elderly,
    }
    true = {k: bern(rng, sig(v)) for k, v in L.items()}

    # ---------------- 3. outcome ----------------
    age_eff = np.array([0.75, 0.0, -0.35, 0.40, 0.95, 1.50])[agrp]
    reg_eff = -0.20 * rN + 0.30 * rSE + 0.25 * rCW + 0.20 * rS
    eta = (-4.75 + age_eff + reg_eff + 0.95 * hiv + 0.55 * sev + 0.45 * comorb
           + 0.15 * sexo * adult + 0.15 * (1 - servico_ref) + 0.15 * vul
           + 0.70 * true["hemorragia"] + 0.55 * true["ictericia"] + 0.45 * true["edema"]
           + 0.55 * true["quadro_infeccioso"] + 0.35 * true["fraqueza"]
           + 0.20 * true["tosse_diarreia"] + 0.10 * true["hepatomegalia"]
           + 0.05 * true["palidez"] - 0.05 * true["emagrecimento"]
           - 0.25 * true["febre"] - 0.20 * true["esplenomegalia"])
    outcome = bern(rng, sig(eta))

    # ---------------- 4. recording model (separate stream) ----------------
    yy = year - 2007
    small = 1 - servico_ref
    q = rr.normal(0, 1, n)  # per-form sloppiness (higher = worse completeness)
    form_eff = (0.55 * rN + 0.25 * rNE + 0.35 * rCW + 0.15 * rSE + 0.45 * small
                - 0.10 * yy + 0.15 * vul)

    # whole clinical-signs block left blank (form closed with section empty; post-mortem notifications)
    p_block = sig(-3.5 + form_eff + 0.6 * q + 1.0 * outcome)
    block = rr.random(n) < p_block

    base_f = {"febre": -4.7, "fraqueza": -3.6, "edema": -3.1, "emagrecimento": -3.4,
              "tosse_diarreia": -3.0, "palidez": -3.5, "esplenomegalia": -4.1,
              "quadro_infeccioso": -2.6, "hemorragia": -3.1, "hepatomegalia": -3.4,
              "ictericia": -3.0}
    rec = {}
    for k in SIGNS:
        lo = (base_f[k] + 0.9 * form_eff + 0.8 * q + 0.45 * outcome
              + 0.9 * (true[k] == 0))           # absent signs more often left blank
        miss = block | (rr.random(n) < sig(lo))
        col = true[k].astype(object)
        col[miss] = None
        rec[k] = col

    # HIV field: often blank (test not done), esp. children, early years, small units
    lo_hiv = (-1.7 + 0.9 * form_eff + 0.6 * q + 1.0 * child + 0.4 * elderly
              - 1.8 * hiv + 0.3 * outcome + 1.8 * block)
    miss_hiv = rr.random(n) < sig(lo_hiv)
    hiv_rec = hiv.astype(object)
    hiv_rec[miss_hiv] = None

    # race: identification section; blank more in SE/S and early years
    lo_raca = (-2.8 + 0.5 * rSE + 0.6 * rS + 0.3 * rCW - 0.06 * yy + 0.3 * small
               + 0.5 * q + 0.6 * block)
    miss_raca = rr.random(n) < sig(lo_raca)
    raca_rec = raca.astype(object)
    raca_rec[miss_raca] = None

    def fmt_age(a):
        return f"{a:.2f}".rstrip("0").rstrip(".") if a < 1 else str(int(a))

    rows = []
    for i in range(n):
        row = [fmt_age(idade[i]), int(sexo[i]), raca_rec[i], int(regiao[i])]
        row += [rec[k][i] for k in SIGNS[:-1]]
        row += [rec["ictericia"][i], hiv_rec[i], int(outcome[i])]
        rows.append(["" if v is None else v for v in row])
    return rows


def main():
    if len(sys.argv) != 3:
        print("uso: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    rows = simulate(n)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


if __name__ == "__main__":
    main()
