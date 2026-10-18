"""Knowledge-only simulator: SINAN tuberculosis, new pulmonary drug-susceptible adults,
outcome = loss to follow-up (1) vs cure (0).

Usage: python simulador.py N saida.csv

Structure
  1. Setting and latent factors (region, year, metropolitan, type of notifying service,
     socioeconomic position, substance-use propensity, bacillary load, clinical severity,
     unobserved adherence propensity, notifier data quality).
  2. True clinical/social variables conditional on the latents.
  3. Outcome as a logistic function of latents + true variables.
  4. Recording model (separate random stream): field- and section-level missingness that
     depends on setting, data-quality latent and patient state.

All distributions and effect sizes come from general knowledge of TB epidemiology in Brazil
and of how the SINAN TB notification form is filled in. No real data were used.
"""
import csv
import sys

import numpy as np

SEED = 20151022
SEED_RECORDING = 77031
TARGET_LTFU = 0.13  # abandonment among (cure + abandonment), new pulmonary, non-special pops

HEADER = ["idade", "sexo_masc", "raca", "escolaridade", "regiao", "institucionalizado",
          "raiox_suspeito", "baciloscopia_positiva", "trm_detectavel", "hiv_positivo", "aids",
          "alcool", "diabetes", "doenca_mental", "drogas_ilicitas", "tabagismo",
          "beneficio_governo", "outcome"]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(np.int64)


def simulate(n):
    rng = np.random.default_rng(SEED)
    rec = np.random.default_rng(SEED_RECORDING)  # recording model stream only

    # ------------------------------------------------------------------ setting
    # Macro-region share of TB notifications: 1 N, 2 NE, 3 SE, 4 S, 5 CW
    regiao = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.11, 0.29, 0.44, 0.11, 0.05])
    r = {k: (regiao == k).astype(float) for k in range(1, 6)}
    ano = rng.choice(np.arange(2015, 2023), size=n,
                     p=np.array([1.0, 1.0, 1.02, 1.06, 1.06, 0.88, 0.93, 1.0]) / 7.95)
    t = (ano - 2015).astype(float)
    covid = ((ano == 2020) | (ano == 2021)).astype(float)
    # capital / large metropolitan municipality
    p_metro = np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                        [0.50, 0.45, 0.60, 0.48], 0.45)
    metro = bern(rng, p_metro).astype(float)

    # ---------------------------------------------------------------- person latents
    sexo = bern(rng, np.full(n, 0.68))
    # age: mixture (young adult / middle age / elderly), men slightly older component weights
    comp = rng.choice(3, size=n, p=[0.44, 0.42, 0.14])
    mu = np.array([31.0, 50.0, 71.0])[comp]
    sd = np.array([8.0, 10.0, 8.0])[comp]
    idade = np.clip(np.rint(rng.normal(mu, sd)), 18, 98)
    # redraw out-of-range lows instead of piling at 18
    low = idade < 18
    idade[low] = rng.integers(18, 30, size=low.sum())
    idade = idade.astype(np.int64)
    a = idade.astype(float)

    # socioeconomic position (TB population skews low)
    ses = (rng.normal(0, 1, n) + np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                                           [-0.35, -0.5, 0.25, 0.3], 0.05)
           + 0.2 * metro - 0.3)

    # substance-use propensity (men, young-middle age, lower SES)
    young_mid = np.exp(-((a - 37.0) / 14.0) ** 2)
    z_sub = rng.normal(0, 1, n) + 0.45 * sexo + 0.6 * young_mid - 0.25 * ses

    # race given region and SES (multinomial logit; 1 white, 2 black, 3 amarela, 4 parda, 5 indig)
    lw = 0.0 + 0.55 * ses + np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                                      [-1.3, -1.0, 0.0, 1.3], -0.4)
    lb = -0.6 - 0.15 * ses + np.select([regiao == 2, regiao == 3], [0.0, 0.15], -0.3)
    ly = -4.6 + 0.2 * ses + 0.4 * r[3]
    lp = 0.4 - 0.2 * ses + np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                                     [1.5, 1.2, 0.0, -1.2], 0.6)
    li = -6.0 + 3.0 * r[1] + 2.6 * r[5] + 0.3 * r[2] - 0.8 * metro
    L = np.stack([lw, lb, ly, lp, li], axis=1)
    P = np.exp(L - L.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    u = rng.random(n)[:, None]
    raca = np.array([1, 2, 3, 4, 5])[(u > np.cumsum(P, axis=1)).sum(axis=1).clip(0, 4)]
    indig = (raca == 5).astype(float)

    # schooling: ordinal latent; older cohorts lower, rising slightly over period
    s_lat = (2.6 + 1.35 * ses - 0.045 * (a - 40.0) + 0.05 * t - 0.6 * indig
             + rng.normal(0, 1.2, n))
    cuts = np.array([0.0, 1.3, 2.0, 3.2, 4.0, 4.6, 6.0, 6.6])
    escolaridade = np.searchsorted(cuts, s_lat).astype(np.int64)  # 0..8

    # comorbid / behavioural states
    alcool = bern(rng, expit(-3.1 + 1.15 * z_sub + 0.55 * sexo - 0.012 * np.abs(a - 45)))
    drogas = bern(rng, expit(-4.35 + 1.45 * z_sub + 0.9 * alcool - 0.035 * (a - 35) + 0.3 * metro))
    tabag = bern(rng, expit(-2.3 + 0.75 * z_sub + 0.9 * alcool + 0.6 * drogas + 0.3 * sexo
                            - 0.1 * ses + 0.3 * r[4]))
    mental = bern(rng, expit(-4.3 + 0.45 * z_sub + 0.6 * drogas + 0.2 * (1 - sexo)))
    diab = bern(rng, expit(-5.6 + 0.062 * a - 0.008 * np.maximum(a - 70, 0) * 6
                           + 0.15 * (1 - sexo) - 0.3 * alcool + 0.2 * r[2]))
    hiv = bern(rng, expit(-3.75 + np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                                             [0.15, -0.35, 0.25, 1.0], 0.0)
                          + 0.35 * metro + 0.9 * drogas + 0.25 * sexo
                          + 0.9 * np.exp(-((a - 40.0) / 11.0) ** 2) - 0.3 * diab))
    # AIDS-defining condition among HIV+: late presentation commoner with low SES / drug use
    aids = (hiv * bern(rng, expit(0.15 - 0.3 * ses + 0.3 * drogas))).astype(np.int64)
    inst = bern(rng, expit(-5.2 + 0.035 * (a - 50) + 2.2 * mental + 0.5 * alcool))
    # cash transfer (Bolsa Familia/Auxilio): poor, NE/N, families (women), not elderly
    benef = bern(rng, expit(-2.9 - 1.1 * ses + 0.55 * r[2] + 0.3 * r[1] + 0.35 * (1 - sexo)
                            - 0.9 * (a >= 65)))

    # type of notifying service: 0 primary care, 1 specialised outpatient, 2 hospital/ED
    sev_clin = rng.normal(0, 1, n) + 0.8 * aids + 0.5 * hiv + 0.012 * (a - 45) + 0.25 * alcool
    lh = -2.2 + 0.8 * sev_clin + 0.5 * metro + 0.35 * r[3] + 0.15 * covid
    ls = -1.6 + 0.4 * metro + 0.6 * hiv + 0.3 * r[3] - 0.4 * r[2]
    Ls = np.stack([np.zeros(n), ls, lh], axis=1)
    Ps = np.exp(Ls)
    Ps /= Ps.sum(axis=1, keepdims=True)
    u = rng.random(n)[:, None]
    servico = (u > np.cumsum(Ps, axis=1)).sum(axis=1).clip(0, 2)
    hosp = (servico == 2).astype(float)
    espec = (servico == 1).astype(float)

    # bacillary load (cavitary disease, delay, smoking up; HIV/elderly down)
    load = (rng.normal(0, 1, n) + 0.2 * sexo + 0.15 * tabag + 0.2 * z_sub.clip(0)
            - 0.55 * hiv - 0.35 * aids - 0.25 * (a >= 70) + 0.15 * sev_clin)
    smear_true = (load + rng.normal(0, 0.55, n) > -0.25).astype(np.int64)
    trm_true = (load + rng.normal(0, 0.45, n) > -1.05).astype(np.int64)
    xray_true = bern(rng, expit(1.9 + 0.6 * load + 0.35 * sev_clin - 0.5 * hiv))

    # ------------------------------------------------------------------ outcome
    adher_u = rng.normal(0, 0.75, n)  # unobserved: mobility, work, stigma, side effects
    age_term = np.select([a < 30, a < 40, a < 50, a < 60], [0.55, 0.40, 0.15, 0.0], -0.35)
    race_term = np.select([raca == 2, raca == 4, raca == 5, raca == 3], [0.25, 0.18, -0.15, 0.0], 0.0)
    reg_term = np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                         [0.10, -0.15, 0.15, 0.35], 0.0)
    lin = (age_term + 0.30 * sexo + race_term - 0.09 * (escolaridade - 3) + reg_term
           + 0.25 * metro + 0.45 * alcool + 0.90 * drogas + 0.25 * tabag + 0.30 * mental
           + 0.65 * hiv + 0.25 * aids - 0.30 * diab - 0.30 * benef
           + 0.35 * hosp - 0.10 * espec + 0.28 * covid + 0.015 * t
           + 0.30 * z_sub - 0.10 * ses + adher_u)
    # calibrate intercept deterministically to the target rate
    lo, hi = -8.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expit(mid + lin).mean() > TARGET_LTFU:
            hi = mid
        else:
            lo = mid
    outcome = bern(rng, expit(0.5 * (lo + hi) + lin))

    # ------------------------------------------------------------- recording model
    # notifier data-quality latent: setting + patient vulnerability
    q = (rec.normal(0, 1, n) - 0.55 * hosp + 0.15 * espec
         + np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4], [-0.35, -0.1, -0.05, 0.25], 0.0)
         - 0.15 * metro + 0.05 * t - 0.25 * z_sub.clip(0) + 0.1 * ses)

    def miss(p):
        return rec.random(n) < p

    # identification / social section (raca, escolaridade, institucionalizado, beneficio)
    soc_block = miss(expit(-3.3 - 0.8 * q))
    m_raca = soc_block | miss(expit(-3.5 - 0.6 * q - 0.12 * t))
    m_esc = soc_block | miss(expit(-1.8 - 0.85 * q + 0.45 * hosp + 0.35 * (a >= 70) + 0.25 * r[3]))
    # special-situation block and cash-transfer field were newer, frequently left blank
    m_inst = soc_block | miss(expit(-2.2 - 0.75 * q + 0.3 * hosp - 0.4 * inst))
    m_benef = soc_block | miss(expit(-0.9 - 0.75 * q - 0.13 * t + 0.4 * hosp - 0.5 * benef))

    # associated conditions section (aids, alcohol, diabetes, mental, drugs, tobacco)
    com_block = miss(expit(-2.6 - 0.85 * q + 0.3 * hosp))
    def com_miss(true, base, extra=0.0):
        p = expit(base - 0.6 * q + extra)
        p = np.where(true == 1, 0.45 * p, p)  # a present condition is more often ticked
        return com_block | miss(p)
    m_aids = com_miss(aids, -3.3, -1.2 * hiv)
    m_alc = com_miss(alcool, -3.0)
    m_diab = com_miss(diab, -3.1)
    m_mental = com_miss(mental, -2.9)
    m_drog = com_miss(drogas, -2.6, 0.25 * (t < 2))   # added in 2014-15 form revision
    m_tab = com_miss(tabag, -2.5, 0.25 * (t < 2))

    # exams section
    # X-ray: 'not done' commoner in primary care / North; nearly always in hospital
    m_xray = miss(expit(-2.1 - 0.3 * q + 0.45 * r[1] + 0.2 * r[2] - 1.1 * hosp - 0.3 * espec
                        + 0.35 * smear_true))
    # Xpert availability expanded from capitals (2014) to more municipalities over time
    trm_avail = expit(-2.3 + 0.42 * t + 1.5 * metro + 0.3 * (r[3] + r[4]) + 0.5 * espec + 0.3 * hosp)
    trm_done = rec.random(n) < 0.85 * trm_avail
    m_trm = ~trm_done | miss(np.full(n, 0.025))  # inconclusive / result not entered
    # smear increasingly replaced by Xpert where available
    m_smear = miss(expit(-1.9 + 1.3 * trm_done - 0.35 * q + 0.35 * hosp + 0.4 * (a >= 75)))
    # HIV: not offered / pending result never updated (more often among those lost)
    m_hiv = miss(expit(-1.55 - 0.17 * t - 0.6 * q + 0.35 * (a >= 65) - 0.4 * hosp
                       + 0.55 * outcome - 0.5 * aids))

    cols = {
        "idade": (idade, None), "sexo_masc": (sexo, None), "raca": (raca, m_raca),
        "escolaridade": (escolaridade, m_esc), "regiao": (regiao, None),
        "institucionalizado": (inst, m_inst), "raiox_suspeito": (xray_true, m_xray),
        "baciloscopia_positiva": (smear_true, m_smear), "trm_detectavel": (trm_true, m_trm),
        "hiv_positivo": (hiv, m_hiv), "aids": (aids, m_aids), "alcool": (alcool, m_alc),
        "diabetes": (diab, m_diab), "doenca_mental": (mental, m_mental),
        "drogas_ilicitas": (drogas, m_drog), "tabagismo": (tabag, m_tab),
        "beneficio_governo": (benef, m_benef), "outcome": (outcome, None),
    }
    out = []
    for name in HEADER:
        v, m = cols[name]
        s = np.asarray(v).astype(np.int64).astype(str).astype(object)
        if m is not None:
            s[m] = ""
        out.append(s)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    cols = simulate(n)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(zip(*cols))


if __name__ == "__main__":
    main()
