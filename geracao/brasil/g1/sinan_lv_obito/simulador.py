"""Knowledge-only simulator: visceral leishmaniasis cases notified to SINAN (Brazil, 2007-2019),
outcome cure vs death from VL.

Usage: python simulador.py N output.csv

Structure
---------
1. Setting latents: notification year, macro-region, type of notifying service
   (reference hospital vs small municipal unit).
2. Patient latents: case-mix group (infant / toddler / school child / adolescent-young adult /
   adult / elderly), social vulnerability, diagnostic delay (duration of illness), comorbid state
   (malnutrition, alcohol, chronic disease), HIV infection, and a continuous disease severity
   that integrates the others.
3. Recorded variables conditional on the latents (demography, 11 clinical signs, HIV).
4. Outcome (death from VL) as a logistic function of latent severity and the recorded variables.
5. Recording model (separate random stream): per-case form-quality latent, section-level
   blanking of the clinical-sign block, field-level "ignorado", value-dependent omission of
   negative rare signs, and HIV left blank depending on period, age, setting and early death.
"""
import csv
import sys

import numpy as np

SEED_BIO = 20240611
SEED_REC = 77031

COLUMNS = ["idade", "sexo_masc", "raca", "regiao", "febre", "fraqueza", "edema",
           "emagrecimento", "tosse_diarreia", "palidez", "esplenomegalia",
           "quadro_infeccioso", "hemorragia", "hepatomegalia", "ictericia",
           "coinfeccao_hiv", "outcome"]

SIGNS = ["febre", "fraqueza", "edema", "emagrecimento", "tosse_diarreia", "palidez",
         "esplenomegalia", "quadro_infeccioso", "hemorragia", "hepatomegalia", "ictericia"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(n):
    rng = np.random.default_rng(SEED_BIO)
    rec = np.random.default_rng(SEED_REC)  # recording model stream

    # ------------------------------------------------------------------ setting
    # Macro-region: 1 N, 2 NE, 3 SE, 4 S, 5 CW. NE dominates; North (PA, TO) next; SE is mostly MG/SP.
    regiao = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.19, 0.53, 0.19, 0.008, 0.082])
    w_year = np.array([7.6, 7.8, 8.0, 7.6, 8.4, 7.8, 7.6, 8.0, 8.4, 7.4, 9.0, 8.6, 6.8])
    year = rng.choice(np.arange(2007, 2020), size=n, p=w_year / w_year.sum())
    yc = (year - 2013) / 6.0  # centred period, -1..1

    # social vulnerability (higher = poorer, rural, low schooling)
    reg_v = np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4, regiao == 5],
                      [0.45, 0.35, -0.35, -0.6, -0.1])
    vuln = reg_v + rng.normal(0, 1, n)

    # ------------------------------------------------------------------ case mix
    # groups: 0 infant <1, 1 toddler 1-4, 2 child 5-9, 3 adolescent/young adult 10-19,
    #         4 adult 20-39, 5 adult 40-59, 6 elderly 60+
    base_mix = np.array([0.075, 0.25, 0.085, 0.08, 0.23, 0.19, 0.09])
    grp = np.empty(n, dtype=int)
    # urban transmission (SE, CW) and later years shift towards adults
    for r in [1, 2, 3, 4, 5]:
        idx = np.where(regiao == r)[0]
        if idx.size == 0:
            continue
        adult_shift = {1: -0.15, 2: 0.0, 3: 0.35, 4: 0.45, 5: 0.25}[r]
        # per-person probability vectors depend on year
        w_adult = np.exp(adult_shift + 0.25 * yc[idx])[:, None]
        mix = np.tile(base_mix, (idx.size, 1))
        mix[:, 3:] *= w_adult
        mix /= mix.sum(axis=1, keepdims=True)
        u = rng.random(idx.size)
        grp[idx] = (u[:, None] > np.cumsum(mix, axis=1)).sum(axis=1)
    grp = np.minimum(grp, 6)

    # age within group
    idade = np.zeros(n)
    m0 = grp == 0
    months = rng.integers(2, 12, m0.sum())  # VL is rare before 2 months
    idade[m0] = np.round(months / 12.0 + rng.uniform(0, 1 / 12.0, m0.sum()), 2)
    idade[m0] = np.clip(idade[m0], 0.17, 0.99)
    m = grp == 1
    idade[m] = rng.choice([1, 2, 3, 4], m.sum(), p=[0.36, 0.29, 0.20, 0.15])
    m = grp == 2
    idade[m] = rng.integers(5, 10, m.sum())
    m = grp == 3
    idade[m] = rng.integers(10, 20, m.sum())
    m = grp == 4
    idade[m] = rng.integers(20, 40, m.sum())
    m = grp == 5
    idade[m] = rng.integers(40, 60, m.sum())
    m = grp == 6
    idade[m] = np.minimum(60 + np.floor(rng.exponential(8.0, m.sum())), 98)
    child = grp <= 2
    adult = grp >= 4

    # sex: near parity in children, strong male excess in adults (occupation, HIV, alcohol)
    p_male = np.select([grp <= 2, grp == 3, grp == 4, grp == 5, grp == 6],
                       [0.53, 0.60, 0.74, 0.74, 0.66])
    sexo = (rng.random(n) < p_male).astype(int)

    # race (1 white, 2 black, 3 amarela, 4 parda, 5 indigenous) by region, shifted by vulnerability
    race_p = {1: [0.10, 0.06, 0.010, 0.79, 0.04],
              2: [0.13, 0.09, 0.015, 0.76, 0.005],
              3: [0.33, 0.13, 0.010, 0.53, 0.003],
              4: [0.68, 0.08, 0.010, 0.23, 0.002],
              5: [0.24, 0.09, 0.010, 0.63, 0.03]}
    raca = np.zeros(n, dtype=int)
    for r in range(1, 6):
        idx = np.where(regiao == r)[0]
        if idx.size == 0:
            continue
        p = np.tile(np.array(race_p[r]), (idx.size, 1))
        # more vulnerable -> less white
        p[:, 0] *= np.exp(-0.35 * vuln[idx])
        p /= p.sum(axis=1, keepdims=True)
        u = rng.random(idx.size)
        raca[idx] = 1 + np.minimum((u[:, None] > np.cumsum(p, axis=1)).sum(axis=1), 4)

    # type of notifying service: 1 = reference hospital / capital, 0 = small municipal unit
    p_ref = sig(-0.2 + 0.6 * (regiao == 3) + 0.5 * (regiao == 4) + 0.3 * (regiao == 5)
                - 0.3 * (regiao == 1) - 0.25 * vuln + 0.3 * yc)
    ref = (rng.random(n) < p_ref).astype(int)

    # ------------------------------------------------------------------ patient latents
    # HIV infection: adults, urban, male, increasing over the period
    hiv_lp = np.select([grp <= 2, grp == 3, grp == 4, grp == 5, grp == 6],
                       [-6.0, -3.9, -2.35, -2.5, -3.7])
    hiv_lp = hiv_lp + 0.55 * sexo * adult + np.select(
        [regiao == 1, regiao == 2, regiao == 3, regiao == 4, regiao == 5],
        [-0.35, -0.15, 0.45, 0.7, 0.35]) + 0.35 * yc + 0.25 * ref
    hiv = (rng.random(n) < sig(hiv_lp)).astype(int)

    # diagnostic delay (log weeks of illness before notification)
    delay = 1.9 + 0.22 * vuln + 0.15 * (regiao == 1) - 0.2 * child + 0.15 * hiv \
        - 0.1 * yc + rng.normal(0, 0.55, n)
    delay_z = (delay - 1.9) / 0.6

    # comorbid state: malnutrition (children, vulnerable), alcohol/chronic disease (adults, elderly)
    comorb = 0.35 * vuln + np.select([grp == 0, grp == 1, grp <= 3, grp == 4, grp == 5, grp == 6],
                                     [0.3, 0.0, -0.3, -0.1, 0.4, 0.9]) \
        + 0.3 * sexo * adult + rng.normal(0, 0.9, n)

    # disease severity (continuous); infants and elderly progress faster
    age_frail = np.select([grp == 0, grp == 1, grp <= 3, grp == 4, grp == 5, grp == 6],
                          [0.45, 0.05, -0.15, 0.0, 0.25, 0.55])
    sev = 0.45 * delay_z + 0.35 * comorb + age_frail + 0.4 * hiv + rng.normal(0, 0.8, n)

    # ------------------------------------------------------------------ clinical signs
    def bern(lp):
        return (rng.random(n) < sig(lp)).astype(int)

    elderly = (grp == 6).astype(float)
    infant = (grp == 0).astype(float)
    small_child = (grp <= 1).astype(float)

    febre = bern(logit(0.94) + 0.15 * delay_z - 0.9 * hiv - 0.5 * elderly + 0.1 * sev)
    fraqueza = bern(logit(0.84) + 0.55 * sev + 0.25 * delay_z - 0.6 * small_child + 0.3 * adult)
    edema = bern(logit(0.16) + 0.75 * sev + 0.35 * comorb + 0.3 * infant + 0.3 * elderly)
    emagrecimento = bern(logit(0.80) + 0.6 * delay_z + 0.3 * sev + 0.4 * adult
                         + 0.5 * hiv - 0.4 * small_child)
    tosse_diarreia = bern(logit(0.42) + 0.3 * sev + 0.5 * small_child + 0.55 * hiv)
    palidez = bern(logit(0.86) + 0.55 * sev + 0.3 * delay_z + 0.3 * child)
    esplenomegalia = bern(logit(0.90) + 0.55 * delay_z + 0.3 * child - 0.9 * hiv
                          - 0.3 * elderly)
    hepatomegalia = bern(logit(0.74) + 0.3 * delay_z + 0.2 * sev + 0.6 * child
                         - 0.2 * elderly + 0.6 * (esplenomegalia == 1) - 0.5)
    quadro_infeccioso = bern(logit(0.13) + 0.6 * sev + 0.3 * infant + 0.5 * hiv
                             + 0.3 * tosse_diarreia)
    hemorragia = bern(logit(0.08) + 0.85 * sev + 0.2 * elderly)
    ictericia = bern(logit(0.10) + 0.75 * sev + 0.45 * adult + 0.3 * elderly
                     - 0.4 * small_child + 0.2 * comorb)

    # ------------------------------------------------------------------ outcome
    age_eff = np.select([grp == 0, grp == 1, grp == 2, grp == 3, grp == 4, grp == 5, grp == 6],
                        [0.40, -0.65, -0.80, -0.45, 0.0, 0.50, 0.90])
    lp = (-4.30 + age_eff + 0.55 * sev + 0.45 * hiv
          + 0.85 * hemorragia + 0.65 * ictericia + 0.45 * edema + 0.55 * quadro_infeccioso
          + 0.35 * fraqueza + 0.25 * tosse_diarreia + 0.15 * emagrecimento + 0.15 * palidez
          + 0.10 * hepatomegalia - 0.25 * esplenomegalia - 0.10 * febre
          + 0.15 * sexo * adult + 0.20 * comorb
          - 0.20 * ref + 0.10 * (regiao == 1) + 0.12 * yc)
    outcome = (rng.random(n) < sig(lp)).astype(int)

    # ------------------------------------------------------------------ recording model
    # form-quality latent (per case): higher = sloppier notification
    q = rec.normal(0, 1, n)
    setting = (-0.5 * ref + 0.25 * (regiao == 1) + 0.1 * (regiao == 2) - 0.2 * (regiao == 3)
               - 0.35 * yc + 0.15 * vuln)
    # deaths are often notified late / post-mortem, investigation form completed from records
    death_eff = 0.9 * outcome

    data = {"febre": febre, "fraqueza": fraqueza, "edema": edema,
            "emagrecimento": emagrecimento, "tosse_diarreia": tosse_diarreia,
            "palidez": palidez, "esplenomegalia": esplenomegalia,
            "quadro_infeccioso": quadro_infeccioso, "hemorragia": hemorragia,
            "hepatomegalia": hepatomegalia, "ictericia": ictericia}
    miss = {}

    # whole "clinical data" section left blank
    p_block = sig(logit(0.025) + 0.7 * q + setting + death_eff)
    block = rec.random(n) < p_block

    # field-level "ignorado"; less salient / rarer signs left blank more, especially when absent
    base_field = {"febre": 0.008, "fraqueza": 0.02, "edema": 0.04, "emagrecimento": 0.02,
                  "tosse_diarreia": 0.04, "palidez": 0.02, "esplenomegalia": 0.015,
                  "quadro_infeccioso": 0.06, "hemorragia": 0.04, "hepatomegalia": 0.03,
                  "ictericia": 0.04}
    absent_eff = {"febre": 0.0, "fraqueza": 0.3, "edema": 0.6, "emagrecimento": 0.3,
                  "tosse_diarreia": 0.5, "palidez": 0.3, "esplenomegalia": 0.2,
                  "quadro_infeccioso": 0.6, "hemorragia": 0.6, "hepatomegalia": 0.3,
                  "ictericia": 0.6}
    for s in SIGNS:
        p = sig(logit(base_field[s]) + 0.55 * q + 0.8 * setting + 0.4 * outcome
                + absent_eff[s] * (data[s] == 0))
        miss[s] = block | (rec.random(n) < p)

    # HIV: test not offered/result pending, worse early in the period, in children,
    # in small units and when the patient died early; known positives almost always recorded
    p_hiv = sig(logit(0.16) + 0.45 * q + 0.8 * setting - 0.6 * yc + 0.55 * child
                + 0.5 * outcome - 1.3 * hiv - 0.25 * (regiao == 3))
    miss["coinfeccao_hiv"] = block * (rec.random(n) < 0.6) | (rec.random(n) < p_hiv)
    data["coinfeccao_hiv"] = hiv

    # race/colour: identification section; improved over the period, worse in SE/S urban services
    p_raca = sig(logit(0.06) + 0.5 * q + 0.5 * setting - 0.3 * yc + 0.35 * (regiao == 3)
                 + 0.2 * (regiao == 4))
    miss["raca"] = rec.random(n) < p_raca
    data["raca"] = raca

    return {"idade": idade, "sexo_masc": sexo, "regiao": regiao, "outcome": outcome,
            "data": data, "miss": miss}


def fmt_age(a):
    if a < 1:
        return f"{a:.2f}"
    return str(int(a))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N output.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    s = simulate(n)
    d, mi = s["data"], s["miss"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for c in COLUMNS:
                if c == "idade":
                    row.append(fmt_age(s["idade"][i]))
                elif c in ("sexo_masc", "regiao", "outcome"):
                    row.append(str(int(s[c][i])))
                else:
                    row.append("" if mi[c][i] else str(int(d[c][i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
