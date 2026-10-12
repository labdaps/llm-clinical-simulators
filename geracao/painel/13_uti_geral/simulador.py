"""Knowledge-only synthetic simulator: unselected adult ICU cohort (still in ICU at 30 h).

Usage: python simulador.py 20000 saida.csv

Structure (all parameters chosen from clinical knowledge, no patient data used):
  1. latents: admission subtype, chronic comorbidity, global severity, organ dysfunctions
  2. labs (worst value in first 24 h) conditional on the latents
  3. ICU death as a logistic function of latents and labs
  4. test-ordering model (separate random stream) -> empty cells
"""
import sys
import csv
import numpy as np

SEED = 20261011

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

# subtype: (name, prob, age mean, age sd, P(male), severity mean)
TYPES = [
    ("cardiac_surgery", 0.140, 67, 11, 0.68, -0.80),
    ("other_surgery_trauma", 0.170, 58, 19, 0.60, -0.30),
    ("sepsis", 0.190, 66, 16, 0.54, 0.60),
    ("respiratory_failure", 0.120, 66, 15, 0.52, 0.20),
    ("cardiac_medical", 0.110, 69, 14, 0.60, 0.10),
    ("neuro", 0.110, 62, 18, 0.52, 0.10),
    ("gi_bleed", 0.060, 63, 16, 0.60, -0.10),
    ("liver_decompensated", 0.035, 56, 11, 0.64, 0.70),
    ("metabolic_renal_tox", 0.055, 50, 18, 0.52, -0.40),
    ("pancreatitis", 0.010, 55, 16, 0.58, 0.10),
]
CS, SURG, SEP, RESP, CARD, NEURO, GIB, LIV, MET, PANC = range(10)


def pos(x):
    return np.maximum(x, 0.0)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rc = np.random.default_rng(seed)          # clinical stream
    ro = np.random.default_rng(seed + 7919)   # ordering stream

    def N(sd=1.0):
        return rc.normal(0.0, sd, n)

    def B(p):
        return (rc.random(n) < p).astype(float)

    # ---------- 1. latents ----------
    probs = np.array([t[1] for t in TYPES])
    typ = rc.choice(len(TYPES), size=n, p=probs / probs.sum())
    is_ = [(typ == k).astype(float) for k in range(len(TYPES))]
    a_mu = np.array([t[2] for t in TYPES])[typ]
    a_sd = np.array([t[3] for t in TYPES])[typ]
    age = np.clip(np.round(a_mu + a_sd * N()), 18, 97)
    male = B(np.array([t[4] for t in TYPES])[typ])
    agez = (age - 65.0) / 15.0

    # chronic state
    dm = B(np.clip(0.24 + 0.05 * agez + 0.08 * is_[CS] + 0.10 * is_[MET], 0.03, 0.6))
    ckd = B(np.clip(0.13 + 0.06 * agez + 0.05 * dm + 0.06 * is_[CARD], 0.02, 0.5))
    esrd = ckd * B(0.20)
    cirr = np.maximum(is_[LIV], B(0.03 + 0.17 * is_[GIB] + 0.02 * is_[SEP]))
    malig = B(np.clip(0.10 + 0.03 * agez + 0.08 * is_[SEP] + 0.06 * is_[RESP]
                      + 0.08 * is_[SURG] - 0.08 * is_[CS], 0.01, 0.4))
    chf = B(np.clip(0.14 + 0.07 * agez + 0.30 * is_[CARD] + 0.10 * is_[CS], 0.02, 0.7))
    copd = B(0.10 + 0.25 * is_[RESP])
    warf = B(np.clip(0.07 + 0.04 * agez + 0.05 * chf, 0.01, 0.3))
    dka = is_[MET] * B(0.28)
    mi = is_[CARD] * B(0.45)

    # acute state
    S = np.array([t[5] for t in TYPES])[typ] + 0.15 * agez + N(1.0)
    infl = pos(np.array([0.5, 0.5, 1.3, 0.7, 0.2, 0.1, 0.1, 0.4, 0.2, 1.1])[typ]
               + 0.45 * S + N(0.8))
    shock = pos(np.array([-0.4, -0.6, 0.25, -0.5, 0.1, -0.9, -0.3, 0.0, -0.5, -0.2])[typ]
                + 0.80 * S + N(0.8))
    aki = pos(-0.70 + 0.45 * shock + 0.25 * S + 0.45 * ckd + 0.5 * is_[MET] * (1 - dka)
              + 0.45 * is_[LIV] + 0.2 * is_[SEP] + 0.3 * is_[PANC] + N(0.8))
    hep = pos(-1.30 + 0.65 * shock + 0.25 * S + 0.8 * is_[LIV] + 0.5 * is_[PANC]
              + 0.3 * is_[MET] * (1 - dka) + N(0.8))
    coag = pos(-0.90 + 0.50 * shock + 0.30 * hep + 0.3 * is_[SEP] + N(0.7))

    # ---------- 2. labs ----------
    lact = np.exp(np.log(1.5) + 0.42 * shock + 0.25 * cirr + 0.30 * is_[CS] + 0.10 * hep
                  + 0.25 * dka + N(0.38))
    lact = np.clip(lact, 0.4, 28.0)

    creat = (0.80 + 0.17 * male) * np.exp(0.55 * aki + 0.04 * agez + N(0.22))
    creat = creat * np.where(ckd > 0, np.exp(rc.uniform(0.3, 1.1, n)), 1.0)
    creat = np.where(esrd > 0, np.exp(np.log(6.0) + N(0.35)), creat)
    creat = np.clip(creat, 0.2, 20.0)

    bun = 16.0 * (creat / 0.9) ** 0.75 * np.exp(0.12 * agez + 0.40 * is_[GIB] + 0.08 * S
                                                - 0.25 * esrd + 0.15 * chf + N(0.33))
    bun = np.clip(bun, 2.0, 250.0)

    gluc = np.exp(np.log(136.0) + 0.30 * dm + 0.07 * S + 0.15 * is_[CS] + 1.15 * dka + N(0.27))
    hypo = B(0.01 + 0.03 * cirr)  # rare cases where glucose never rose
    gluc = np.clip(np.where(hypo > 0, gluc * 0.6, gluc), 45.0, 1500.0)

    alb = (3.40 - 0.27 * infl - 0.55 * cirr - 0.30 * malig - 0.12 * S - 0.08 * agez
           - 0.25 * is_[SURG] - 0.20 * is_[CS] + N(0.45))
    alb = np.clip(alb, 1.0, 5.2)

    ca = (8.50 + 0.55 * (alb - 3.2) - 0.12 * infl - 0.18 * aki - 0.20 * is_[CS]
          - 0.60 * is_[PANC] - 0.10 * shock + N(0.50))
    ca = ca + malig * B(0.04) * rc.uniform(1.5, 4.0, n)
    ca = np.clip(ca, 4.5, 15.0)

    na = 138.2 - 2.5 * cirr - 1.2 * chf - 0.4 * S - 2.0 * dka + N(3.4)
    na = na - B(0.04) * rc.uniform(4, 14, n) + is_[NEURO] * B(0.08) * rc.uniform(4, 14, n)
    na = np.clip(na, 105.0, 175.0)

    bic = (24.5 - 3.2 * pos(np.log(lact / 1.5)) - 1.6 * aki - 1.5 * esrd + 3.5 * copd
           - 10.0 * dka - 0.8 * is_[GIB] + N(3.0))
    bic = np.clip(bic, 3.0, 46.0)

    ag = (13.0 + 0.95 * np.clip(lact - 1.5, 0, 16) + 1.5 * aki + 3.0 * esrd + 9.0 * dka
          + 2.0 * (alb - 3.2) + N(2.4))
    ag = np.clip(ag, 4.0, 48.0)

    k = (4.35 + 0.33 * aki + 0.70 * esrd + 0.035 * (24.0 - bic) + 0.5 * dka
         + 0.15 * is_[CS] + N(0.52))
    k = np.clip(k, 2.6, 9.0)

    wbc = np.exp(np.log(10.3) + 0.22 * infl + 0.12 * is_[SURG] + 0.15 * is_[CS]
                 + 0.10 * is_[NEURO] + N(0.36))
    wbc = np.where(malig * B(0.08) > 0, wbc * rc.uniform(0.03, 0.3, n), wbc)   # neutropenia
    wbc = np.where(is_[SEP] * B(0.04) > 0, wbc * 0.3, wbc)                     # septic leukopenia
    wbc = np.where(malig * B(0.02) > 0, wbc * rc.uniform(3, 10, n), wbc)       # leukemia
    wbc = np.clip(wbc, 0.1, 250.0)

    hct = (33.5 + 1.8 * male - 6.0 * is_[GIB] - 4.5 * is_[CS] - 2.5 * is_[SURG] - 2.5 * ckd
           - 2.5 * cirr - 2.0 * malig - 0.8 * S - 0.5 * infl + 2.0 * copd + 2.0 * dka
           + 2.0 * is_[NEURO] + 1.5 * is_[CARD] + N(5.0))
    hct = np.clip(hct, 12.0, 60.0)

    plt = np.exp(np.log(215.0) - 0.30 * is_[CS] - 0.60 * cirr - 0.12 * shock - 0.28 * coag
                 + 0.06 * infl - 0.10 * is_[SURG] + N(0.40))
    plt = np.where(malig * B(0.10) > 0, plt * rc.uniform(0.08, 0.4, n), plt)
    plt = np.clip(plt, 3.0, 1300.0)

    inr = (1.08 * np.exp(N(0.07)) + 0.14 * coag + 0.55 * cirr * np.exp(N(0.45))
           + warf * rc.uniform(0.4, 2.6, n) + 0.15 * is_[CS] + 0.10 * hep + 0.06 * hep ** 2)
    inr = np.clip(inr, 0.8, 15.0)

    e_lft = N(0.40)  # shared hepatocellular noise -> AST/ALT strongly correlated
    ast = np.exp(np.log(27.0) + 0.55 * hep + 0.33 * hep ** 2 + 0.60 * cirr + 1.0 * mi
                 + 0.35 * is_[CS] + 0.35 * is_[SURG] + e_lft + N(0.35))
    alt = np.exp(np.log(22.0) + 0.45 * hep + 0.31 * hep ** 2 + 0.15 * cirr + 0.25 * mi
                 + 0.10 * is_[SURG] - 0.08 * agez + e_lft + N(0.33))
    ast = np.clip(ast, 5.0, 25000.0)
    alt = np.clip(alt, 4.0, 15000.0)

    bili = np.exp(np.log(0.55) + 0.9 * cirr + 0.9 * is_[LIV] + 0.28 * hep + 0.10 * infl
                  + 0.08 * shock + 0.25 * is_[PANC] + 0.15 * is_[CS] + N(0.50))
    bili = np.clip(bili, 0.1, 55.0)

    ldh = np.exp(np.log(235.0) + 0.30 * hep + 0.14 * hep ** 2 + 0.18 * shock + 0.35 * malig
                 + 0.10 * infl + 0.30 * is_[CS] + 0.45 * mi + 0.20 * is_[RESP] + N(0.33))
    ldh = np.clip(ldh, 80.0, 25000.0)

    lip = np.exp(np.log(27.0) + 0.22 * aki + 0.15 * dka + N(0.60))
    lip = np.where(is_[PANC] > 0, lip * np.exp(3.3 + N(0.9)), lip)
    lip = np.clip(lip, 3.0, 12000.0)

    # ---------- 3. outcome ----------
    type_off = np.array([-1.0, -0.35, 0.0, 0.15, 0.10, 0.75, -0.40, 0.20, -0.80, -0.30])[typ]
    lin = (B0 + type_off + 0.62 * S + 0.55 * agez + 0.40 * shock + 0.22 * aki + 0.28 * hep
           + 0.20 * coag + 0.55 * malig + 0.45 * cirr + 0.15 * chf
           + 0.30 * np.log(lact / 1.5) - 0.30 * (alb - 3.1)
           + 0.15 * np.log(bun / 20.0) - 0.10 * np.log(plt / 200.0)
           + 0.02 * np.abs(na - 139.0) - 0.60 * dka)
    outcome = (rc.random(n) < expit(lin)).astype(int)

    # ---------- 4. test-ordering (separate stream) ----------
    def O(p):
        return ro.random(n) < p

    u = ro.normal(0, 1, n)  # clinician's breadth of work-up, shared by "on suspicion" tests

    cbc = O(0.988)
    m_wbc = cbc & O(0.998)
    m_hct = (cbc & O(0.999)) | (~cbc & O(0.25))   # isolated Hct / blood-gas Hct
    m_plt = cbc & O(0.997)

    chem = O(0.988)
    m_bun = chem & O(0.998)
    m_cr = chem & O(0.999)
    m_glu = chem & O(0.998)
    m_na = chem & O(0.999)
    m_k = chem & O(0.999)
    m_bic = chem & O(0.997)
    m_ag = m_bic & m_na & O(0.997)                 # computed from the same panel
    m_ca = chem & O(expit(2.3 + 0.3 * S + 0.6 * is_[CS] + 0.5 * aki + 0.3 * u))

    m_inr = O(expit(0.75 + 2.6 * is_[CS] + 0.7 * is_[SURG] + 1.2 * is_[GIB] + 2.2 * is_[LIV]
                    + 2.0 * warf + 0.35 * shock + 0.5 * is_[SEP] + 0.3 * is_[NEURO]
                    + 0.8 * cirr + 0.3 * u - 0.4 * is_[MET]))

    m_lac = O(expit(-0.95 + 0.75 * shock + 1.2 * is_[SEP] + 1.9 * is_[CS] + 0.5 * is_[SURG]
                    + 0.4 * is_[RESP] + 0.9 * is_[LIV] + 0.6 * is_[MET] + 0.8 * is_[PANC]
                    + 0.3 * is_[GIB] + 0.35 * S + 0.4 * u - 0.3 * is_[NEURO]))

    lft = O(expit(-0.75 + 1.0 * is_[SEP] + 3.2 * is_[LIV] + 3.2 * is_[PANC] + 0.9 * is_[GIB]
                  + 0.9 * is_[MET] - 0.9 * is_[CS] - 0.3 * is_[NEURO] + 0.3 * is_[CARD]
                  + 0.50 * hep + 0.30 * S + 1.0 * cirr + 0.3 * malig + 0.9 * u))
    m_ast = lft & O(0.995)
    m_alt = lft & O(0.997)
    m_bil = lft & O(0.975)
    m_alb = np.where(lft, O(expit(0.9 + 0.3 * u + 0.5 * cirr + 0.3 * infl * 0.5)),
                     O(expit(-2.9 + 0.5 * u + 0.4 * malig + 0.3 * aki)))
    m_ldh = O(expit(-2.9 + 0.9 * u + 1.1 * malig + 0.35 * hep + 0.9 * lft + 0.5 * is_[RESP]
                    + 0.5 * is_[LIV] + 0.3 * is_[CARD] + 0.2 * S))
    m_lip = O(expit(-3.2 + 4.5 * is_[PANC] + 0.6 * is_[GIB] + 0.8 * is_[LIV] + 0.9 * is_[MET]
                    + 0.5 * is_[SEP] - 0.8 * is_[CS] + 1.2 * lft + 0.8 * u))

    labs = [
        ("wbc_max", wbc, 1, m_wbc), ("hematocrit_min", hct, 1, m_hct),
        ("platelets_min", plt, 0, m_plt), ("bun_max", bun, 0, m_bun),
        ("creatinine_max", creat, 1, m_cr), ("glucose_max", gluc, 0, m_glu),
        ("calcium_min", ca, 1, m_ca), ("sodium_min", na, 0, m_na),
        ("potassium_max", k, 1, m_k), ("bicarbonate_min", bic, 0, m_bic),
        ("aniongap_max", ag, 0, m_ag), ("lactate_max", lact, 1, m_lac),
        ("ast_max", ast, 0, m_ast), ("alt_max", alt, 0, m_alt),
        ("bilirubin_max", bili, 1, m_bil), ("albumin_min", alb, 1, m_alb),
        ("ldh_max", ldh, 0, m_ldh), ("inr_max", inr, 1, m_inr),
        ("lipase_max", lip, 0, m_lip),
    ]
    return age.astype(int), male.astype(int), labs, outcome


B0 = -3.65


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, labs, outcome = simulate(n)
    cols = []
    for name, v, dec, m in labs:
        m = np.asarray(m, dtype=bool)
        s = [("%.*f" % (dec, x)) if ok else "" for x, ok in zip(v, m)]
        cols.append(s)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([age[i], male[i]] + [c[i] for c in cols] + [outcome[i]])


if __name__ == "__main__":
    main()
