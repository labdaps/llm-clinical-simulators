import sys
import csv
import numpy as np

SEED = 20240531

GROUPS = ["csurg", "sepsis", "resp", "cardmed", "giliver", "neuro", "trauma", "gensurg", "metab", "panc"]
GP = [0.20, 0.14, 0.10, 0.12, 0.08, 0.12, 0.07, 0.09, 0.05, 0.03]

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max", "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DEC = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    rng = np.random.default_rng(SEED)
    rmiss = np.random.default_rng(SEED + 7919)
    idx = {k: i for i, k in enumerate(GROUPS)}
    g = rng.choice(len(GROUPS), size=n, p=np.array(GP) / np.sum(GP))

    def by(d):
        return np.array([d[k] for k in GROUPS], dtype=float)[g]

    def isg(name):
        return (g == idx[name])

    # ---------------- demographics ----------------
    age_mu = dict(csurg=67, sepsis=66, resp=65, cardmed=70, giliver=58, neuro=63, trauma=47, gensurg=62, metab=42, panc=52)
    age_sd = dict(csurg=10, sepsis=16, resp=16, cardmed=13, giliver=14, neuro=17, trauma=20, gensurg=15, metab=16, panc=15)
    age = np.clip(np.round(rng.normal(by(age_mu), by(age_sd))), 18, 95)
    pmale = dict(csurg=.70, sepsis=.52, resp=.50, cardmed=.58, giliver=.60, neuro=.52, trauma=.70, gensurg=.52, metab=.52, panc=.58)
    male = (rng.random(n) < by(pmale)).astype(int)
    agez = (age - 60.0) / 15.0

    # ---------------- comorbidities ----------------
    ckd_b = dict(csurg=.14, sepsis=.18, resp=.15, cardmed=.25, giliver=.12, neuro=.10, trauma=.04, gensurg=.10, metab=.08, panc=.07)
    ckd = rng.random(n) < sig(lg(by(ckd_b)) + 0.5 * agez)
    esrd = ckd & (rng.random(n) < 0.22)
    cir_b = dict(csurg=.01, sepsis=.06, resp=.03, cardmed=.02, giliver=.40, neuro=.02, trauma=.03, gensurg=.04, metab=.04, panc=.08)
    cirr = rng.random(n) < by(cir_b)
    can_b = dict(csurg=.04, sepsis=.16, resp=.16, cardmed=.06, giliver=.12, neuro=.12, trauma=.03, gensurg=.28, metab=.04, panc=.06)
    cancer = rng.random(n) < sig(lg(by(can_b)) + 0.3 * agez)
    chf_b = dict(csurg=.28, sepsis=.18, resp=.25, cardmed=.50, giliver=.08, neuro=.10, trauma=.04, gensurg=.10, metab=.05, panc=.06)
    chf = rng.random(n) < sig(lg(by(chf_b)) + 0.5 * agez)
    dm_b = dict(csurg=.38, sepsis=.30, resp=.28, cardmed=.32, giliver=.22, neuro=.26, trauma=.12, gensurg=.25, metab=.50, panc=.20)
    diab = rng.random(n) < sig(lg(by(dm_b)) + 0.2 * agez)
    alc_b = dict(csurg=.04, sepsis=.06, resp=.06, cardmed=.04, giliver=.35, neuro=.08, trauma=.20, gensurg=.05, metab=.20, panc=.35)
    alc = rng.random(n) < by(alc_b)
    dka = isg("metab") & (rng.random(n) < 0.45)
    diab = diab | dka
    warf = (~isg("csurg")) & (rng.random(n) < (0.05 + 0.12 * chf + 0.03 * (agez > 1)))

    ckdf = ckd.astype(float); esrdf = esrd.astype(float); cirf = cirr.astype(float)
    canf = cancer.astype(float); chff = chf.astype(float); dmf = diab.astype(float)
    alcf = alc.astype(float); dkaf = dka.astype(float)

    # ---------------- severity / organ dysfunction ----------------
    sev_mu = dict(csurg=0.0, sepsis=0.6, resp=0.4, cardmed=0.2, giliver=0.3, neuro=-0.2, trauma=0.1, gensurg=0.1, metab=0.0, panc=0.4)
    sev = by(sev_mu) + 0.15 * agez + 0.15 * ckdf + 0.2 * cirf + rng.normal(0, 1, n)
    shock = isg("sepsis") & (sev + rng.normal(0, 0.5, n) > 0.8)
    shockf = shock.astype(float)
    shock_liver = (sev + rng.normal(0, 0.7, n)) > 2.8

    aki_g = dict(csurg=0.0, sepsis=0.5, resp=0.1, cardmed=0.3, giliver=0.3, neuro=-0.4, trauma=-0.1, gensurg=0.0, metab=0.4, panc=0.3)
    aki_lat = 0.45 * sev + by(aki_g) + 0.3 * chff + 0.4 * shockf + rng.normal(0, 0.7, n)
    akip = np.maximum(aki_lat - 0.3, 0.0)

    # ---------------- renal ----------------
    base_cr = np.where(male == 1, 0.95, 0.75) * np.exp(rng.normal(0, 0.15, n)) * (1 + 0.04 * agez)
    base_cr = np.where(ckd, base_cr * np.exp(rng.normal(np.log(2.0), 0.3, n)), base_cr)
    creat = base_cr * np.exp(0.5 * akip)
    creat = np.where(esrd, np.exp(rng.normal(np.log(6.5), 0.3, n)), creat)
    creat = np.clip(creat, 0.2, 20.0)
    ratio_g = dict(csurg=15, sepsis=16, resp=17, cardmed=20, giliver=24, neuro=15, trauma=14, gensurg=16, metab=18, panc=15)
    bun = creat * by(ratio_g) * np.exp(rng.normal(0, 0.3, n)) * (1 + 0.08 * agez)
    bun = np.where(esrd, np.exp(rng.normal(np.log(50), 0.35, n)), bun)
    bun = np.clip(bun, 2, 250)

    # ---------------- hematology ----------------
    hct_s = dict(csurg=-11, sepsis=-6, resp=-4, cardmed=-4, giliver=-9, neuro=-2, trauma=-8, gensurg=-7, metab=-1, panc=-3)
    hct = (np.where(male == 1, 40.0, 36.5) + by(hct_s) - 1.2 * sev - 4 * ckdf - 2.5 * canf - 2 * cirf + 3 * dkaf + rng.normal(0, 4, n))
    hct = np.clip(hct, 14, 60)
    wbc_m = dict(csurg=13, sepsis=15, resp=12, cardmed=10, giliver=10, neuro=10, trauma=13, gensurg=12.5, metab=12, panc=13)
    wsd = np.where(isg("sepsis"), 0.55, 0.4)
    wbc = by(wbc_m) * np.exp(0.12 * sev + rng.normal(0, 1, n) * wsd)
    neut = cancer & (rng.random(n) < 0.06)
    wbc = np.where(neut, wbc * 0.15, wbc)
    wbc = np.clip(wbc, 0.1, 200)
    plt_m = dict(csurg=135, sepsis=170, resp=210, cardmed=200, giliver=150, neuro=210, trauma=170, gensurg=200, metab=230, panc=190)
    plt = by(plt_m) * np.exp(-0.12 * sev - 0.15 * shockf + rng.normal(0, 0.38, n))
    plt = plt * np.where(cirr, 0.45, 1.0) * np.where(cancer & (rng.random(n) < 0.15), 0.4, 1.0)
    plt = np.clip(plt, 3, 1200)

    # ---------------- metabolic ----------------
    lac_m = dict(csurg=2.6, sepsis=2.0, resp=1.5, cardmed=1.6, giliver=1.8, neuro=1.5, trauma=2.3, gensurg=1.7, metab=2.0, panc=1.8)
    lact = by(lac_m) * np.exp(0.28 * sev + 0.2 * cirf + 0.4 * shockf + rng.normal(0, 0.45, n))
    lact = np.clip(lact, 0.3, 25)

    alb_m = dict(csurg=3.1, sepsis=2.7, resp=3.1, cardmed=3.4, giliver=2.9, neuro=3.6, trauma=3.1, gensurg=2.9, metab=3.7, panc=3.0)
    alb = by(alb_m) - 0.18 * sev - 0.55 * cirf - 0.3 * canf - 0.15 * ckdf - 0.1 * agez + rng.normal(0, 0.45, n)
    alb = np.clip(alb, 1.0, 5.3)

    ca_s = dict(csurg=-0.3, sepsis=-0.1, resp=0.0, cardmed=0.0, giliver=-0.1, neuro=0.1, trauma=-0.2, gensurg=-0.1, metab=0.0, panc=-0.5)
    calc = 8.6 + 0.55 * (alb - 3.2) + by(ca_s) - 0.1 * akip - 0.2 * esrdf + rng.normal(0, 0.45, n)
    hyperca = cancer & (rng.random(n) < 0.04)
    calc = np.where(hyperca, calc + 2.5, calc)
    calc = np.clip(calc, 4.5, 15)

    na_s = dict(csurg=0.0, sepsis=-1.5, resp=-0.5, cardmed=-1.0, giliver=-1.0, neuro=0.0, trauma=0.0, gensurg=-1.0, metab=-1.0, panc=-1.0)
    siadh = rng.random(n) < 0.05
    na = 137.5 + by(na_s) - 3.5 * cirf - 1.5 * chff - 0.4 * sev - 4 * dkaf - 8 * siadh + rng.normal(0, 3.5, n)
    na = np.clip(na, 105, 170)

    k_s = dict(csurg=0.4, sepsis=0.0, resp=0.0, cardmed=0.05, giliver=0.0, neuro=-0.1, trauma=0.0, gensurg=0.0, metab=0.1, panc=0.0)
    k = 4.3 + by(k_s) + 0.35 * ckdf + 0.6 * esrdf + 0.25 * akip + 0.9 * dkaf + rng.normal(0, 0.45, n)
    k = np.clip(k, 2.5, 8.5)

    dsev = rng.uniform(0, 1, n)
    hco3_s = dict(csurg=-1.5, sepsis=-1.0, resp=2.5, cardmed=-0.5, giliver=-1.0, neuro=0.0, trauma=-1.0, gensurg=-1.0, metab=-2.0, panc=-1.0)
    hco3 = (24 + by(hco3_s) - 0.9 * np.maximum(lact - 1.2, 0) - 0.9 * akip - 2.0 * esrdf - dkaf * (6 + 10 * dsev) + rng.normal(0, 2.3, n))
    hco3 = np.clip(hco3, 4, 45)
    ag = (11.5 + 0.8 * np.maximum(lact - 1.2, 0) + 0.7 * akip + 2.5 * esrdf + dkaf * (5 + 12 * dsev) + rng.normal(0, 2.2, n))
    ag = np.clip(ag, 4, 50)

    glu_s = dict(csurg=30, sepsis=15, resp=10, cardmed=5, giliver=0, neuro=10, trauma=15, gensurg=5, metab=0, panc=10)
    glu = (135 + by(glu_s)) * np.exp(0.07 * sev + 0.3 * dmf + rng.normal(0, 0.22, n))
    glu = np.where(dka, np.exp(rng.normal(np.log(480), 0.3, n)), glu)
    glu = np.clip(glu, 40, 1500)

    # ---------------- liver / pancreas / other ----------------
    ast_m = dict(csurg=50, sepsis=40, resp=35, cardmed=35, giliver=55, neuro=28, trauma=55, gensurg=35, metab=35, panc=70)
    ast = by(ast_m) * np.exp(0.2 * sev + 0.4 * cirf + 0.3 * alcf + rng.normal(0, 0.6, n))
    alt = ast * np.exp(rng.normal(np.log(0.85), 0.35, n)) * np.where(cirr | alc, 0.55, 1.0)
    slm = rng.uniform(6, 40, n)
    ast = np.where(shock_liver, ast * slm, ast)
    alt = np.where(shock_liver, alt * slm * rng.uniform(0.6, 1.2, n), alt)
    ast = np.clip(ast, 5, 15000)
    alt = np.clip(alt, 3, 12000)

    bil_m = dict(csurg=0.9, sepsis=0.9, resp=0.6, cardmed=0.7, giliver=1.1, neuro=0.6, trauma=0.7, gensurg=0.7, metab=0.6, panc=1.0)
    bili = by(bil_m) * np.exp(0.15 * sev + rng.normal(0, 0.55, n)) * np.where(cirr, 3.0, 1.0)
    biliary = isg("panc") & (rng.random(n) < 0.3)
    bili = np.where(biliary, bili * 2.0, bili)
    bili = np.where(shock_liver, bili * 1.5, bili)
    bili = np.clip(bili, 0.1, 45)

    ldh = 230 * np.exp(0.2 * sev + 0.4 * canf + 0.3 * np.clip(np.log(ast / 35.0), -1, 4) + 0.3 * isg("csurg") + rng.normal(0, 0.35, n))
    ldh = np.clip(ldh, 80, 20000)

    inr_b = dict(csurg=1.35, sepsis=1.25, resp=1.1, cardmed=1.1, giliver=1.25, neuro=1.05, trauma=1.2, gensurg=1.15, metab=1.05, panc=1.15)
    inr = by(inr_b) * np.exp(0.05 * sev + rng.normal(0, 0.12, n)) * np.where(cirr, 1.45, 1.0)
    inr = np.where(warf, np.exp(rng.normal(np.log(2.4), 0.3, n)), inr)
    inr = np.where(shock_liver, inr * 1.5, inr)
    inr = np.clip(inr, 0.8, 15)

    lip_m = dict(csurg=28, sepsis=30, resp=25, cardmed=25, giliver=40, neuro=25, trauma=30, gensurg=30, metab=35, panc=28)
    lip = by(lip_m) * np.exp(0.35 * akip + 0.12 * sev + rng.normal(0, 0.65, n))
    lip = np.where(isg("panc"), np.exp(rng.normal(np.log(900), 0.9, n)), lip)
    lip = np.clip(lip, 3, 30000)

    # ---------------- outcome: 30-day readmission ----------------
    out_g = dict(csurg=-0.35, sepsis=0.1, resp=0.1, cardmed=0.15, giliver=0.25, neuro=-0.2, trauma=-0.45, gensurg=0.1, metab=0.0, panc=0.1)
    lin = (0.005 * (age - 60) + 0.40 * ckdf + 0.35 * esrdf + 0.65 * cirf + 0.60 * canf + 0.45 * chff + 0.15 * dmf + 0.20 * alcf
           + by(out_g) + 0.08 * sev
           - 0.035 * (hct - 32) - 0.30 * (alb - 3.2) + 0.20 * np.log(bun / 18.0)
           + 0.04 * np.maximum(135 - na, 0) + 0.15 * np.log(inr / 1.2) + 0.12 * np.log(ldh / 230.0)
           + 0.12 * np.log(bili / 0.7) + 0.08 * (k - 4.3)
           + rng.normal(0, 0.5, n))
    target = 0.13
    lo, hi = -10.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lin).mean() > target:
            hi = mid
        else:
            lo = mid
    p_out = sig(0.5 * (lo + hi) + lin)
    outcome = (rng.random(n) < p_out).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    U = lambda: rmiss.random(n)
    bmp = U() < 0.985
    m_bun = bmp & (U() < 0.997)
    m_cr = m_bun & (U() < 0.999)
    m_glu = bmp & (U() < 0.993)
    m_na = bmp & (U() < 0.997)
    m_k = bmp & (U() < 0.995)
    m_hco3 = bmp & (U() < 0.995)
    m_ag = m_na & m_hco3 & (U() < 0.995)
    m_ca = bmp & (U() < sig(2.4 + 0.8 * isg("csurg") + 0.8 * isg("panc") + 0.3 * sev))
    cbc = U() < 0.985
    m_wbc = cbc & (U() < 0.997)
    m_hct = cbc
    m_plt = cbc & (U() < 0.99)
    lft_b = dict(csurg=-0.9, sepsis=0.8, resp=-0.1, cardmed=-0.4, giliver=2.5, neuro=-0.9, trauma=0.0, gensurg=0.2, metab=0.2, panc=2.5)
    lft = U() < sig(by(lft_b) + 0.5 * sev + 1.5 * cirf + 0.8 * alcf + 0.4 * canf)
    lftf = lft.astype(float)
    m_ast = lft & (U() < 0.985)
    m_alt = m_ast & (U() < 0.995)
    m_bili = lft & (U() < 0.97)
    alb_g = dict(csurg=-0.3, sepsis=0.1, resp=0.0, cardmed=0.0, giliver=0.5, neuro=-0.2, trauma=0.0, gensurg=0.2, metab=0.0, panc=0.3)
    m_alb = U() < sig(-1.0 + 1.6 * lftf + 0.3 * sev + 0.6 * cirf + by(alb_g))
    lac_b = dict(csurg=2.5, sepsis=1.8, resp=0.3, cardmed=0.0, giliver=0.3, neuro=-0.6, trauma=1.2, gensurg=0.4, metab=0.6, panc=0.5)
    m_lac = U() < sig(by(lac_b) + 0.6 * sev)
    inr_g = dict(csurg=3.0, sepsis=1.2, resp=0.4, cardmed=1.0, giliver=2.2, neuro=1.0, trauma=1.8, gensurg=0.8, metab=0.2, panc=0.8)
    m_inr = U() < sig(by(inr_g) + 0.4 * sev + 2.0 * warf + 1.5 * cirf)
    ldh_g = dict(csurg=-0.5, sepsis=0.1, resp=0.3, cardmed=0.0, giliver=0.3, neuro=-0.3, trauma=-0.2, gensurg=0.0, metab=0.0, panc=0.6)
    m_ldh = U() < sig(-2.6 + 0.9 * lftf + 0.4 * sev + 0.9 * canf + 0.5 * cirf + by(ldh_g))
    lip_g = dict(csurg=-0.8, sepsis=0.3, resp=-0.2, cardmed=-0.3, giliver=0.8, neuro=-0.5, trauma=0.2, gensurg=0.5, metab=0.6, panc=6.0)
    m_lip = U() < sig(-2.8 + 1.0 * lftf + by(lip_g) + 0.2 * sev)

    data = {
        "wbc_max": (wbc, m_wbc), "hematocrit_min": (hct, m_hct), "platelets_min": (plt, m_plt),
        "bun_max": (bun, m_bun), "creatinine_max": (creat, m_cr), "glucose_max": (glu, m_glu),
        "calcium_min": (calc, m_ca), "sodium_min": (na, m_na), "potassium_max": (k, m_k),
        "bicarbonate_min": (hco3, m_hco3), "aniongap_max": (ag, m_ag), "lactate_max": (lact, m_lac),
        "ast_max": (ast, m_ast), "alt_max": (alt, m_alt), "bilirubin_max": (bili, m_bili),
        "albumin_min": (alb, m_alb), "ldh_max": (ldh, m_ldh), "inr_max": (inr, m_inr), "lipase_max": (lip, m_lip),
    }

    def fmt(v, d):
        if d == 0:
            return str(int(round(float(v))))
        return ("%." + str(d) + "f") % float(v)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLS[2:-1]:
                vals, meas = data[c]
                row.append(fmt(vals[i], DEC[c]) if meas[i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
