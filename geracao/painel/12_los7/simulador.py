"""Knowledge-only simulator: adult first ICU stays, outcome = ICU LOS > 7 days.

Usage: python simulador.py N saida.csv
Structure: latents (case mix, comorbidity, severity, organ dysfunctions)
-> labs (worst value in -6h..+24h) -> outcome -> test-ordering (separate stream).
Only numpy + stdlib. Deterministic (fixed seed).
"""
import sys
import numpy as np

SEED = 20261011
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
        "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
        "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
        "inr_max", "lipase_max", "outcome"]
DEC = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
       "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
       "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0,
       "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
       "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1,
       "lipase_max": 0, "outcome": 0}

# case mix: name, prob, age mean, age sd, P(male), severity shift,
#           P(invasive ventilation) at average severity, LOS>7 logit offset
CATS = [
    ("csurg",    0.130, 67, 11, 0.68, -0.30, 0.90, -1.00),
    ("cardiac",  0.120, 68, 14, 0.60, -0.20, 0.18, -0.60),
    ("sepsis",   0.130, 66, 16, 0.54,  0.70, 0.38,  0.30),
    ("resp",     0.100, 65, 16, 0.52,  0.40, 0.58,  0.60),
    ("neuro",    0.110, 62, 17, 0.52,  0.00, 0.33,  0.35),
    ("trauma",   0.060, 48, 21, 0.68,  0.00, 0.38,  0.35),
    ("gibleed",  0.060, 64, 16, 0.60, -0.10, 0.12, -0.90),
    ("liver",    0.030, 55, 11, 0.65,  0.60, 0.28,  0.00),
    ("panc",     0.012, 55, 16, 0.58,  0.30, 0.22,  0.50),
    ("dka",      0.022, 42, 17, 0.50, -0.50, 0.04, -1.60),
    ("overdose", 0.028, 40, 14, 0.52, -0.50, 0.38, -1.30),
    ("othsurg",  0.090, 64, 14, 0.55, -0.10, 0.38, -0.10),
    ("othmed",   0.108, 63, 17, 0.52,  0.00, 0.15, -0.40),
]
NAME = [c[0] for c in CATS]
B0 = -3.72  # outcome intercept (tuned once for a ~13% rate)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(n):
    ss = np.random.SeedSequence(SEED)
    s_phys, s_ord = ss.spawn(2)
    rng = np.random.default_rng(s_phys)   # physiology + outcome
    rord = np.random.default_rng(s_ord)   # test ordering (separate stream)
    N = lambda sd=1.0: rng.normal(0.0, sd, n)
    U = lambda: rng.random(n)

    # ---------------- 1. latents ----------------
    p = np.array([c[1] for c in CATS]); p = p / p.sum()
    cat = rng.choice(len(CATS), size=n, p=p)
    arr = lambda j: np.array([c[j] for c in CATS], dtype=float)[cat]
    is_ = {nm: (cat == k) for k, nm in enumerate(NAME)}
    f = lambda **kw: sum(v * is_[k].astype(float) for k, v in kw.items())

    age = np.clip(arr(2) + arr(3) * N(), 18, 97)
    # second mode of young adults in trauma
    young = is_["trauma"] & (U() < 0.35)
    age = np.where(young, np.clip(27 + 8 * N(), 18, 60), age)
    male = (U() < arr(4)).astype(int)

    ckd = U() < sig(-2.2 + 0.035 * (age - 63) + f(cardiac=0.4, othmed=0.5))
    esrd = ckd & (U() < 0.22)
    diab = U() < np.where(is_["dka"], 0.95, sig(-1.1 + 0.012 * (age - 60) + 0.4 * ckd))
    cirr = U() < f(liver=0.88, gibleed=0.22, sepsis=0.06, othmed=0.04, panc=0.08,
                   overdose=0.04, resp=0.03, trauma=0.02, neuro=0.02, cardiac=0.02,
                   csurg=0.005, othsurg=0.04, dka=0.02)
    malig = U() < f(sepsis=0.20, resp=0.15, othsurg=0.25, othmed=0.22, gibleed=0.10,
                    neuro=0.10, liver=0.10, cardiac=0.05, csurg=0.03, trauma=0.03,
                    panc=0.06, dka=0.02, overdose=0.01)
    chf = U() < sig(-2.0 + 0.03 * (age - 63) + f(cardiac=1.3, csurg=0.6, resp=0.4) + 0.5 * ckd)
    warf = U() < sig(-3.3 + 0.03 * (age - 65) + f(cardiac=0.8, csurg=0.5, neuro=0.4, gibleed=0.8) + 0.5 * chf)

    # global acute severity (z-like)
    sev = arr(5) + 0.010 * (age - 63) + 0.25 * cirr + 0.2 * malig + 0.15 * ckd + N()
    pos = lambda x: np.maximum(x, 0.0)

    # organ dysfunction latents
    hyp = 0.60 * sev + f(sepsis=0.6, liver=0.4, csurg=0.45, trauma=0.4, panc=0.3,
                         gibleed=0.25, dka=0.2, cardiac=0.1) + 0.2 * chf + N(0.75)   # hypoperfusion
    aki = 0.45 * sev + 0.40 * pos(hyp) + f(sepsis=0.3, liver=0.4, panc=0.3, dka=0.5,
                                           othmed=0.2, cardiac=0.15) - 0.5 + N(0.8)
    infl = 0.40 * sev + f(sepsis=0.9, resp=0.5, panc=0.8, trauma=0.5, csurg=0.5,
                          othsurg=0.4, dka=0.4) + N()
    bleed = 0.20 * sev + f(gibleed=1.6, trauma=0.9, csurg=1.0, othsurg=0.7, liver=0.5) + N(0.7)
    vent = U() < sig(logit(arr(6)) + 0.9 * (sev - arr(5)) + 0.3 * pos(hyp) * (~is_["csurg"]))

    # ---------------- 2. labs (true worst-in-window values) ----------------
    L = {}
    # albumin first (feeds calcium, anion gap)
    alb = (3.55 - 0.28 * pos(infl) - 0.22 * sev - 0.65 * cirr - 0.30 * malig
           - 0.008 * (age - 60) - 0.18 * pos(bleed) - 0.15 * ckd + N(0.42))
    L["albumin_min"] = np.clip(alb, 1.0, 5.3)
    alb = L["albumin_min"]

    wbc = np.exp(np.log(9.6) + 0.20 * infl + 0.06 * sev + N(0.30))
    low = (malig & (U() < 0.12)) | (is_["sepsis"] & (U() < 0.06)) | (cirr & (U() < 0.10))
    wbc = np.where(low, np.exp(np.log(2.4) + N(0.6)), wbc)
    blast = malig & (U() < 0.015)
    wbc = np.where(blast, np.exp(np.log(60) + N(0.7)), wbc)
    L["wbc_max"] = np.clip(wbc, 0.1, 250)

    hct = (36.5 + 2.8 * male - 3.3 * pos(bleed) - 1.0 * sev - 3.0 * ckd - 2.0 * malig
           - 2.0 * cirr - 0.04 * (age - 60) + 2.5 * is_["dka"] + 2.0 * is_["resp"] * (U() < 0.3)
           + N(4.6))
    L["hematocrit_min"] = np.clip(hct, 11, 60)

    plt = np.exp(np.log(218) - 0.10 * sev - 0.15 * pos(bleed) - 0.60 * cirr
                 - 0.12 * pos(hyp) * is_["sepsis"] - 0.25 * (malig & (U() < 0.3))
                 + 0.10 * pos(infl) * (~is_["sepsis"]) - 0.20 * is_["csurg"] + N(0.40))
    L["platelets_min"] = np.clip(plt, 3, 1200)

    base_cr = np.exp(np.log(0.78 + 0.17 * male) + 0.003 * (age - 60) + N(0.17))
    cr = base_cr * np.exp(0.52 * pos(aki) + 0.10 * pos(aki) ** 2)
    cr = np.where(ckd, cr * np.exp(np.log(1.9) + N(0.35)), cr)
    cr = np.where(esrd, np.exp(np.log(6.0) + N(0.35)), cr)
    cr = np.where(cirr & ~esrd, cr * 0.9, cr)
    L["creatinine_max"] = np.clip(cr, 0.2, 18)
    cr = L["creatinine_max"]

    bun = np.exp(np.log(15.5) + 0.80 * np.log(cr / 0.9) + 0.008 * (age - 60)
                 + f(gibleed=0.40, dka=0.15, sepsis=0.10) + 0.15 * chf + 0.10 * pos(sev)
                 - 0.15 * (cirr & ~is_["gibleed"]) + N(0.33))
    bun = np.where(esrd, np.exp(np.log(48) + N(0.4)), bun)
    L["bun_max"] = np.clip(bun, 2, 250)

    glu = np.exp(np.log(132) + 0.26 * diab + 0.07 * sev + f(csurg=0.16, sepsis=0.05,
                 neuro=0.05, panc=0.15, trauma=0.05) + N(0.27))
    glu = np.where(is_["dka"], np.exp(np.log(540) + N(0.35)), glu)
    L["glucose_max"] = np.clip(glu, 45, 1600)

    lact = np.exp(np.log(1.45) + 0.42 * hyp + 0.08 * pos(hyp) ** 2 + 0.25 * cirr
                  + 0.25 * is_["dka"] + 0.3 * (is_["neuro"] & (U() < 0.12)) + N(0.33))
    L["lactate_max"] = np.clip(lact, 0.3, 28)
    lact = L["lactate_max"]

    copd = (is_["resp"] & (U() < 0.35)) | (U() < 0.04)
    bic = (24.5 - 1.3 * (np.minimum(lact, 15) - 1.5) - 1.6 * pos(aki) - 0.8 * np.log(cr / 0.9)
           + 4.5 * copd + 1.0 * chf - 1.0 * is_["csurg"] + N(2.6))
    bic = np.where(is_["dka"], 10.5 + 0.0 * bic + N(4.5), bic)
    L["bicarbonate_min"] = np.clip(bic, 3, 48)

    ag = (12.6 + 0.85 * (np.minimum(lact, 18) - 1.5) + 2.0 * np.log(cr / 0.9)
          + 1.0 * (alb - 3.3) + 0.3 * pos(sev) + N(2.3))
    ag = np.where(is_["dka"], 26 + N(5.0), ag)
    tox = is_["overdose"] & (U() < 0.12)
    ag = np.where(tox, ag + 8 + np.abs(N(4.0)), ag)
    L["aniongap_max"] = np.clip(ag, 3, 50)

    na = (138.6 - 2.6 * cirr - 1.2 * chf - 0.012 * (age - 60) - 0.6 * pos(sev)
          + f(neuro=1.2, dka=-4.5, csurg=-1.0, gibleed=0.5) + N(3.6))
    hypo = U() < 0.035                     # SIADH / thiazide / polydipsia tail
    na = np.where(hypo, na - 8 - np.abs(N(5.0)), na)
    hyper = U() < sig(-4.2 + 0.03 * (age - 70) + 0.5 * is_["neuro"] + 0.5 * is_["sepsis"])
    na = np.where(hyper, na + 9 + np.abs(N(5.0)), na)
    L["sodium_min"] = np.clip(na, 100, 178)

    k = np.exp(np.log(4.25) + 0.085 * np.log(cr / 0.9) + 0.006 * (24 - L["bicarbonate_min"])
               + f(dka=0.17, csurg=0.07, trauma=0.02) + 0.03 * esrd + N(0.125))
    L["potassium_max"] = np.clip(k, 2.3, 10)

    ca = (8.55 + 0.75 * (alb - 3.4) - 0.18 * pos(infl) - 0.30 * pos(bleed) * (
            is_["csurg"] | is_["trauma"] | is_["gibleed"] | is_["othsurg"])
          - 0.6 * is_["panc"] - 0.3 * esrd - 0.15 * pos(hyp) + N(0.55))
    hyperca = malig & (U() < 0.04)
    ca = np.where(hyperca, 12.5 + np.abs(N(1.3)), ca)
    L["calcium_min"] = np.clip(ca, 4.0, 17)

    shockliver = (hyp > 1.6) & (U() < 0.30)
    apap = is_["overdose"] & (U() < 0.14)
    alcohol = (is_["liver"] & (U() < 0.55)) | (is_["panc"] & (U() < 0.4))
    mi = is_["cardiac"] & (U() < 0.40)
    last = (np.log(30) + 0.28 * pos(hyp) + 0.55 * cirr + 0.45 * is_["liver"] + 0.5 * alcohol
            + 0.9 * mi + f(trauma=0.75, csurg=0.35, panc=0.5, sepsis=0.2, overdose=0.2)
            + 0.08 * male + N(0.55))
    last = last + shockliver * (2.8 + np.abs(N(1.0))) + apap * (3.5 + np.abs(N(1.4)))
    ast = np.exp(last)
    lalt = (np.log(25) + 0.72 * (last - np.log(30)) - 0.45 * alcohol - 0.55 * mi
            - 0.20 * cirr - 0.006 * (age - 60) + 0.25 * is_["panc"] + N(0.42))
    L["ast_max"] = np.clip(ast, 5, 25000)
    L["alt_max"] = np.clip(np.exp(lalt), 3, 18000)

    bili = np.exp(np.log(0.55) + 1.15 * cirr + 0.75 * is_["liver"] + 0.22 * pos(hyp)
                  + f(sepsis=0.30, panc=0.55, csurg=0.15, gibleed=0.1) + 0.2 * chf
                  + 0.25 * shockliver + 0.6 * apap + N(0.52))
    obstr = (is_["panc"] | is_["sepsis"] | is_["othsurg"]) & (U() < 0.07)
    bili = np.where(obstr, bili * np.exp(1.3 + np.abs(N(0.5))), bili)
    L["bilirubin_max"] = np.clip(bili, 0.1, 55)

    ldh = np.exp(np.log(225) + 0.38 * (last - np.log(30)) + 0.18 * pos(hyp) + 0.35 * malig
                 + f(resp=0.2, sepsis=0.15, panc=0.3, trauma=0.2, cardiac=0.1) + N(0.33))
    lymph = malig & (U() < 0.08)
    ldh = np.where(lymph, ldh * np.exp(0.9 + np.abs(N(0.5))), ldh)
    L["ldh_max"] = np.clip(ldh, 70, 30000)

    inr = np.exp(np.log(1.12) + 0.33 * cirr + 0.15 * is_["liver"] + 0.07 * pos(hyp)
                 + 0.06 * pos(bleed) + 0.05 * pos(sev) + 0.06 * is_["csurg"]
                 + 0.35 * shockliver + 0.6 * apap - 0.08 * (alb - 3.3) + N(0.10))
    inr = np.where(warf, inr * np.exp(np.log(2.1) + N(0.38)), inr)
    L["inr_max"] = np.clip(inr, 0.8, 16)

    lip = np.exp(np.log(34) + 0.25 * np.log(cr / 0.9) + 0.15 * is_["dka"]
                 + 0.15 * pos(hyp) + N(0.62))
    lip = np.where(is_["panc"], np.exp(np.log(950) + N(1.0)), lip)
    L["lipase_max"] = np.clip(lip, 4, 20000)

    # ---------------- 3. outcome: ICU LOS > 7 days ----------------
    noncs = ~is_["csurg"]
    # early death / early comfort care truncates the stay (competing event)
    early_exit = U() < sig(-4.3 + 1.25 * sev + 0.45 * pos(hyp) + 0.025 * (age - 65)
                           + 0.5 * malig + 0.4 * cirr + 0.5 * is_["neuro"] * (sev > 1))
    lp = (B0 + arr(7)
          + 1.55 * (vent & noncs) + 0.25 * (vent & ~noncs)
          + 0.70 * sev + 0.30 * pos(aki) + 0.28 * pos(infl) + 0.15 * pos(hyp)
          - 0.40 * (alb - 3.3)
          + 0.22 * np.log(L["bun_max"] / 18.0)
          - 0.18 * np.log(L["platelets_min"] / 200.0)
          + 0.035 * np.abs(L["sodium_min"] - 139.0)
          + 0.15 * np.log(L["wbc_max"] / 9.5) * (L["wbc_max"] > 9.5)
          + 0.12 * male + 0.20 * chf + 0.15 * (ckd & ~esrd)
          + 0.004 * (age - 63) - 0.030 * pos(age - 78)
          + N(0.6))                                   # unmeasured frailty/complications
    y = (U() < sig(lp)) & ~(early_exit & (U() < 0.88))

    # ---------------- 4. test ordering (separate random stream) ----------------
    V = lambda: rord.random(n)
    acu = sev + 0.5 * vent                # how sick the patient looks to the team
    M = {}
    cbc = V() < 0.987
    M["wbc_max"] = cbc & (V() > 0.002)
    M["platelets_min"] = cbc & (V() > 0.003)
    M["hematocrit_min"] = cbc | (V() < sig(-0.8 + 0.5 * acu + 0.8 * vent))  # blood-gas / spun Hct
    chem = V() < sig(4.4 + 0.3 * acu)
    gas_lytes = ~chem & (V() < sig(-1.0 + 0.5 * acu + 1.0 * vent))
    for c in ("bun_max", "creatinine_max", "bicarbonate_min", "aniongap_max"):
        M[c] = chem
    M["aniongap_max"] = chem & (V() > 0.003)
    M["creatinine_max"] = chem | (~chem & (V() < 0.15))
    M["bun_max"] = chem & (V() > 0.002)
    for c in ("sodium_min", "potassium_max", "glucose_max"):
        M[c] = chem | gas_lytes
    M["glucose_max"] = M["glucose_max"] & (V() > 0.004)
    # extended chemistry (Ca/Mg/Phos) rides on the basic panel
    M["calcium_min"] = chem & (V() < sig(2.3 + 0.45 * acu + f(csurg=-1.3, dka=0.8, panc=1.0,
                                                               sepsis=0.4, cardiac=-0.3, neuro=-0.2)
                                         + 0.6 * esrd + 0.4 * malig))
    M["inr_max"] = V() < sig(1.0 + 0.40 * acu + 2.2 * warf + 1.2 * cirr
                             + f(csurg=2.3, gibleed=1.6, liver=1.8, trauma=1.6, othsurg=1.1,
                                 neuro=1.0, cardiac=0.9, sepsis=0.6, panc=0.5, dka=-0.9,
                                 overdose=-0.2, resp=0.0, othmed=-0.1))
    M["lactate_max"] = V() < sig(-1.05 + 0.60 * sev + 1.0 * vent + 0.50 * pos(hyp)
                                 + f(sepsis=1.3, csurg=1.3, trauma=1.0, liver=0.7, panc=0.7,
                                     dka=0.7, gibleed=0.3, othsurg=0.5, resp=0.2,
                                     neuro=-0.6, cardiac=-0.3, overdose=0.3))
    # hepatic panel ordered on suspicion: AST/ALT/bili go together
    lft = V() < sig(-0.95 + 0.45 * sev + 0.35 * pos(hyp) + 1.5 * cirr + 0.4 * malig
                    + f(liver=2.5, panc=3.2, sepsis=1.0, overdose=1.7, gibleed=0.9,
                        resp=0.25, othmed=0.35, dka=0.4, cardiac=0.1, trauma=0.1,
                        neuro=-0.4, csurg=-1.1, othsurg=0.1)
                    + 1.5 * shockliver + 2.0 * apap)
    M["ast_max"] = lft
    M["alt_max"] = lft & (V() > 0.004)
    M["bilirubin_max"] = lft & (V() > 0.015)
    M["albumin_min"] = np.where(lft, V() < sig(0.75 + 0.25 * sev + 0.6 * cirr + 0.3 * malig),
                                V() < sig(-2.9 + 0.3 * sev + 0.5 * esrd + 0.4 * malig))
    M["ldh_max"] = V() < sig(-3.1 + 0.30 * sev + 1.2 * lft + 1.2 * malig
                             + f(resp=0.7, liver=0.3, sepsis=0.3, cardiac=0.3, panc=0.8,
                                 csurg=-1.0, trauma=-0.5, neuro=-0.4)
                             + 0.8 * (L["platelets_min"] < 60))    # hemolysis / TMA work-up
    M["lipase_max"] = V() < sig(-3.5 + 1.5 * lft + 0.15 * sev
                                + f(panc=6.0, gibleed=0.7, liver=0.6, dka=1.5, sepsis=0.5,
                                    overdose=0.3, othsurg=0.4, trauma=0.3, csurg=-1.2,
                                    neuro=-0.6, cardiac=-0.2))

    out = {"age": np.rint(age), "male": male, "outcome": y.astype(int)}
    for c in COLS[2:-1]:
        out[c] = np.where(M[c], np.round(L[c], DEC[c]), np.nan)
    return out


def fmt(v, d):
    if v != v:
        return ""
    return str(int(round(v))) if d == 0 else f"{v:.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    out = simulate(n)
    cols = [np.asarray(out[c], dtype=float) for c in COLS]
    decs = [DEC[c] for c in COLS]
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(",".join(COLS) + "\n")
        for i in range(n):
            fh.write(",".join(fmt(col[i], d) for col, d in zip(cols, decs)) + "\n")


if __name__ == "__main__":
    main()
