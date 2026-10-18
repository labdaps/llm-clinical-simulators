"""Knowledge-only simulator: adult ICU patients with a principal discharge diagnosis of
heart failure, still in the ICU 30 h after admission. Labs = most abnormal value in the
first 24 h; outcome = in-hospital death.

Usage: python simulador.py N saida.csv

Structure (generative / causal):
  1. Latents: precipitating subtype (congestive ADHF, ischemic/ACS, infection-triggered,
     cardiogenic shock, arrhythmia), comorbid state (CKD, ESRD on dialysis, diabetes,
     warfarin, chronic liver disease, COPD, malignancy), global severity, and organ-level
     latents (hypoperfusion, venous congestion, inflammation, acute kidney injury,
     hepatic injury, chronic frailty/malnutrition).
  2. Inclusion filter: early death (<30 h) and early ICU discharge (<30 h) are removed,
     as the specification requires.
  3. Labs conditional on latents (log-normal / skewed, correlated via shared latents,
     physiological bounds).
  4. Outcome: logistic function of latents and labs.
  5. Test-ordering model on a separate random stream: routine panels (BMP, CBC) drawn
     together, suspicion-driven tests (lactate, LFTs, LDH, INR, lipase) depending on
     perceived sickness.
Only standard library + numpy. Fixed seed, deterministic.
"""
import csv
import sys

import numpy as np

SEED = 20261016

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# subtype: 0 congestive ADHF, 1 ischemic/ACS-triggered, 2 infection-triggered,
#          3 cardiogenic shock / low output, 4 arrhythmia-triggered
SUBTYPE_P = np.array([0.46, 0.16, 0.16, 0.12, 0.10])
# mean shifts by subtype: (hypoperfusion, congestion, inflammation, severity)
SUB_HP = np.array([0.0, 0.6, 0.5, 1.9, 0.3])
SUB_CG = np.array([0.6, 0.1, 0.0, 0.5, 0.2])
SUB_INF = np.array([0.0, 0.3, 1.7, 0.5, 0.0])
SUB_SEV = np.array([-0.2, 0.2, 0.4, 0.9, -0.1])
SUB_LOGIT = np.array([0.0, 0.15, 0.30, 0.35, -0.20])  # residual subtype effect on death

OUTCOME_B0 = -4.40  # intercept chosen so the in-hospital death rate is ~13 %


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sdlog, shift, n):
    return np.exp(np.log(median) + shift + sdlog * rng.standard_normal(n))


def pos(x):
    return np.maximum(x, 0.0)


def sample_candidates(rng, n):
    """Latent state for n candidate ICU admissions (before the 30 h filter)."""
    d = {}
    sub = rng.choice(5, size=n, p=SUBTYPE_P)
    d["sub"] = sub

    # demographics: HF ICU patients are old; shock/ischemic a bit younger
    age_mean = np.array([74.0, 70.0, 74.0, 66.0, 75.0])[sub]
    age = age_mean + 13.0 * rng.standard_normal(n)
    age = np.clip(age, 18, 99)
    # left skew: compress the very young tail (few young adults with HF in the ICU)
    young = age < 35
    age[young] = 35 + (age[young] - 35) * 0.5
    age = np.clip(np.round(age), 18, 99)
    d["age"] = age
    d["male"] = (rng.random(n) < np.where(sub == 1, 0.62, 0.54)).astype(int)
    a = (age - 72.0) / 10.0

    # comorbid state
    d["esrd"] = rng.random(n) < 0.07
    d["ckd"] = d["esrd"] | (rng.random(n) < sigmoid(-0.3 + 0.35 * a))
    d["dm"] = rng.random(n) < sigmoid(-0.15 - 0.15 * a)
    d["warf"] = rng.random(n) < sigmoid(-1.25 + 0.2 * a + 0.6 * (sub == 4))
    d["liver"] = rng.random(n) < 0.06
    d["copd"] = rng.random(n) < 0.28
    d["cancer"] = rng.random(n) < 0.09

    # global severity and organ latents (standard-normal scale, shared -> correlations)
    sev = SUB_SEV[sub] + 0.15 * a + rng.standard_normal(n)
    hp = SUB_HP[sub] + 0.55 * sev + 0.7 * rng.standard_normal(n)        # hypoperfusion
    cg = SUB_CG[sub] + 0.25 * sev + 0.9 * rng.standard_normal(n)        # venous congestion
    inf = SUB_INF[sub] + 0.25 * sev + 0.8 * rng.standard_normal(n)      # inflammation
    aki = 0.45 * pos(hp) + 0.3 * cg + 0.2 * sev + 0.25 * d["ckd"] + 0.7 * rng.standard_normal(n)
    hep = 0.25 * hp + 0.9 * pos(hp - 1.0) ** 1.5 + 0.25 * cg + 0.9 * d["liver"] \
        + 0.5 * rng.standard_normal(n)                                   # hepatic injury
    frail = 0.3 * a + 0.5 * d["cancer"] + 0.4 * d["ckd"] + 0.5 * d["liver"] \
        + 0.8 * rng.standard_normal(n)                                   # chronic frailty
    d.update(sev=sev, hp=hp, cg=cg, inf=inf, aki=aki, hep=hep, frail=frail)
    return d


def inclusion_mask(rng, d):
    """Exclude stays ending (death or ICU discharge) before 30 h."""
    n = len(d["sev"])
    p_early_death = sigmoid(-5.2 + 1.0 * d["sev"] + 0.9 * pos(d["hp"]))
    # mild congestive patients often step down within a day
    p_early_out = sigmoid(0.1 - 0.9 * d["sev"] - 0.4 * pos(d["hp"]) - 0.3 * d["cg"]
                          - 0.3 * (d["sub"] == 3))
    early_death = rng.random(n) < p_early_death
    early_out = rng.random(n) < p_early_out
    return ~(early_death | early_out)


def sample_labs(rng, d):
    n = len(d["sev"])
    sev, hp, cg, inf, aki, hep, frail = (d[k] for k in
                                         ("sev", "hp", "cg", "inf", "aki", "hep", "frail"))
    z = lambda: rng.standard_normal(n)  # noqa: E731
    L = {}

    # renal
    base_cr = np.where(d["esrd"], lognorm(rng, 6.0, 0.30, 0, n),
                       np.where(d["ckd"], lognorm(rng, 1.7, 0.30, 0, n),
                                lognorm(rng, 0.95, 0.20, 0, n)))
    base_cr = base_cr * np.where(d["male"] == 1, 1.15, 0.9)
    aki_fac = np.exp(np.clip(0.10 + 0.25 * aki, -0.05, 1.6))
    cr = base_cr * np.where(d["esrd"], np.exp(0.1 * pos(aki)), aki_fac)
    L["creatinine_max"] = np.clip(cr, 0.2, 20.0)

    ratio = lognorm(rng, 21.0, 0.28, 0.12 * cg + 0.08 * pos(hp) + 0.08 * sev, n)
    ratio = np.where(d["esrd"], ratio * 0.45, ratio)
    L["bun_max"] = np.clip(L["creatinine_max"] * ratio, 4, 250)

    # electrolytes
    lcr = np.log(L["creatinine_max"])
    L["sodium_min"] = np.clip(137.5 - 1.8 * pos(cg) - 0.8 * pos(sev) - 0.6 * cg
                              - 2.5 * np.abs(z()) * (rng.random(n) < 0.35) + 2.8 * z(),
                              110, 158)
    L["potassium_max"] = np.clip(4.35 + 0.35 * lcr + 0.15 * pos(hp) + 0.10 * aki
                                 + 0.45 * z(), 2.6, 8.0)
    lact = lognorm(rng, 1.35, 0.33, 0.33 * hp + 0.10 * inf + 0.25 * pos(hp - 1.5), n)
    L["lactate_max"] = np.clip(lact, 0.3, 25.0)
    acid = 1.8 * np.log(L["lactate_max"] / 1.3) + 1.3 * pos(lcr - 0.4)
    L["bicarbonate_min"] = np.clip(24.0 - 2.2 * acid + 2.5 * d["copd"]
                                   + 0.8 * pos(cg) - 0.5 * pos(sev) + 2.8 * z(), 5, 45)
    L["aniongap_max"] = np.clip(13.0 + 1.6 * acid + 0.6 * pos(sev) + 2.2 * z(), 4, 40)

    # glucose: diabetes + stress hyperglycaemia
    gl_med = np.where(d["dm"], 190.0, 130.0)
    gl_sd = np.where(d["dm"], 0.33, 0.22)
    L["glucose_max"] = np.clip(np.exp(np.log(gl_med) + 0.08 * pos(sev) + 0.10 * pos(hp)
                                      + gl_sd * z()), 50, 1200)

    # albumin, calcium
    L["albumin_min"] = np.clip(3.45 - 0.22 * inf - 0.22 * frail - 0.12 * pos(sev)
                               - 0.08 * cg + 0.40 * z(), 1.0, 5.2)
    L["calcium_min"] = np.clip(8.65 + 0.55 * (L["albumin_min"] - 3.4) - 0.15 * pos(aki)
                               - 0.12 * pos(sev) - 0.10 * pos(hp) + 0.42 * z(), 5.0, 12.0)

    # haematology
    L["wbc_max"] = np.clip(lognorm(rng, 9.3, 0.30, 0.28 * inf + 0.12 * pos(hp)
                                   + 0.06 * sev, n), 0.5, 80)
    L["hematocrit_min"] = np.clip(34.0 + 2.5 * (d["male"] - 0.5) - 2.2 * d["ckd"]
                                  - 1.0 * d["cancer"] - 1.0 * pos(sev) - 0.6 * inf
                                  - 0.8 * frail + 4.8 * z(), 14, 60)
    L["platelets_min"] = np.clip(lognorm(rng, 205.0, 0.36, -0.10 * pos(hp)
                                         - 0.12 * pos(inf - 1.0) - 0.45 * d["liver"]
                                         - 0.07 * pos(sev) + 0.06 * inf, n), 5, 900)

    # liver
    ast = lognorm(rng, 30.0, 0.55, 0.28 * hep + 0.95 * pos(hp - 1.0) ** 1.5, n)
    L["ast_max"] = np.clip(ast, 6, 15000)
    L["alt_max"] = np.clip(np.exp(np.log(L["ast_max"]) - 0.10
                                  - 0.12 * pos(hp - 1.0) + 0.35 * z()), 3, 10000)
    L["bilirubin_max"] = np.clip(lognorm(rng, 0.8, 0.45, 0.22 * cg + 0.12 * pos(hp)
                                         + 0.12 * inf + 0.7 * d["liver"], n), 0.1, 40)
    L["ldh_max"] = np.clip(np.exp(np.log(260.0) + 0.45 * (np.log(L["ast_max"]) - np.log(30))
                                  + 0.06 * inf + 0.25 * z()), 90, 12000)

    # coagulation
    inr_warf = lognorm(rng, 2.1, 0.32, 0.06 * pos(hep), n)
    inr_none = 1.10 * np.exp(0.06 * pos(hep) + 0.25 * d["liver"] + 0.04 * pos(sev)
                             + 0.08 * z())
    L["inr_max"] = np.clip(np.where(d["warf"], inr_warf, inr_none), 0.8, 15)

    # lipase: mostly reflects renal clearance and splanchnic hypoperfusion
    L["lipase_max"] = np.clip(lognorm(rng, 32.0, 0.62, 0.25 * pos(lcr) + 0.12 * pos(hp), n),
                              3, 5000)
    return L


def outcome_logit(d, L):
    a = (d["age"] - 72.0) / 10.0
    lp = (OUTCOME_B0
          + 0.30 * a
          + 0.55 * d["sev"]
          + 0.30 * pos(d["hp"])
          + 0.15 * d["inf"]
          + 0.20 * d["frail"]
          + 0.60 * d["cancer"]
          + 0.40 * d["liver"]
          + SUB_LOGIT[d["sub"]]
          # labs (textbook prognostic markers in ADHF / cardiac ICU)
          + 0.32 * np.log(L["bun_max"] / 30.0)
          + 0.07 * np.log(L["creatinine_max"] / 1.3)
          + 0.28 * np.log(L["lactate_max"] / 1.5)
          + 0.04 * pos(135.0 - L["sodium_min"])
          + 0.03 * pos(22.0 - L["bicarbonate_min"])
          + 0.03 * pos(L["aniongap_max"] - 14.0)
          + 0.21 * pos(L["potassium_max"] - 5.0)
          + 0.21 * np.log(L["bilirubin_max"] / 0.8)
          + 0.10 * np.log(L["ast_max"] / 30.0)
          + 0.10 * np.log(L["ldh_max"] / 260.0)
          - 0.32 * (L["albumin_min"] - 3.4)
          - 0.17 * np.log(L["platelets_min"] / 200.0)
          + 0.21 * np.log(L["wbc_max"] / 9.0)
          - 0.01 * (L["hematocrit_min"] - 33.0)
          + 0.14 * np.log(L["inr_max"] / 1.2) * (~d["warf"])
          + 0.10 * np.log(L["glucose_max"] / 150.0) * (~d["dm"])
          - 0.07 * (L["calcium_min"] - 8.5))
    return lp


def ordering_mask(rng, d, L):
    """True = measured. Separate random stream. Driven by perceived sickness."""
    n = len(d["sev"])
    # clinician-perceived sickness: noisy view of latent state
    sick = 0.6 * d["sev"] + 0.5 * pos(d["hp"]) + 0.3 * pos(d["inf"]) + 0.5 * rng.standard_normal(n)
    shock = d["sub"] == 3
    infx = d["sub"] == 2
    isch = d["sub"] == 1
    u = lambda: rng.random(n)  # noqa: E731
    M = {}

    # basic metabolic panel: routine daily, drawn together (incl. calculated anion gap)
    bmp = u() < 0.985
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        M[c] = bmp.copy()
    M["glucose_max"] = bmp & (u() < 0.995)
    M["calcium_min"] = bmp & (u() < sigmoid(2.0 + 0.4 * sick))       # often add-on to BMP

    # complete blood count
    cbc = u() < 0.975
    M["wbc_max"] = cbc.copy()
    M["hematocrit_min"] = cbc.copy()
    M["platelets_min"] = cbc & (u() < 0.995)

    # coagulation: warfarin, shock, liver, cath lab / heparin, line placement
    M["inr_max"] = u() < sigmoid(0.4 + 0.5 * sick + 2.5 * d["warf"] + 0.9 * isch
                                 + 0.8 * shock + 1.0 * d["liver"])

    # hepatic panel: suspicion of congestion/shock liver, infection, sick patients
    lft = u() < sigmoid(-0.6 + 0.7 * sick + 0.4 * pos(d["cg"]) + 0.8 * shock
                        + 0.5 * infx + 1.2 * d["liver"])
    M["ast_max"] = lft.copy()
    M["alt_max"] = lft & (u() < 0.99)
    M["bilirubin_max"] = lft & (u() < 0.96)
    M["albumin_min"] = np.where(lft, u() < 0.80, u() < 0.12)

    # lactate: ordered on suspicion of hypoperfusion / sepsis
    M["lactate_max"] = u() < sigmoid(-1.3 + 1.0 * sick + 1.6 * shock + 1.0 * infx)

    # LDH: shock liver, haemolysis, ACS work-up; mostly with LFTs
    M["ldh_max"] = u() < sigmoid(-2.6 + 0.6 * sick + 1.0 * lft + 0.6 * shock + 0.3 * isch)

    # lipase: abdominal symptoms or deranged LFTs, usually from the ED panel
    M["lipase_max"] = u() < sigmoid(-2.4 + 1.0 * lft + 0.3 * sick + 0.3 * infx)
    return M


def fmt(col, v):
    if col in ("platelets_min", "bun_max", "glucose_max", "sodium_min", "bicarbonate_min",
               "aniongap_max", "ast_max", "alt_max", "ldh_max", "lipase_max"):
        return str(int(round(v)))
    if col == "inr_max":
        return f"{v:.2f}"
    return f"{v:.1f}"


def simulate(n_out):
    ss = np.random.SeedSequence(SEED)
    s_lat, s_sel, s_lab, s_out, s_ord = ss.spawn(5)
    r_lat, r_sel, r_lab, r_out, r_ord = (np.random.default_rng(s) for s in
                                         (s_lat, s_sel, s_lab, s_out, s_ord))
    kept = []
    total = 0
    batch = 50000
    while total < n_out:
        d = sample_candidates(r_lat, batch)
        keep = inclusion_mask(r_sel, d)
        d = {k: v[keep] for k, v in d.items()}
        kept.append(d)
        total += int(keep.sum())
    d = {k: np.concatenate([b[k] for b in kept])[:n_out] for k in kept[0]}
    L = sample_labs(r_lab, d)
    p = sigmoid(outcome_logit(d, L))
    y = (r_out.random(n_out) < p).astype(int)
    M = ordering_mask(r_ord, d, L)
    return d, L, y, M


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    d, L, y, M = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(d["age"][i])), str(int(d["male"][i]))]
            for c in COLUMNS[2:-1]:
                row.append(fmt(c, L[c][i]) if M[c][i] else "")
            row.append(str(int(y[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
