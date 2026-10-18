"""Knowledge-only simulator: adult ICU patients with ischemic stroke still in the ICU at 30 h.

Usage:  python simulador.py N saida.csv

Structure (generative / causal):
  1. Latent state: demographics, stroke subtype, neurological severity, comorbidities
     (diabetes, CKD/dialysis, AF with warfarin/DOAC, heart failure, cancer, chronic liver
     disease), acute complications (intubation, aspiration/infection, shock, AKI,
     cerebral edema treated with hyperosmolar therapy, stress response).
  2. First-24 h "worst" lab values conditional on the latent state (log-normal or
     bounded-normal, shared latent drivers + shared noise to induce lab correlations).
  3. In-hospital death: logistic function of latent state + labs.
  4. Test-ordering model on a separate random stream: panels (CBC, BMP, hepatic panel)
     go missing together; lactate, INR, LDH, lipase are suspicion-driven.
Only Python standard library + numpy. Fixed seed -> deterministic output.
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

DECIMALS = {
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
    "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0,
}

# Intercept of the outcome model, tuned once so that in-hospital mortality is ~15-16 %.
OUTCOME_INTERCEPT = -4.10


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_latents(n, rng):
    L = {}
    # --- demographics -------------------------------------------------------------
    age = np.where(rng.random(n) < 0.12,
                   rng.normal(52, 11, n),      # younger: dissection, cardioembolic, ESUS
                   rng.normal(72, 12, n))
    age = np.clip(age, 18, 100)
    L["age"] = age
    L["male"] = (rng.random(n) < np.where(age > 80, 0.42, 0.54)).astype(int)
    a10 = (age - 70) / 10.0

    # --- comorbidities ------------------------------------------------------------
    L["diabetes"] = rng.random(n) < sigmoid(-0.75 + 0.10 * a10)
    L["ckd"] = rng.random(n) < sigmoid(-2.0 + 0.45 * a10 + 0.6 * L["diabetes"])
    L["dialysis"] = L["ckd"] & (rng.random(n) < 0.12)
    L["af"] = rng.random(n) < sigmoid(-1.35 + 0.55 * a10)
    u = rng.random(n)
    L["warfarin"] = L["af"] & (u < 0.25)
    L["doac"] = L["af"] & (u >= 0.25) & (u < 0.55)
    L["hf"] = rng.random(n) < sigmoid(-2.2 + 0.35 * a10 + 0.9 * L["af"])
    L["cancer"] = rng.random(n) < sigmoid(-2.6 + 0.15 * a10)
    L["liver"] = rng.random(n) < 0.035
    L["alcohol"] = rng.random(n) < np.where(L["male"] == 1, 0.07, 0.03)

    # --- stroke subtype ----------------------------------------------------------
    # 0 minor/post-reperfusion monitoring that still stayed >30 h
    # 1 large hemispheric (MCA/ICA) infarct, often cardioembolic
    # 2 posterior circulation / brainstem (basilar)
    # 3 moderate infarct admitted to ICU for medical reasons / complications
    p_sub = np.array([0.30, 0.33, 0.15, 0.22])
    logits = np.log(p_sub)[None, :] + np.zeros((n, 4))
    logits[:, 1] += 0.6 * L["af"]
    logits[:, 3] += 0.5 * L["hf"] + 0.3 * L["ckd"] + 0.3 * L["cancer"]
    pr = np.exp(logits)
    pr /= pr.sum(axis=1, keepdims=True)
    cum = pr.cumsum(axis=1)
    sub = (rng.random(n)[:, None] > cum).sum(axis=1)
    L["subtype"] = sub

    # neurological severity (standardised, ~ NIHSS on latent scale)
    mu_neuro = np.array([-0.9, 0.7, 0.5, -0.2])[sub]
    neuro = mu_neuro + 0.75 * rng.standard_normal(n) + 0.05 * a10
    L["neuro"] = neuro

    # cerebral edema needing hyperosmolar therapy (mostly large hemispheric infarcts)
    L["edema_tx"] = rng.random(n) < sigmoid(-3.2 + 1.5 * neuro + 0.9 * (sub == 1) - 0.25 * a10)
    # hemicraniectomy among younger patients with edema
    L["craniectomy"] = L["edema_tx"] & (rng.random(n) < sigmoid(-1.0 - 0.8 * a10))
    # intubation: depressed consciousness, brainstem, airway
    L["intubated"] = rng.random(n) < sigmoid(-1.4 + 1.1 * neuro + 0.9 * (sub == 2)
                                            + 1.0 * L["craniectomy"])
    # aspiration pneumonia / infection
    L["infection"] = rng.random(n) < sigmoid(-2.2 + 0.6 * neuro + 0.8 * L["intubated"]
                                            + 0.15 * a10 + 0.5 * (sub == 3))
    # shock (septic/cardiogenic) requiring vasopressors beyond BP management
    L["shock"] = rng.random(n) < sigmoid(-4.0 + 1.6 * L["infection"] + 0.9 * L["hf"]
                                        + 0.5 * L["intubated"] + 0.6 * (sub == 3))
    # continuous systemic inflammation / illness severity
    sys_ = (0.55 * rng.standard_normal(n) + 0.9 * L["infection"] + 1.2 * L["shock"]
            + 0.15 * neuro + 0.4 * L["cancer"] + 0.3 * (sub == 3))
    L["sys"] = sys_
    # acute kidney injury (contrast, hypovolemia, sepsis)
    L["aki"] = rng.random(n) < sigmoid(-2.7 + 0.8 * L["ckd"] + 0.7 * sys_ + 0.9 * L["shock"]
                                      + 0.4 * L["hf"])
    # hepatic congestion/ischemia latent
    L["hep"] = (1.4 * L["liver"] + 0.6 * L["alcohol"] + 1.2 * L["shock"] + 0.35 * L["hf"]
                + 0.2 * sys_ + 0.3 * rng.standard_normal(n))
    # volume depletion / hemoconcentration
    L["dry"] = 0.6 * rng.standard_normal(n) + 0.2 * neuro + 0.2 * a10
    # rare acute pancreatitis / abdominal process; occasional hemolysis/TMA picture
    L["pancreas"] = rng.random(n) < 0.012 + 0.02 * L["alcohol"]
    L["seizure"] = rng.random(n) < sigmoid(-3.0 + 0.4 * neuro)
    return L


def simulate_labs(L, rng):
    n = L["age"].shape[0]
    a10 = (L["age"] - 70) / 10.0
    male = L["male"]
    z = lambda: rng.standard_normal(n)
    lab = {}

    # renal function: creatinine and BUN share a renal latent
    ckd_sev = L["ckd"] * np.abs(0.55 + 0.35 * z())
    log_cr = (np.log(0.85) + 0.18 * male + 0.04 * a10 + 0.75 * ckd_sev
              + 0.55 * L["aki"] * np.abs(0.8 + 0.4 * z()) + 0.06 * L["sys"] + 0.15 * z())
    log_cr = np.where(L["dialysis"], np.log(6.5) + 0.35 * z(), log_cr)
    cr = np.clip(np.exp(log_cr), 0.3, 18.0)
    lab["creatinine_max"] = cr
    log_bun = (np.log(15) + 0.8 * (np.log(cr) - np.log(0.9)) + 0.15 * L["dry"]
               + 0.15 * L["hf"] + 0.08 * L["sys"] + 0.05 * a10 + 0.18 * z())
    lab["bun_max"] = np.clip(np.exp(log_bun), 3, 200)
    renal = np.log(cr / 0.9)

    # CBC
    log_wbc = (np.log(8.6) + 0.10 * L["neuro"] + 0.22 * L["sys"] + 0.25 * L["infection"]
               + 0.1 * L["seizure"] + 0.12 * L["edema_tx"] + 0.25 * z())
    lab["wbc_max"] = np.clip(np.exp(log_wbc), 0.4, 80)
    hct = (39.5 + 3.5 * male - 0.8 * a10 - 4.0 * L["ckd"] - 3.0 * L["cancer"]
           - 1.2 * L["sys"] - 1.5 * L["craniectomy"] + 1.2 * L["dry"] - 2.0 * L["liver"]
           + 4.0 * z())
    lab["hematocrit_min"] = np.clip(hct, 15, 60)
    log_plt = (np.log(215) - 0.18 * L["sys"] - 0.5 * L["liver"] - 0.2 * L["alcohol"]
               - 0.06 * a10 + 0.10 * L["cancer"] * z() - 0.05 * male + 0.30 * z())
    lab["platelets_min"] = np.clip(np.exp(log_plt), 5, 900)

    # glucose: diabetes + stress hyperglycaemia
    log_glu = (np.log(128) + 0.42 * L["diabetes"] + 0.07 * L["neuro"] + 0.08 * L["sys"]
               + 0.05 * L["edema_tx"] + (0.28 + 0.10 * L["diabetes"]) * z())
    lab["glucose_max"] = np.clip(np.exp(log_glu), 40, 1200)

    # lactate
    log_lac = (np.log(1.4) + 0.75 * L["shock"] + 0.18 * L["sys"] + 0.45 * L["seizure"]
               + 0.12 * L["hep"] + 0.08 * L["neuro"] + 0.35 * z())
    lac = np.clip(np.exp(log_lac), 0.3, 25)
    lab["lactate_max"] = lac

    # acid-base: anion gap and bicarbonate share drivers
    ag_noise = z()
    ag = (11.5 + 0.9 * (lac - 1.4) + 2.4 * np.clip(renal, 0, None) + 1.5 * L["dialysis"]
          + 0.6 * L["diabetes"] * (lab["glucose_max"] > 300) * 3 + 2.0 * ag_noise)
    lab["aniongap_max"] = np.clip(ag, 3, 40)
    hco3 = (24.0 - 0.55 * (ag - 11.5) - 0.6 * L["sys"] - 0.4 * L["edema_tx"]
            + 1.6 * z())
    lab["bicarbonate_min"] = np.clip(hco3, 4, 45)

    # sodium: hyperosmolar therapy pushes up; HF/SIADH/thiazides/hyperglycaemia push down
    na = (138.0 - 1.8 * L["hf"] - 1.0 * L["sys"] - 0.012 * (lab["glucose_max"] - 130)
          + 1.0 * L["dry"] - 0.5 * a10 + 5.0 * L["edema_tx"] * np.abs(1 + 0.6 * z())
          + 2.6 * z())
    lab["sodium_min"] = np.clip(na, 105, 175)

    # potassium max
    k = (4.15 + 0.45 * np.clip(renal, 0, None) + 0.35 * L["dialysis"]
         + 0.04 * (24 - lab["bicarbonate_min"]) + 0.15 * L["hf"] + 0.4 * z())
    lab["potassium_max"] = np.clip(k, 2.2, 8.5)

    # liver panel: AST and ALT share hepatocellular noise
    hc = z()
    log_ast = (np.log(24) + 0.75 * L["hep"] + 0.15 * L["seizure"]
               + 0.10 * L["sys"] + 0.30 * hc + 0.22 * z())
    lab["ast_max"] = np.clip(np.exp(log_ast), 6, 15000)
    log_alt = (np.log(20) + 0.65 * L["hep"] - 0.06 * a10 + 0.10 * male - 0.2 * L["alcohol"]
               + 0.38 * hc + 0.25 * z())
    lab["alt_max"] = np.clip(np.exp(log_alt), 3, 12000)
    log_bili = (np.log(0.6) + 0.55 * L["hep"] + 0.12 * L["sys"] + 0.12 * male
                + 0.38 * z())
    lab["bilirubin_max"] = np.clip(np.exp(log_bili), 0.1, 40)
    alb = (3.75 - 0.08 * a10 - 0.35 * L["sys"] - 0.25 * L["hep"] - 0.35 * L["cancer"]
           - 0.2 * L["ckd"] - 0.15 * L["hf"] + 0.38 * z())
    lab["albumin_min"] = np.clip(alb, 1.0, 5.3)

    # calcium tracks albumin
    ca = (8.85 + 0.75 * (alb - 3.75) - 0.25 * L["sys"] - 0.25 * np.clip(renal, 0, None)
          + 0.3 * L["cancer"] * (z() > 1.3) * 2 + 0.38 * z())
    lab["calcium_min"] = np.clip(ca, 4.5, 15)

    # LDH: tissue injury, hemolysis, malignancy, infarct size
    log_ldh = (np.log(235) + 0.35 * L["shock"] + 0.3 * L["cancer"] + 0.08 * L["neuro"]
               + 0.25 * L["hep"] + 0.08 * L["sys"] + 0.28 * z())
    lab["ldh_max"] = np.clip(np.exp(log_ldh), 90, 10000)

    # INR: warfarin, liver, consumption
    log_inr = (np.log(1.07) + L["warfarin"] * (np.log(1.9) + 0.35 * z())
               + 0.06 * L["doac"] + 0.22 * np.clip(L["hep"], 0, None)
               + 0.04 * L["sys"] + 0.06 * z())
    lab["inr_max"] = np.clip(np.exp(log_inr), 0.8, 12)

    # lipase
    log_lip = (np.log(30) + 0.35 * np.clip(renal, 0, None) + 2.2 * L["pancreas"]
               + 0.1 * L["sys"] + 0.55 * z())
    lab["lipase_max"] = np.clip(np.exp(log_lip), 3, 6000)
    return lab


def simulate_outcome(L, lab, rng):
    a10 = (L["age"] - 70) / 10.0
    lp = (OUTCOME_INTERCEPT
          + 0.42 * a10
          + 1.05 * L["neuro"]
          + 0.55 * L["edema_tx"] - 0.5 * L["craniectomy"]
          + 0.75 * L["intubated"]
          + 0.45 * (L["subtype"] == 2)
          + 0.45 * L["infection"] + 0.9 * L["shock"]
          + 0.55 * L["cancer"] + 0.3 * L["hf"] + 0.6 * L["liver"]
          + 0.3 * L["aki"]
          # labs (the measurable signal)
          + 0.45 * np.log(lab["glucose_max"] / 130)
          + 0.40 * np.log(lab["bun_max"] / 16)
          + 0.12 * np.log(lab["creatinine_max"] / 0.9)
          + 0.35 * np.log(lab["lactate_max"] / 1.4)
          + 0.40 * np.log(lab["wbc_max"] / 9)
          - 0.05 * (lab["bicarbonate_min"] - 24)
          + 0.03 * (lab["aniongap_max"] - 12)
          - 0.40 * (lab["albumin_min"] - 3.7)
          - 0.18 * (lab["calcium_min"] - 8.8)
          - 0.025 * (lab["hematocrit_min"] - 38)
          - 0.25 * np.log(lab["platelets_min"] / 210)
          + 0.20 * np.clip(lab["potassium_max"] - 4.5, 0, None)
          + 0.006 * (np.clip(135 - lab["sodium_min"], 0, None) ** 2)
          + 0.004 * (np.clip(lab["sodium_min"] - 145, 0, None) ** 2)
          + 0.12 * np.log(lab["ast_max"] / 25)
          + 0.15 * np.log(lab["bilirubin_max"] / 0.6)
          + 0.15 * np.log(lab["ldh_max"] / 240)
          + 0.45 * np.log(lab["inr_max"] / 1.1))
    p = sigmoid(lp)
    return (rng.random(p.shape[0]) < p).astype(int), p


def simulate_ordering(L, lab, rng):
    """Returns dict col -> boolean 'measured' mask. Uses its own random stream."""
    n = L["age"].shape[0]
    sick = L["sys"] + 0.4 * L["neuro"] + 0.8 * L["intubated"]  # clinician-perceived acuity
    m = {}

    # a small fraction had all admission labs drawn in the ED just before ICU arrival and
    # no repeat until after the 24 h window would close; they are more often stable
    late_draw = rng.random(n) < sigmoid(-3.6 - 0.6 * sick)

    # CBC panel (wbc, hct, platelets) drawn together; hct also on ABG/occasional H&H
    cbc = (rng.random(n) < 0.975) & ~late_draw
    m["wbc_max"] = cbc & (rng.random(n) < 0.998)
    m["platelets_min"] = cbc & (rng.random(n) < 0.997)
    m["hematocrit_min"] = cbc | (rng.random(n) < 0.3 * L["intubated"])

    # Basic metabolic panel: Na, K, HCO3, BUN, Cr, glucose; anion gap computed from it
    bmp = (rng.random(n) < 0.98) & ~late_draw
    for c in ["sodium_min", "potassium_max", "bicarbonate_min", "bun_max",
              "creatinine_max", "glucose_max", "aniongap_max"]:
        m[c] = bmp.copy()
    m["potassium_max"] |= rng.random(n) < 0.3 * L["intubated"]  # blood gas K
    m["sodium_min"] |= L["edema_tx"] & (rng.random(n) < 0.8)    # q6h Na checks
    # calcium: usually part of the chem-10 add-ons (Ca/Mg/Phos), ordered on most ICU days
    m["calcium_min"] = bmp & (rng.random(n) < sigmoid(2.0 + 0.4 * sick))

    # coagulation: stroke workup, thrombolysis follow-up, anticoagulation, procedures
    p_inr = sigmoid(0.15 + 1.6 * L["warfarin"] + 0.5 * L["doac"] + 0.5 * L["hep"]
                    + 0.35 * sick + 0.9 * L["craniectomy"] + 0.4 * (L["subtype"] == 1)
                    - 0.3 * (L["subtype"] == 0))
    m["inr_max"] = (rng.random(n) < p_inr) & ~(late_draw & (rng.random(n) < 0.8))

    # hepatic function panel: AST, ALT, bilirubin (+ albumin) drawn together
    p_lft = sigmoid(-0.85 + 0.55 * sick + 1.3 * L["liver"] + 0.6 * L["alcohol"]
                    + 1.2 * L["shock"] + 0.3 * L["cancer"] + 0.4 * (L["subtype"] == 3))
    lft = rng.random(n) < p_lft
    m["ast_max"] = lft & (rng.random(n) < 0.995)
    m["alt_max"] = lft & (rng.random(n) < 0.995)
    m["bilirubin_max"] = lft & (rng.random(n) < 0.985)
    # albumin: mostly with the hepatic panel (CMP); occasionally alone (nutrition, calcium)
    m["albumin_min"] = np.where(lft, rng.random(n) < 0.88,
                                rng.random(n) < sigmoid(-3.0 + 0.4 * sick))

    # lactate: ordered on suspicion of sepsis/shock/hypoperfusion; ABG add-on if intubated
    p_lac = sigmoid(-1.6 + 0.9 * L["sys"] + 1.8 * L["shock"] + 0.9 * L["infection"]
                    + 0.7 * L["intubated"] + 0.8 * L["seizure"])
    m["lactate_max"] = rng.random(n) < p_lac

    # LDH: hemolysis/TMA work-up, malignancy, unexplained transaminitis; often with LFTs
    p_ldh = sigmoid(-3.2 + 0.9 * lft + 0.9 * L["cancer"] + 0.6 * L["shock"]
                    + 0.6 * (lab["platelets_min"] < 100) + 0.2 * sick)
    m["ldh_max"] = rng.random(n) < p_ldh

    # lipase: abdominal complaint, alcohol, unexplained shock/acidosis, part of "sepsis
    # labs" in some hands
    p_lip = sigmoid(-3.0 + 0.9 * lft + 1.2 * L["alcohol"] + 3.0 * L["pancreas"]
                    + 0.4 * L["shock"] + 0.15 * sick)
    m["lipase_max"] = rng.random(n) < p_lip
    return m


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    ss = np.random.SeedSequence(SEED)
    s_lat, s_lab, s_out, s_ord = ss.spawn(4)
    L = simulate_latents(n, np.random.default_rng(s_lat))
    lab = simulate_labs(L, np.random.default_rng(s_lab))
    y, _ = simulate_outcome(L, lab, np.random.default_rng(s_out))
    meas = simulate_ordering(L, lab, np.random.default_rng(s_ord))  # separate stream

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        age = np.floor(L["age"]).astype(int)
        for i in range(n):
            row = [str(age[i]), str(int(L["male"][i]))]
            for c in COLUMNS[2:-1]:
                row.append(fmt(lab[c][i], DECIMALS[c]) if meas[c][i] else "")
            row.append(str(int(y[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
