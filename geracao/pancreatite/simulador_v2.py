"""
Knowledge-only simulator of an ICU cohort with acute pancreatitis (any diagnosis position).

Usage:  python simulador_v2.py N saida.csv

v2 = simulador.py (values and death identical, same seed, same draws) + a lab-ordering
model drawn from a SEPARATE random stream (see `ordering`). A lab that was not ordered in
the window is written as an empty cell. age, male and died are never empty.

Nothing here was fitted to data. Every number is a prior taken from clinical knowledge:
pathophysiology of acute pancreatitis and critical illness, Ranson / BISAP / APACHE II
components, revised Atlanta (persistent organ failure), typical tertiary ICU case mix.

Generative order:
  1. context   : primary pancreatitis (by etiology) vs pancreatitis as secondary problem
  2. host      : age, sex, diabetes, CKD/ESRD, cirrhosis, anticoagulation
  3. latents   : systemic severity, pancreatic inflammation, necrosis, then organ axes
                 (capillary leak/hemoconcentration, shock, renal, hepatocellular,
                 cholestasis, coagulopathy, ketoacidosis)
  4. labs      : conditional on latents, log-normal where right-skewed, clipped to
                 physiological bounds, with structural links (BUN~creatinine,
                 Ca~albumin, AG~lactate+ketones+uremia, HCO3~AG, LDH~AST, K~renal+pH)
  5. death     : logistic in latent state + host + the observed worst labs
"""
import csv
import sys

import numpy as np

SEED = 20261011

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "died",
]

# context groups ------------------------------------------------------------------
# primary pancreatitis, by etiology
BILIARY, ALCOHOL, HTG, ERCP_DRUG, IDIOPATHIC = 0, 1, 2, 3, 4
# pancreatitis as a secondary / complicating diagnosis, by dominant critical illness
SEPSIS, POSTOP_CARDIAC, LIVER, DKA, MALIG_OTHER = 5, 6, 7, 8, 9

GROUP_P = np.array([
    0.215, 0.150, 0.045, 0.035, 0.125,     # primary  = 0.57
    0.150, 0.085, 0.060, 0.040, 0.095,     # secondary = 0.43
])
AGE_MU = np.array([64, 47, 44, 58, 58, 65, 67, 54, 41, 63], dtype=float)
AGE_SD = np.array([16, 12, 11, 16, 17, 15, 12, 11, 14, 15], dtype=float)
P_MALE = np.array([0.45, 0.75, 0.65, 0.42, 0.52, 0.55, 0.63, 0.68, 0.50, 0.55])


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)
    N = lambda sd=1.0: rng.normal(0.0, sd, n)          # noqa: E731
    B = lambda p: (rng.random(n) < p).astype(float)    # noqa: E731

    # ---- 1. context -------------------------------------------------------------
    g = rng.choice(10, size=n, p=GROUP_P / GROUP_P.sum())
    primary = (g <= IDIOPATHIC).astype(float)
    is_ = lambda k: (g == k).astype(float)             # noqa: E731

    # ---- 2. host ----------------------------------------------------------------
    age = rng.normal(AGE_MU[g], AGE_SD[g])
    bad = (age < 18) | (age > 95)
    while bad.any():                                    # truncated normal by rejection
        age[bad] = rng.normal(AGE_MU[g[bad]], AGE_SD[g[bad]])
        bad = (age < 18) | (age > 95)
    a10 = (age - 60.0) / 10.0
    male = B(P_MALE[g])

    p_dm = 0.17 + 0.03 * a10 + 0.45 * is_(HTG) + 0.75 * is_(DKA)
    diabetes = B(np.clip(p_dm, 0.03, 0.97))
    ckd = B(expit(-2.6 + 0.35 * a10 + 0.6 * diabetes))
    esrd = ckd * B(0.22)
    p_cirr = 0.035 + 0.14 * is_(ALCOHOL) + 0.70 * is_(LIVER) + 0.03 * is_(SEPSIS)
    cirrhosis = B(p_cirr)
    anticoag = B(np.clip(0.04 + 0.035 * np.maximum(a10, 0) + 0.10 * is_(POSTOP_CARDIAC), 0, 0.5))
    malignancy = is_(MALIG_OTHER) * B(0.45)
    heavy_alcohol = np.maximum(is_(ALCOHOL), B(0.08 + 0.6 * is_(LIVER)))

    # ---- 3. latent state --------------------------------------------------------
    # systemic severity (think: standardized APACHE II / number of failing organs)
    grp_sev = np.array([0.00, -0.10, 0.10, -0.25, -0.05, 0.60, 0.30, 0.45, -0.45, 0.25])
    sev = (grp_sev[g] + 0.12 * a10 + 0.25 * cirrhosis + 0.15 * ckd + 0.25 * malignancy
           + N(1.0))

    # pancreatic inflammatory burden; in secondary cases usually mild / biochemical
    pinf = np.where(primary == 1, 0.9 + 0.45 * sev, -0.7 + 0.15 * sev) + N(0.8)
    necrosis = B(expit(-2.4 + 0.9 * pinf + 0.5 * sev) * np.where(primary == 1, 1.0, 0.25))

    # SIRS / inflammation
    sirs = 0.55 * sev + 0.35 * pinf + 0.5 * necrosis + 0.5 * is_(SEPSIS) + N(0.7)
    # capillary leak with third spacing -> hemoconcentration, prerenal azotemia
    leak = 0.6 * pinf + 0.3 * sev + N(0.7)
    # circulatory failure / tissue hypoperfusion
    shock = 0.75 * sev + 0.2 * leak + 0.5 * is_(SEPSIS) + 0.3 * is_(POSTOP_CARDIAC) + N(0.65)
    # acute kidney injury
    aki = 0.45 * sev + 0.35 * shock + 0.20 * leak + 0.3 * ckd + 0.3 * cirrhosis + N(0.75)
    # hepatocellular injury (ischemic hepatitis only in the shock tail)
    shock_liver = B(expit(-4.3 + 1.2 * shock))
    # cholestasis: stone / cholangitis in biliary disease, plus sepsis and cirrhosis
    obstruct = is_(BILIARY) * B(0.55)
    cholangitis = obstruct * B(0.25)
    sev = sev + 0.5 * cholangitis
    # coagulopathy / DIC axis
    coag = 0.6 * sev + 0.3 * shock + 0.4 * is_(SEPSIS) + N(0.7)
    # ketoacidosis (diabetic, or alcoholic/starvation)
    dka = np.maximum(is_(DKA), is_(HTG) * diabetes * B(0.20))
    aka = (1 - dka) * heavy_alcohol * B(0.12)
    # bleeding / hemodilution after surgery or in portal hypertension
    bleed = B(np.clip(0.04 + 0.22 * is_(POSTOP_CARDIAC) + 0.15 * cirrhosis + 0.03 * coag, 0, 0.6))

    # ---- 4. labs ----------------------------------------------------------------
    def logn(median, sd):
        return median * np.exp(N(sd))

    # WBC: leukocytosis with SIRS (Ranson >16); small leukopenic tail in sepsis/cirrhosis/chemo
    wbc = logn(12.0 * np.exp(0.20 * sirs), 0.38)
    leukopenic = B(0.02 + 0.04 * is_(SEPSIS) + 0.05 * cirrhosis + 0.10 * malignancy)
    wbc = np.where(leukopenic == 1, logn(2.4, 0.5), wbc)
    wbc = np.clip(wbc, 0.2, 90.0)

    # Hematocrit (minimum in 24 h): hemoconcentration at presentation, then dilution with
    # aggressive fluids; chronic disease and bleeding pull it down
    hct = (34.0 + 2.5 * male + 1.8 * leak * primary - 1.6 * sev - 2.5 * ckd - 2.0 * esrd
           - 3.0 * cirrhosis - 2.5 * malignancy - 6.0 * bleed - 0.4 * np.maximum(a10, 0)
           + 2.0 * heavy_alcohol * (1 - cirrhosis) * 0 + N(5.0))
    hct = np.clip(hct, 12.0, 58.0)

    # Platelets: consumption with DIC/sepsis, hypersplenism in cirrhosis, alcohol marrow effect
    plt = logn(205.0 * np.exp(-0.22 * coag) * np.where(cirrhosis == 1, 0.50, 1.0)
               * np.where(heavy_alcohol == 1, 0.85, 1.0) * np.where(malignancy == 1, 0.85, 1.0),
               0.42)
    plt = np.clip(plt, 4.0, 1000.0)

    # Creatinine: baseline by sex/age/muscle, CKD multiplier, AKI multiplier (convex in tail)
    base_cr = (0.78 + 0.17 * male) * np.exp(0.03 * a10 - 0.10 * cirrhosis)
    cr = base_cr * np.where(ckd == 1, logn(1.9, 0.35), 1.0) \
        * np.exp(0.38 * np.maximum(aki, 0) + 0.10 * np.maximum(aki, 0) ** 2 + 0.05 * np.minimum(aki, 0)) \
        * np.exp(N(0.22))
    cr = np.where(esrd == 1, logn(6.0, 0.35), cr)
    cr = np.clip(cr, 0.3, 16.0)

    # BUN: tracks creatinine, higher ratio when prerenal (leak), catabolic, GI bleed, older
    ratio = logn(15.0 * np.exp(0.10 * leak + 0.08 * sev + 0.06 * a10 + 0.25 * bleed * cirrhosis
                               - 0.20 * cirrhosis - 0.25 * esrd), 0.32)
    bun = np.clip(ratio * cr ** 0.85, 3.0, 220.0)

    # Glucose: stress hyperglycemia, beta-cell injury, diabetes, DKA
    glu = logn(138.0 * np.exp(0.10 * sev + 0.07 * np.maximum(pinf, 0) + 0.33 * diabetes), 0.30)
    glu = np.where(dka == 1, logn(520.0, 0.38), glu)
    hypo_liver = cirrhosis * B(0.08)
    glu = np.where(hypo_liver == 1, logn(105.0, 0.2), glu)
    glu = np.clip(glu, 55.0, 1600.0)

    # Albumin: negative acute-phase reactant, capillary leak, dilution, liver synthesis, nutrition
    alb = (3.25 - 0.28 * sev - 0.12 * leak - 0.10 * sirs - 0.45 * cirrhosis - 0.30 * malignancy
           - 0.15 * (1 - primary) - 0.05 * np.maximum(a10, 0) + N(0.45))
    alb = np.clip(alb, 1.0, 5.2)

    # Total calcium: follows albumin (~0.8 per g/dL), saponification in severe/necrotizing
    # pancreatitis (Ranson <8), CKD; rare hypercalcemic etiology
    ca = (8.45 + 0.75 * (alb - 3.25) - 0.22 * np.maximum(pinf, 0) * primary - 0.35 * necrosis
          - 0.15 * sev - 0.15 * ckd + N(0.50))
    hyperca = is_(IDIOPATHIC) * B(0.04) + malignancy * B(0.05)
    ca = np.where(hyperca >= 1, 11.3 + np.abs(N(1.0)), ca)
    ca = np.clip(ca, 4.5, 15.5)

    # Sodium (minimum): dilutional in cirrhosis/third spacing, pseudo- in HTG and hyperglycemia
    na = (137.5 - 0.6 * sev - 0.5 * leak - 3.5 * cirrhosis - 3.0 * is_(HTG)
          - 1.6 * np.maximum(glu - 150.0, 0) / 100.0 - 1.0 * heavy_alcohol
          + 0.8 * np.maximum(a10, 0) * 0 + N(4.0))
    hyperna = B(0.03 + 0.03 * is_(SEPSIS))
    na = np.where(hyperna == 1, 146.0 + np.abs(N(4.0)), na)
    na = np.clip(na, 108.0, 168.0)

    # Lactate: hypoperfusion; reduced clearance in liver disease; alcohol; DKA mildly
    lact = logn(1.55 * np.exp(0.42 * shock + 0.08 * np.maximum(shock, 0) ** 2 + 0.30 * cirrhosis
                              + 0.15 * heavy_alcohol + 0.5 * shock_liver + 0.15 * dka), 0.40)
    lact = np.clip(lact, 0.4, 28.0)

    # Anion gap: lactate + ketones + uremic anions, lowered by hypoalbuminemia
    ketones = dka * np.abs(rng.normal(11.0, 5.0, n)) + aka * np.abs(rng.normal(8.0, 4.0, n))
    ag = (12.5 + 0.9 * (lact - 1.5) + 2.6 * np.log(np.maximum(cr, 0.5) / 0.9)
          + 2.3 * (alb - 3.25) * 0.6 + ketones + N(2.3))
    ag = np.clip(ag, 4.0, 48.0)

    # Bicarbonate (minimum): consumed by the gap, plus hyperchloremic acidosis from saline
    # resuscitation and renal failure; contraction/compensation scatter
    bic = (24.5 - 0.80 * (ag - 12.5) - 0.9 * np.maximum(leak, 0) * primary - 0.7 * np.maximum(aki, 0)
           - 0.5 * sev + N(3.0))
    bic = np.clip(bic, 3.0, 45.0)

    # Potassium (maximum): renal failure, acidemia, DKA at presentation; diuretic/alcohol lower it
    k = (4.25 + 0.22 * np.maximum(aki, 0) + 0.55 * esrd + 0.25 * ckd
         + 0.045 * np.maximum(24.0 - bic, 0) + 0.45 * dka - 0.15 * heavy_alcohol + N(0.50))
    k = np.clip(k, 2.4, 9.5)

    # Transaminases: shared hepatocellular factor; biliary pancreatitis gives a transient
    # ALT-predominant spike (ALT >150 is the classic clue); alcohol gives AST>ALT ~2:1;
    # ischemic hepatitis gives thousands
    hep = N(1.0)
    ast_med = 38.0 * np.exp(0.18 * sev + 0.10 * np.maximum(pinf, 0))
    alt_med = 30.0 * np.exp(0.12 * sev + 0.08 * np.maximum(pinf, 0))
    bil_spike = is_(BILIARY) * np.where(obstruct == 1, 1.0, 0.45)
    ast_med = ast_med * np.exp(1.45 * bil_spike) * np.where(heavy_alcohol == 1, 2.3, 1.0) \
        * np.where(cirrhosis == 1, 1.5, 1.0)
    alt_med = alt_med * np.exp(1.65 * bil_spike) * np.where(heavy_alcohol == 1, 1.25, 1.0) \
        * np.where(cirrhosis == 1, 1.1, 1.0)
    ast = ast_med * np.exp(0.60 * hep + N(0.35))
    alt = alt_med * np.exp(0.60 * hep + N(0.38))
    isch = logn(22.0, 0.9)
    ast = np.where(shock_liver == 1, ast * isch, ast)
    alt = np.where(shock_liver == 1, alt * isch * np.exp(N(0.3)) * 0.65, alt)
    ast = np.clip(ast, 6.0, 25000.0)
    alt = np.clip(alt, 4.0, 18000.0)

    # Bilirubin: obstruction, cirrhosis, sepsis-associated cholestasis, shock liver
    bili = logn(0.62 * np.exp(0.20 * sev + 0.15 * is_(SEPSIS) + 1.25 * obstruct + 0.6 * cholangitis
                              + 1.35 * cirrhosis + 0.6 * shock_liver + 0.25 * heavy_alcohol), 0.55)
    bili = np.clip(bili, 0.1, 55.0)

    # LDH: tissue injury / necrosis (Ranson >350), shares source with AST, hemolysis, tumor
    ldh = logn(235.0 * np.exp(0.20 * sev + 0.14 * np.maximum(pinf, 0) + 0.35 * necrosis
                              + 0.30 * malignancy) * (np.maximum(ast, 20.0) / 40.0) ** 0.28, 0.33)
    ldh = np.clip(ldh, 90.0, 20000.0)

    # INR: synthetic failure, DIC, vitamin K antagonists
    inr = 1.0 + logn(0.16 * np.exp(0.35 * coag + 0.9 * cirrhosis + 0.7 * shock_liver), 0.50)
    inr = np.where(anticoag == 1, inr + np.abs(N(0.9)) + 0.4, inr)
    inr = np.clip(inr, 0.8, 14.0)

    # Lipase: >3x ULN (~180) in most primary cases, poorly related to severity, lower in
    # alcohol / late presenters; secondary cases often only mildly raised or already normal;
    # reduced renal clearance raises it
    lip_med_primary = 780.0 * np.exp(0.30 * (pinf - 0.9) + 0.35 * is_(BILIARY) + 0.25 * is_(ERCP_DRUG)
                                     - 0.35 * is_(ALCOHOL))
    lip_med_second = 115.0 * np.exp(0.25 * (pinf + 0.7))
    lip = np.where(primary == 1, logn(lip_med_primary, 1.05), logn(lip_med_second, 1.0))
    lip = lip * np.where(cr > 2.0, 1.3, 1.0)
    lip = np.clip(lip, 5.0, 40000.0)

    # ---- 5. in-hospital death ---------------------------------------------------
    # Structure: age and persistent organ failure dominate (revised Atlanta, APACHE II);
    # BUN and age are the BISAP workhorses; lactate, bilirubin, INR, albumin, platelets carry
    # hepatic/circulatory failure; lipase carries no risk; DKA / HTG context is benign for the
    # same degree of acidosis; secondary pancreatitis dies of the underlying disease.
    lp = (
        -3.95      # intercept set so the marginal rate lands at my prior (~15%), not fitted
        + 0.42 * a10 + 0.06 * np.maximum(a10, 0) ** 2
        + 0.55 * sev
        + 0.30 * shock
        + 0.15 * aki
        + 0.20 * coag
        + 0.45 * necrosis
        + 0.75 * cirrhosis
        + 1.00 * malignancy
        + 0.25 * (1 - primary)
        + 0.25 * is_(SEPSIS)
        - 0.90 * dka
        + 0.70 * shock_liver
        + 0.45 * np.log(lact / 1.6)
        + 0.30 * np.log(bun / 20.0)
        + 0.22 * np.log(bili / 0.8)
        + 0.35 * np.log(inr / 1.2) * (1 - anticoag)
        - 0.35 * (alb - 3.1)
        - 0.20 * np.log(plt / 200.0)
        - 0.04 * (bic - 22.0) * (1 - dka)
        + 0.15 * np.log(ldh / 280.0)
        - 0.15 * esrd                      # chronic azotemia is less ominous than acute
    )
    died = B(expit(lp))

    out = {
        "age": np.rint(age).astype(int),
        "male": male.astype(int),
        "wbc_max": np.round(wbc, 1),
        "hematocrit_min": np.round(hct, 1),
        "platelets_min": np.rint(plt).astype(int),
        "bun_max": np.rint(bun).astype(int),
        "creatinine_max": np.round(cr, 1),
        "glucose_max": np.rint(glu).astype(int),
        "calcium_min": np.round(ca, 1),
        "sodium_min": np.rint(na).astype(int),
        "potassium_max": np.round(k, 1),
        "bicarbonate_min": np.rint(bic).astype(int),
        "aniongap_max": np.rint(ag).astype(int),
        "lactate_max": np.round(lact, 1),
        "ast_max": np.rint(ast).astype(int),
        "alt_max": np.rint(alt).astype(int),
        "bilirubin_max": np.round(bili, 1),
        "albumin_min": np.round(alb, 1),
        "ldh_max": np.rint(ldh).astype(int),
        "inr_max": np.round(inr, 1),
        "lipase_max": np.rint(lip).astype(int),
        "died": died.astype(int),
    }
    latents = dict(
        g=g, primary=primary, sev=sev, pinf=pinf, necrosis=necrosis, sirs=sirs, leak=leak,
        shock=shock, aki=aki, coag=coag, shock_liver=shock_liver, obstruct=obstruct,
        cholangitis=cholangitis, cirrhosis=cirrhosis, ckd=ckd, esrd=esrd, diabetes=diabetes,
        anticoag=anticoag, malignancy=malignancy, heavy_alcohol=heavy_alcohol, dka=dka,
        aka=aka, bleed=bleed,
    )
    return out, latents


ORDER_SEED = SEED + 7919      # independent stream: never touches the value/death draws


def ordering(L, n, seed=ORDER_SEED):
    """Which labs were drawn in the window (-6 h to +24 h of ICU admission).

    Returns {column: bool array}, True = measured. Priors on ordering practice in a US
    tertiary academic ICU, nothing fitted:

    * Admission order sets: basic metabolic panel and CBC on essentially everyone. The
      analytes of one panel come from one tube, so they go missing together; a tiny
      per-analyte loss (hemolysed / clotted / QNS specimen) sits on top.
    * "ICU lytes" (Ca/Mg/Phos) are near-routine but a separate order.
    * Coagulation, hepatic panel, albumin, lactate, LDH and lipase are ordered on suspicion.
      Suspicion rises with how sick the patient looks and with specific contexts, so
      measurement itself is informative (not missing at random given observed columns).
    * A patient-level "work-up intensity" factor (team habits, teaching service, diagnostic
      uncertainty) correlates all the discretionary tests.
    * Patients transferred from another hospital, or boarded in the ED/ward for long, had
      the diagnostic tests (lipase above all) drawn before the window opened.
    """
    rng = np.random.default_rng(seed)
    B = lambda p: rng.random(n) < p                    # noqa: E731
    g = L["g"]
    is_ = lambda k: (g == k).astype(float)             # noqa: E731
    primary, sev, pinf, shock = L["primary"], L["sev"], L["pinf"], L["shock"]
    cirr, malig = L["cirrhosis"], L["malignancy"]

    u = rng.normal(0.0, 1.0, n)                        # work-up intensity
    # diagnosis already made elsewhere before the window
    pre_dx = B(np.where(primary == 1, 0.24, 0.10))
    # liver-related suspicion shared by hepatic panel / albumin / INR
    liver_ctx = 1.3 * cirr + 1.0 * is_(LIVER) + 0.9 * L["obstruct"] + 1.0 * L["shock_liver"]

    m = {}

    # --- routine panels ---------------------------------------------------------
    chem = B(0.995)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        m[c] = chem & B(0.998)
    # anion gap is a calculated field: needs Na, K-independent, Cl and HCO3 from the same panel
    m["aniongap_max"] = m["sodium_min"] & m["bicarbonate_min"] & B(0.997)
    # potassium is the analyte most often lost to hemolysis; usually repeated within 24 h
    m["potassium_max"] &= B(0.998)

    cbc = B(0.993)
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        m[c] = cbc & B(0.999)

    # --- near-routine: calcium with the Mg/Phos add-on ---------------------------
    m["calcium_min"] = chem & B(expit(
        2.2 + 0.5 * primary + 0.30 * sev + 0.5 * L["ckd"] + 0.6 * L["dka"] + 0.45 * u))

    # --- coagulation -------------------------------------------------------------
    # routine before lines/procedures, in bleeding, liver disease, sepsis (DIC), on warfarin,
    # and after surgery; skipped in the stable, awake, mild patient
    m["inr_max"] = B(expit(
        1.0 + 0.50 * sev + 0.30 * L["coag"] + 1.1 * cirr + 1.6 * L["anticoag"]
        + 0.9 * is_(POSTOP_CARDIAC) + 0.5 * is_(SEPSIS) + 0.9 * L["bleed"]
        + 0.5 * L["shock_liver"] - 0.4 * is_(DKA) + 0.55 * u))

    # --- hepatic panel (AST, ALT, total bilirubin come together) -----------------
    # part of every pancreatitis work-up (etiology: stones?); in secondary cases ordered
    # for jaundice, sepsis, shock, liver disease, abdominal complaints
    lft = B(expit(
        0.75 + 1.5 * primary + 0.40 * sev + liver_ctx + 0.4 * is_(SEPSIS) + 0.4 * malig
        + 0.5 * np.maximum(pinf, 0) * (1 - primary) - 0.5 * is_(DKA)
        - 0.3 * is_(POSTOP_CARDIAC) + 0.60 * u))
    m["ast_max"] = lft & B(0.996)
    m["alt_max"] = lft & B(0.996)
    m["bilirubin_max"] = lft & B(0.997)
    # isolated bilirubin without transaminases (jaundice follow-up) is uncommon
    m["bilirubin_max"] |= (~lft) & B(0.03 + 0.10 * cirr)

    # --- albumin -----------------------------------------------------------------
    # in many US labs it is not in the hepatic panel reported to the ICU; ordered for
    # nutrition, liver disease, oedema/ascites, calcium correction. Rare without LFTs.
    p_alb = np.where(
        lft,
        expit(0.35 + 0.30 * sev + 0.6 * cirr + 0.4 * malig + 0.25 * primary + 0.55 * u),
        expit(-2.4 + 0.30 * sev + 0.5 * u))
    m["albumin_min"] = B(p_alb)

    # --- lactate -----------------------------------------------------------------
    # blood-gas analyser / sepsis bundle: driven by hypotension, sepsis, ventilated or
    # post-operative patients (serial gases), DKA, liver failure. The comfortable patient
    # admitted for pain control and fluids often never gets one.
    m["lactate_max"] = B(expit(
        0.05 + 0.85 * shock + 0.30 * sev + 1.0 * is_(SEPSIS) + 1.1 * is_(POSTOP_CARDIAC)
        + 0.6 * L["dka"] + 0.5 * cirr + 0.8 * L["shock_liver"] + 0.3 * L["aka"] + 0.45 * u))

    # --- LDH ---------------------------------------------------------------------
    # never routine. Ordered by teams that score Ranson, for hemolysis / tumour lysis /
    # lymphoma work-up, ischaemia, or unexplained transaminase rise.
    m["ldh_max"] = B(expit(
        -1.75 + 0.75 * primary + 0.35 * sev + 0.9 * malig + 0.6 * L["shock_liver"]
        + 0.3 * L["necrosis"] + 0.3 * is_(SEPSIS) - 0.3 * is_(POSTOP_CARDIAC) + 0.80 * u))

    # --- lipase ------------------------------------------------------------------
    # primary: the diagnostic test, usually repeated on arrival unless the diagnosis was made
    # elsewhere / >6 h before ICU. secondary: ordered only if abdominal pain, ileus or
    # imaging raises the question in the first day; many are diagnosed later in the stay
    # (or coded from imaging), and sedated post-operative patients are rarely tested early.
    p_lip = np.where(
        primary == 1,
        expit(1.9 + 0.30 * (pinf - 0.9) - 1.5 * pre_dx + 0.35 * u),
        expit(-0.45 + 0.60 * (pinf + 0.7) - 0.7 * is_(POSTOP_CARDIAC) + 0.3 * is_(DKA)
              + 0.2 * is_(LIVER) - 0.8 * pre_dx + 0.35 * u))
    m["lipase_max"] = B(p_lip)

    return m


def simulate_with_missing(n):
    data, L = simulate(n)
    return data, ordering(L, n), L


def main(argv):
    if len(argv) != 3:
        print("usage: python simulador_v2.py N saida.csv", file=sys.stderr)
        return 2
    n = int(argv[1])
    data, meas, _ = simulate_with_missing(n)
    cols = []
    for c in COLUMNS:
        v = data[c].tolist()
        if c in meas:
            v = [x if ok else "" for x, ok in zip(v, meas[c].tolist())]
        cols.append(v)
    with open(argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for row in zip(*cols):
            w.writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
