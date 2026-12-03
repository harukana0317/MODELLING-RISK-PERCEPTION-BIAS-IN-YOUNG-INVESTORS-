"""

INPUT: one CSV in LONG format (one row per participant x problem = 2,970 rows):
    pid         participant ID (1..198)
    problem     1..15
    category    "A", "B" or "C"
    risky       1 = chose riskier option, 0 = safer
    experience  1 = has investment experience, 0 = none
    age         years
    fl          financial literacy score 0..6
    confidence  1..10 (post-choice rating; used only in the sensitivity model)

"""
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

WIDE = False

df = pd.read_csv(sys.argv[1])
if WIDE:
    long = df.melt(id_vars=["pid", "experience", "age", "fl"],
                   value_vars=[f"P{i}" for i in range(1, 16)],
                   var_name="problem", value_name="risky")
    conf = df.melt(id_vars=["pid"], value_vars=[f"C{i}" for i in range(1, 16)],
                   var_name="problem", value_name="confidence")
    long["problem"] = long["problem"].str[1:].astype(int)
    conf["problem"] = conf["problem"].str[1:].astype(int)
    df = long.merge(conf, on=["pid", "problem"])
    df["category"] = np.select([df.problem <= 5, df.problem <= 10], ["A", "B"], "C")

# Standardise continuous predictors only; keep binary/dummy predictors as 0/1
# so odds ratios mean "experienced vs not" and "Cat B vs Cat A".
for v in ["age", "fl", "confidence"]:
    df[v + "_z"] = (df[v] - df[v].mean()) / df[v].std()

main = "risky ~ experience + age_z + fl_z + C(category, Treatment('A'))"
sens = main + " + confidence_z"   # confidence is rated AFTER the choice -> sensitivity only


def report(res, label):
    ci = res.conf_int()
    out = pd.DataFrame({"b": res.params, "SE": res.bse, "p": res.pvalues,
                        "OR": np.exp(res.params),
                        "OR_lo": np.exp(ci[0]), "OR_hi": np.exp(ci[1])})
    print(f"\n=== {label} ===\n{out.round(3)}")


# 1) Naive pooled logit (what Table 9 implicitly assumed) - for comparison only
naive = smf.logit(main, df).fit(disp=0)
report(naive, "Naive pooled logit (ignores clustering) - do NOT report")

# 2) Pooled logit with cluster-robust SEs by participant
cr = smf.logit(main, df).fit(disp=0, cov_type="cluster",
                             cov_kwds={"groups": df["pid"]})
report(cr, "Logit, cluster-robust SEs (cluster = participant)")

# 3) GEE, exchangeable correlation (population-averaged effects)  <- recommended main model
gee = smf.gee(main, "pid", df, family=sm.families.Binomial(),
              cov_struct=sm.cov_struct.Exchangeable()).fit()
report(gee, "GEE logit, exchangeable, robust SEs")
print("Estimated within-person correlation:", round(gee.cov_struct.dep_params, 3))

# 4) Mixed-effects logit with random intercept per participant (subject-specific effects)
#    (Variational Bayes in statsmodels; for a frequentist check run lme4::glmer in R:
#     glmer(risky ~ experience + age_z + fl_z + category + (1|pid), family=binomial))
glmm = BinomialBayesMixedGLM.from_formula(main, {"pid": "0 + C(pid)"}, df).fit_vb()
print("\n=== Mixed logit, random intercept (VB) ===")
print(glmm.summary())

# 5) Sensitivity: add post-choice confidence
gee_s = smf.gee(sens, "pid", df, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
report(gee_s, "GEE + confidence (sensitivity only)")

# 6) Does the experience effect differ by category? (matches Table 7)
gee_i = smf.gee("risky ~ experience * C(category, Treatment('A')) + age_z + fl_z", "pid", df,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
report(gee_i, "GEE with experience x category interaction")

print(f"\nObservations: {len(df)}, participants: {df.pid.nunique()}")
print("Base rate of risky choice:", round(df.risky.mean(), 3))
