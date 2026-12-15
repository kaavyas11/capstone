import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
PATH = "anes2020.csv"

cols = ["V202162", "V201255", "V202377", "V201403", "V201544", "V201033", "V201617x", "V201510"]
raw = pd.read_csv(PATH, usecols=cols, low_memory=False)

data = pd.DataFrame({
    "therm":       raw["V202162"].where(raw["V202162"].between(0, 100)),   # outcome (0 is valid)
    "gov_pro":     8 - raw["V201255"].where(raw["V201255"].between(1, 7)),
    "minwage_pro": raw["V202377"].map({1: 1.0, 2: 0.5, 3: 0.0, 4: 0.0}),
    "leave_pro":   raw["V201403"].map({1: 1.0, 3: 0.5, 2: 0.0}),
    # controls
    "union_hh":    raw["V201544"].map({1: 1, 2: 0}),
    "income":      raw["V201617x"].where(raw["V201617x"].between(1, 22)),
    "educ":        raw["V201510"].where(raw["V201510"].between(1, 8)),
    "vote_trump":  raw["V201033"].map({1: 0, 2: 1}),    # Biden = 0, Trump = 1, others = NaN
}).dropna(subset=["therm"]).reset_index(drop=True)

PRED = ["gov_pro", "minwage_pro", "leave_pro", "union_hh", "income", "educ", "vote_trump"]
print(data.shape); print(data[PRED].isna().mean().round(3))

#80/20 data split
train, test = train_test_split(data, test_size=0.20, random_state=SEED)
med = train[PRED].median()
Xtr, Xte = train[PRED].fillna(med), test[PRED].fillna(med)
ytr, yte = train["therm"], test["therm"]

# fitting models
lin  = LinearRegression().fit(Xtr, ytr)
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=30, random_state=SEED).fit(Xtr, ytr)
rf   = RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features=0.5,
                             random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
preds = {"Baseline (train mean)": np.full(len(yte), ytr.mean()),
         "Linear regression": lin.predict(Xte),
         "Decision tree": tree.predict(Xte),
         "Random forest": rf.predict(Xte)}

# bootstrap cis on remaining data
def cindex(y, p):
    dy = np.sign(y[:, None] - y[None, :]); dp = np.sign(p[:, None] - p[None, :])
    comp = dy != 0
    return ((dy * dp > 0)[comp].sum() + 0.5 * (dp == 0)[comp].sum()) / comp.sum()

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p), "C-index": cindex(y, p)}

y = yte.to_numpy()
table = pd.DataFrame({k: metrics(y, p) for k, p in preds.items()}).T

rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(y), (200, len(y)))
for m in table.columns:
    lo, hi = [], []
    for k, p in preds.items():
        b = [metrics(y[i], p[i])[m] for i in idx[:100]]    # 100 resamples keeps it fast
        lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
    table[m + " 95% CI"] = [f"({a:.2f}, {b:.2f})" for a, b in zip(lo, hi)]
print(f"\nTrain n={len(ytr)}, test n={len(yte)}, SD of test outcome={y.std():.2f}")
print(table.round(3).to_string())

# compare tree combination
deep = DecisionTreeRegressor(min_samples_leaf=10, random_state=SEED).fit(Xtr, ytr)
print("\nSingle deeper tree R2:", round(r2_score(yte, deep.predict(Xte)), 3),
      "| Random forest R2:", round(r2_score(yte, preds['Random forest']), 3))

# ols, coefficients, comparison of performance
ols = sm.OLS(ytr, sm.add_constant(Xtr)).fit(cov_type="HC3")
coef = pd.concat([ols.params, ols.conf_int(), ols.pvalues], axis=1)
coef.columns = ["b", "lo", "hi", "p"]
print("\nLinear regression coefficients (training data, robust CIs):\n", coef.round(3))
print("\n", export_text(tree, feature_names=PRED))
print("Forest importance (impurity):\n",
      pd.Series(rf.feature_importances_, index=PRED).sort_values(ascending=False).round(3))

# visualziations
# coefficients
c = coef.drop("const").sort_values("b")
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(c.b, range(len(c)), xerr=[c.b - c.lo, c.hi - c.b], fmt="o", capsize=3, color="#2a3f9d")
ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("Change in union warmth (points per unit, 95% CI)"); ax.set_title("Linear regression coefficients")
plt.tight_layout(); plt.savefig("coefficients.png", dpi=200); plt.show()

# tree, own big figure
fig, ax = plt.subplots(figsize=(24, 10))
plot_tree(tree, feature_names=PRED, filled=True, rounded=True, fontsize=13, precision=1,
          impurity=False, ax=ax)
ax.set_title("Decision tree (max_depth=3, min_samples_leaf=30)", fontsize=18)
plt.tight_layout(); plt.savefig("tree.png", dpi=200, bbox_inches="tight"); plt.show()

# predicted vs observed for all three models
fig, ax = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
for a, k in zip(ax, ["Linear regression", "Decision tree", "Random forest"]):
    a.scatter(yte, preds[k], alpha=.3, s=12); a.plot([0, 100], [0, 100], "k--", lw=1)
    a.set_title(f"{k}\nR²={table.loc[k, 'R2']:.3f}, MAE={table.loc[k, 'MAE']:.1f}")
    a.set_xlabel("Observed union warmth"); a.set_xlim(0, 100); a.set_ylim(0, 100)
ax[0].set_ylabel("Predicted union warmth")
ax[0].set_box_aspect(1)
ax[1].set_box_aspect(1)
ax[2].set_box_aspect(1)
plt.tight_layout(); plt.savefig("pred_vs_obs.png", dpi=200); plt.show()

# forest importance by permutation on the test set
base = r2_score(yte, rf.predict(Xte)); imp = {}
for col in PRED:
    d = []
    for _ in range(20):
        Xp = Xte.copy(); Xp[col] = rng.permutation(Xp[col].values)
        d.append(base - r2_score(yte, rf.predict(Xp)))
    imp[col] = (np.mean(d), np.std(d))
gi = pd.DataFrame(imp, index=["mean", "sd"]).T.sort_values("mean")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh(gi.index, gi["mean"], xerr=gi["sd"], capsize=3); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("Drop in test R² when shuffled"); ax.set_title("Random forest: permutation importance")
plt.tight_layout(); plt.savefig("rf_importance.png", dpi=200); plt.show()