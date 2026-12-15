import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

SEED, B = 42, 1000
PATH = "anes2020.csv"
rng = np.random.default_rng(SEED)

# this is an adapted version of something i was running in a (now messy) colab notebook
cols = ["V202162", "V201255", "V202377", "V201403", "V201544", "V201033",
        "V201617x", "V201549x", "V201529"]
raw = pd.read_csv(PATH, usecols=cols, low_memory=False)
z = lambda s: (s - s.mean()) / s.std()

Z = pd.concat([z(8 - raw["V201255"].where(raw["V201255"].between(1, 7))),   
               z(raw["V202377"].map({1: 1.0, 2: 0.5, 3: 0.0, 4: 0.0})),
               z(raw["V201403"].map({1: 1.0, 3: 0.5, 2: 0.0}))], axis=1)
rights = z(Z.mean(axis=1, skipna=True).where(Z.notna().sum(axis=1) >= 2))   # 1 unit = 1 SD

employer = raw["V201529"].map({1: "for profit", 2: "nonprofit", 3: "local govt", 4: "state govt",
                               5: "military", 6: "federal civilian", 7: "owner, unincorporated",
                               8: "owner, incorporated", 9: "unpaid"})
employer = employer.where(raw["V201529"] != -1, "Not working")

A = pd.DataFrame({
    "therm":    raw["V202162"].where(raw["V202162"].between(0, 100)),
    "rights":   rights,
    "vote":     raw["V201033"].map({1: "Biden", 2: "Trump"}),
    "race":     raw["V201549x"].map({1: "White", 2: "Black", 3: "Hispanic"}),
    "employer": employer,
    "union_hh": raw["V201544"].map({1: 1, 2: 0}),
    "income":   raw["V201617x"].where(raw["V201617x"].between(1, 22)),
}).dropna(subset=["therm", "rights"]).reset_index(drop=True)
print(f"Analysis sample: {len(A)}")

# bootstrap slopes of union warmth on rights index, by subgroup
govt = ["local govt", "state govt", "federal civilian"]
subs = {"Everyone": A.index == A.index,
        "Biden voters": A.vote == "Biden", "Trump voters": A.vote == "Trump",
        "No stated choice": A.vote.isna(),
        "Union household": A.union_hh == 1, "Non-union household": A.union_hh == 0,
        "White": A.race == "White", "Black": A.race == "Black", "Hispanic": A.race == "Hispanic",
        "Government employee": A.employer.isin(govt), "For-profit employee": A.employer == "for profit",
        "Not working": A.employer == "Not working",
        "Income below median": A.income <= A.income.median(),
        "Income above median": A.income > A.income.median()}

def boot_slopes(g):
    x, y = g.rights.to_numpy(), g.therm.to_numpy()
    obs = np.polyfit(x, y, 1)[0]
    ii = rng.integers(0, len(g), (B, len(g)))
    xb, yb = x[ii], y[ii]
    xc, yc = xb - xb.mean(1, keepdims=True), yb - yb.mean(1, keepdims=True)
    return obs, (xc * yc).sum(1) / (xc ** 2).sum(1)          # vectorized OLS slope per resample

res = {}
for name, m in subs.items():
    g = A[m]
    if len(g) >= 50:
        obs, draws = boot_slopes(g)
        res[name] = (obs, draws, len(g))
order = sorted(res, key=lambda k: res[k][0])                  # lowest slope at bottom

summary = pd.DataFrame({k: [res[k][0], *np.percentile(res[k][1], [2.5, 97.5]), res[k][2]]
                        for k in order}, index=["b", "lo", "hi", "n"]).T
print(summary.round(1))

# sinaplot
fig, ax = plt.subplots(figsize=(8, 7))
for pos, name in enumerate(order):
    obs, draws, n = res[name]
    dens = gaussian_kde(draws)(draws); dens /= dens.max()
    ypos = pos + rng.uniform(-1, 1, len(draws)) * dens * 0.38
    ax.scatter(draws, ypos, s=4, alpha=.3, color="#2a3f9d", linewidths=0, zorder=2)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    ax.errorbar(obs, pos, xerr=[[obs - lo], [hi - obs]], fmt="o", color="black",
                mfc="white", ms=7, capsize=4, zorder=4)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{k} (n={res[k][2]})" for k in order])
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("Slope of union warmth on rights index (pts per SD)")
ax.set_title("Is the association consistent across groups?\n"
             "(dots = 1,000 bootstrap slopes per group; circle = estimate with 95% CI)")
plt.tight_layout(); plt.savefig("subgroup_slopes_sina.png", dpi=200, bbox_inches="tight"); plt.show()