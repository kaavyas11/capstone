import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
from shiny import App, ui, render, reactive
from shinywidgets import output_widget, render_widget

PATH = "/Users/oddish/Downloads/anes_timeseries_2020_csv_20220210/anes_timeseries_2020_csv_20220210.csv"
SEED = 42

FIPS = {1:"AL",2:"AK",4:"AZ",5:"AR",6:"CA",8:"CO",9:"CT",10:"DE",11:"DC",12:"FL",13:"GA",15:"HI",16:"ID",17:"IL",18:"IN",19:"IA",20:"KS",21:"KY",22:"LA",23:"ME",24:"MD",25:"MA",26:"MI",27:"MN",28:"MS",29:"MO",30:"MT",31:"NE",32:"NV",33:"NH",34:"NJ",35:"NM",36:"NY",37:"NC",38:"ND",39:"OH",40:"OK",41:"OR",42:"PA",44:"RI",45:"SC",46:"SD",47:"TN",48:"TX",49:"UT",50:"VT",51:"VA",53:"WA",54:"WV",55:"WI",56:"WY"}

want = ["V202162", "V201255", "V202377", "V201403", "V201544", "V201033", "V201617x", "V201510", "V201549x", "V201529", "V202380x", "V202233", "V201575", "V201014b"]
have = pd.read_csv(PATH, nrows=0).columns
raw = pd.read_csv(PATH, usecols=[c for c in want if c in have], low_memory=False)

z = lambda s: (s - s.mean()) / s.std()
gov_pro = 8 - raw["V201255"].where(raw["V201255"].between(1, 7)) 
minw  = raw["V202377"].map({1: 1.0, 2: .5, 3: 0.0, 4: 0.0})
leave = raw["V201403"].map({1: 1.0, 3: .5, 2: 0.0})
Z = pd.concat([z(gov_pro), z(minw), z(leave)], axis=1)
rights = z(Z.mean(axis=1, skipna=True).where(Z.notna().sum(axis=1) >= 2))     # 1 unit = 1 SD

emp = raw["V201529"].map({1: "for profit", 2: "nonprofit", 3: "local govt", 4: "state govt", 5: "military",
                          6: "federal civilian", 7: "owner, unincorporated", 8: "owner, incorporated",
                          9: "unpaid"})
emp = emp.where(raw["V201529"] != -1, "Not working").fillna("Missing")

D = pd.DataFrame({
    "therm":        raw["V202162"].where(raw["V202162"].between(0, 100)),
    "rights":       rights, "gov_pro": gov_pro, "minwage_pro": minw, "leave_pro": leave,
    "union_hh":     raw["V201544"].map({1: 1.0, 2: 0.0}),
    "income":       raw["V201617x"].where(raw["V201617x"].between(1, 22)),
    "educ":         raw["V201510"].where(raw["V201510"].between(1, 8)),
    "health_spend": raw["V202380x"].where(raw["V202380x"].between(1, 7)),
    "imm_jobs":     raw["V202233"].where(raw["V202233"].between(1, 5)),
    "vote":         raw["V201033"].map({1: "Biden", 2: "Trump"}).fillna("No stated choice"),
    "race":         raw["V201549x"].map({1: "White", 2: "Black", 3: "Hispanic", 4: "AAPI",
                                         5: "Native/other", 6: "Multiracial"}).fillna("Missing"),
    "employer":     emp,
    "minwage":      raw["V202377"].map({1: "Raised", 2: "Kept the same", 3: "Lowered",
                                        4: "Eliminated"}).fillna("Missing"),
    "leave":        raw["V201403"].map({1: "Favor", 2: "Oppose", 3: "Neither"}).fillna("Missing"),
    "state_grew":   raw["V201575"].map(FIPS),
})

D["state_reg"] = raw["V201014b"].map(FIPS)
D = D.dropna(subset=["therm"]).reset_index(drop=True)
D["union_lab"] = D.union_hh.map({1.0: "Union household", 0.0: "Non-union"})

NUM = {"rights": "Workers' rights index (SD)", "gov_pro": "Govt role in jobs (higher = more pro)",
       "minwage_pro": "Minimum wage: favors raise", "leave_pro": "Required parental leave",
       "union_hh": "Union household", "income": "Income (22 categories)", "educ": "Education (8 categories)",
       "health_spend": "Health spending attitude", "imm_jobs": "Immigrants take jobs"}
CAT = {"vote": "Vote intention", "race": "Race/ethnicity", "employer": "Employer type"}
EXPLORE = {**NUM, **CAT, "minwage": "Minimum wage (labels)", "leave": "Parental leave (labels)"}
GEO = {"state_grew": "State grew up (V201575)"}
GEO["state_reg"] = "State of registration (V201014b)"
RLO, RHI = int(np.floor(D.rights.min())), int(np.ceil(D.rights.max()))
STATES = sorted(FIPS.values())

# ---------------- UI ----------------
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("Map"),
        ui.input_select("metric", "Color the map by",
                        {"adj": "Adjusted state effect (after controls)", "mean": "Raw mean union warmth",
                         "rights": "Mean workers' rights index", "n": "Number of respondents"}),
        ui.input_select("geo", "Which state variable", GEO),
        ui.input_slider("min_n", "Gray out states with fewer than n", 1, 60, 15),
        ui.input_checkbox("shrink", "Shrink small-state estimates toward 0", True),
        ui.hr(),
        ui.h5("Control for"),
        ui.input_checkbox_group("controls", None, {**NUM, **CAT}, selected=["rights", "union_hh", "vote"]),
        ui.hr(),
        ui.h5("Filter respondents"),
        ui.input_checkbox_group("f_vote", "Vote intention", ["Biden", "Trump", "No stated choice"],
                                selected=["Biden", "Trump", "No stated choice"]),
        ui.input_radio_buttons("f_union", "Household", {"all": "All", "1": "Union household", "0": "Non-union"}),
        ui.input_checkbox_group("f_race", "Race/ethnicity", sorted(D.race.unique()), selected=list(D.race.unique())),
        ui.input_checkbox_group("f_emp", "Employer type", sorted(D.employer.unique()), selected=list(D.employer.unique())),
        ui.input_slider("f_income", "Income category", 1, 22, (1, 22)),
        ui.input_slider("f_educ", "Education category", 1, 8, (1, 8)),
        ui.input_slider("f_rights", "Workers' rights index", RLO, RHI, (RLO, RHI), step=0.1),
        width=340),
    ui.output_ui("summary"),
    ui.navset_card_tab(
        ui.nav_panel("Map", output_widget("map"), ui.h6("State table"), ui.output_data_frame("state_table")),
        ui.nav_panel("State detail", ui.input_select("state", "State", STATES, selected="MA"),
                     ui.output_plot("state_plot", height="420px")),
        ui.nav_panel("Explore",
                     ui.layout_columns(
                         ui.input_select("x_var", "Variable", EXPLORE, selected="rights"),
                         ui.input_select("color_by", "Split by", {"none": "(none)", "vote": "Vote intention",
                                                                  "union_lab": "Union household", "race": "Race"}),
                         ui.input_checkbox("show_pts", "Show respondents (sina)", True)),
                     ui.output_plot("explore_plot", height="500px")),
    ),
    title="Union warmth explorer (ANES 2020)",
)

# ---------------- helpers ----------------
def bin_var(d, var):
    s = d[var]
    if var in CAT or var in ("minwage", "leave"):
        key = s.astype(str)
        return key, list(d.groupby(key).therm.mean().sort_values().index)
    s = s.astype(float)
    if s.nunique() <= 8:
        return s.map(lambda v: f"{v:g}" if pd.notna(v) else np.nan), [f"{v:g}" for v in sorted(s.dropna().unique())]
    cats = pd.qcut(s, 6, duplicates="drop")
    lab = {i: f"{i.left:.1f} to {i.right:.1f}" for i in cats.cat.categories}
    return cats.astype(object).map(lab), [lab[i] for i in cats.cat.categories]

# ---------------- server ----------------
def server(input, output, session):

    @reactive.calc
    def filtered():
        d = D[D.vote.isin(input.f_vote()) & D.race.isin(input.f_race()) & D.employer.isin(input.f_emp())]
        if input.f_union() != "all":
            d = d[d.union_hh == float(input.f_union())]
        for col, full, sl in [("income", (1, 22), input.f_income()), ("educ", (1, 8), input.f_educ()),
                              ("rights", (RLO, RHI), input.f_rights())]:
            if tuple(sl) != full:
                d = d[d[col].between(sl[0], sl[1])]
        return d

    @reactive.calc
    def model():
        d = filtered().dropna(subset=[input.geo()]).copy()
        ctr = list(input.controls())
        num = [c for c in ctr if c in NUM]; cat = [c for c in ctr if c in CAT]
        X = d[num].astype(float)
        if cat:
            X = pd.concat([X, pd.get_dummies(d[cat], drop_first=True, dtype=float)], axis=1)
        keep = X.notna().all(axis=1) if X.shape[1] else pd.Series(True, index=d.index)
        d, X = d[keep], X[keep]
        if X.shape[1]:
            X = X.loc[:, X.std() > 0]
        if len(d) < 50:
            return None
        Xc = X.copy(); Xc.insert(0, "const", 1.0)
        fit = sm.OLS(d.therm.astype(float), Xc).fit(cov_type="HC3")
        return d.assign(res=fit.resid), fit

    @reactive.calc
    def stats():
        geo = input.geo()
        f = filtered().dropna(subset=[geo])
        g = f.groupby(geo).agg(n_all=("therm", "size"), mean_w=("therm", "mean"), mean_r=("rights", "mean"))
        g["n_adj"] = 0; g["adj"] = np.nan
        tau = pval = np.nan
        m = model()
        if m is not None:
            d, _ = m
            h = d.groupby(geo).res.agg(["mean", "size"])
            if h.shape[0] >= 3:
                mu, nn = h["mean"], h["size"]
                s2 = d.res.var(ddof=1)
                tau2 = max(mu.var(ddof=1) - (s2 / nn).mean(), 0)
                g.loc[h.index, "adj"] = mu * tau2 / (tau2 + s2 / nn) if input.shrink() else mu
                g.loc[h.index, "n_adj"] = nn
                tau = np.sqrt(tau2)
                big = nn[nn >= input.min_n()].index
                if len(big) >= 3:                                   # permutation test of between-state variance
                    sub = d[d[geo].isin(big)]
                    codes, _ = pd.factorize(sub[geo]); cnt = np.bincount(codes); r = sub.res.to_numpy()
                    bv = lambda c: (np.bincount(c, weights=r) / cnt).var(ddof=1)
                    obs, rng = bv(codes), np.random.default_rng(SEED)
                    null = np.array([bv(rng.permutation(codes)) for _ in range(500)])
                    pval = (np.sum(null >= obs) + 1) / 501
        g["n_adj"] = g["n_adj"].astype(int)
        return g, tau, pval

    @render.ui
    def summary():
        f = filtered(); g, tau, pval = stats(); m = model()
        r2 = f"{m[1].rsquared:.2f}" if m is not None else "n/a"
        t = "n/a" if np.isnan(tau) else f"{tau:.1f} pts"
        p = "n/a" if np.isnan(pval) else f"{pval:.3f}"
        return ui.p(f"{len(f):,} respondents | mean warmth {f.therm.mean():.1f} | controls R² {r2} | "
                    f"SD of true state effects {t} | permutation p (state differences) {p}")

    @render_widget
    def map():
        g, _, _ = stats(); metric = input.metric()
        col = {"adj": "adj", "mean": "mean_w", "rights": "mean_r", "n": "n_all"}[metric]
        nn = g["n_adj"] if metric == "adj" else g["n_all"]
        vals = g[col] if metric == "n" else g[col].where(nn >= input.min_n())
        hover = [f"{s}<br>n = {g.n_all[s]}<br>mean warmth = {g.mean_w[s]:.1f}"
                 f"<br>adjusted effect = {'n/a' if np.isnan(g.adj[s]) else f'{g.adj[s]:+.1f}'}"
                 f"<br>mean rights index = {g.mean_r[s]:+.2f}" for s in g.index]
        kw = dict(colorscale="RdBu", zmid=0) if metric == "adj" else \
             dict(colorscale="Blues") if metric == "n" else dict(colorscale="Viridis")
        fig = go.Figure(go.Choropleth(locations=list(g.index), z=vals.values, locationmode="USA-states",
                                      text=hover, hoverinfo="text", marker_line_color="white",
                                      colorbar_title={"adj": "pts vs. model", "mean": "warmth",
                                                      "rights": "index", "n": "n"}[metric], **kw))
        fig.update_layout(geo=dict(scope="usa", showlakes=False, bgcolor="rgba(0,0,0,0)"),
                          margin=dict(l=0, r=0, t=10, b=0), height=500)
        return fig

    @render.data_frame
    def state_table():
        g, _, _ = stats()
        t = g.reset_index().rename(columns={g.index.name: "State", "n_all": "n", "mean_w": "Mean warmth",
                                            "adj": "Adjusted effect", "n_adj": "n in model",
                                            "mean_r": "Mean rights index"})
        t = t[["State", "n", "Mean warmth", "Adjusted effect", "n in model", "Mean rights index"]].round(2)
        return render.DataGrid(t.sort_values("Adjusted effect", ascending=False), height="320px")

    @render.plot
    def state_plot():
        geo, st = input.geo(), input.state()
        f = filtered().dropna(subset=[geo]); s = f[f[geo] == st].therm
        fig, ax = plt.subplots(figsize=(7, 4)); bins = np.arange(-2.5, 107.5, 5)
        ax.hist(f.therm, bins=bins, density=True, color="#cccccc", label="All states")
        ax.axvline(f.therm.mean(), color="k", ls="--", lw=1)
        if len(s):
            ax.hist(s, bins=bins, density=True, alpha=.6, color="#2a3f9d", label=f"{st} (n={len(s)})")
            ax.axvline(s.mean(), color="#2a3f9d", lw=2)
        ax.set_xlabel("Union warmth (0-100)"); ax.set_ylabel("Density"); ax.legend()
        ax.set_title(f"{st}: mean {s.mean():.1f}" if len(s) else f"{st}: no respondents in current filter")
        return fig

    @render.plot
    def explore_plot():
        rng = np.random.default_rng(SEED)
        d = filtered().copy(); xv, cv = input.x_var(), input.color_by()
        key, order = bin_var(d, xv); d["_x"] = key; d = d.dropna(subset=["_x"])
        groups = [(None, d)] if cv == "none" else [(k, g) for k, g in d.groupby(cv)]
        kk = len(groups); fig, ax = plt.subplots(figsize=(9, 5.5))
        for ci, (cn, cd) in enumerate(groups):
            off = (ci - (kk - 1) / 2) * 0.7 / kk; col = f"C{ci}" if cv != "none" else "#2a3f9d"
            for xi, lab in enumerate(order):
                y = cd.loc[cd._x == lab, "therm"].to_numpy()
                if len(y) < 5: continue
                if input.show_pts():
                    ys = y if len(y) <= 1500 else rng.choice(y, 1500, replace=False)
                    dens = gaussian_kde(ys)(ys) if np.ptp(ys) > 0 else np.ones(len(ys))
                    dens = dens / dens.max()
                    ax.scatter(xi + off + rng.uniform(-1, 1, len(ys)) * dens * .3 / kk, ys,
                               s=3, alpha=.3, color=col, linewidths=0)
                ax.errorbar(xi + off, y.mean(), yerr=1.96 * y.std(ddof=1) / np.sqrt(len(y)), fmt="o",
                            color="black", mfc="white", ms=6, capsize=3, zorder=4)
            if cn is not None: ax.scatter([], [], color=col, label=str(cn))
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right")
        ax.set_ylim(-5, 105); ax.set_ylabel("Union warmth (0-100)"); ax.set_xlabel(EXPLORE[xv])
        ax.set_title("Mean union warmth with 95% CI" + (" (dots = respondents)" if input.show_pts() else ""))
        if cv != "none": ax.legend()
        plt.tight_layout(); return fig

app = App(app_ui, server)