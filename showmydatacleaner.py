# this creates the csvs for the comparison that is used in the showmydata dashboards (csvs are also here)  
import pandas as pd

PATH = "/Users/oddish/Downloads/anes_timeseries_2020_csv_20220210/anes_timeseries_2020_csv_20220210.csv"
SEED, N_MAX = 42, 1500     # ShowMyData is snappier with ~1,000-2,000 rows; set N_MAX=None for all

cols = ["V202162",                 # union thermometer (outcome)
        "V201255", "V202377", "V201403",   # workers' rights items
        "V201544",                 # union household
        "V201033",                 # pre-election vote intention
        "V201617x", "V201510"]     # income, education
raw = pd.read_csv(PATH, usecols=cols, low_memory=False)

def z(s): return (s - s.mean()) / s.std()

# --- workers' rights items, all oriented so higher = more pro-worker ---
gov   = raw["V201255"].where(raw["V201255"].between(1, 7))
gov_pro = 8 - gov                                                   # verify direction in codebook
minw  = raw["V202377"].where(raw["V202377"].between(1, 4))   # favor / neither / oppose
minw_pro = 5 - minw
leave = raw["V201403"].where(raw["V201403"].between(1,3))
leave_pro = 4 - leave
# Z = pd.concat([z(gov_pro), z(minw), z(leave)], axis=1)
# rights = Z.mean(axis=1, skipna=True).where(Z.notna().sum(axis=1) >= 2)
# rights = z(rights)                                                  # 1 unit = 1 SD

out = pd.DataFrame({
    #"UnionTherm": raw["V202162"].where(raw["V202162"].between(0, 100)),   # keeps 0s
    "GovPro":     gov_pro, #higher is more pro government involvement
    "MinWagePro": minw_pro,
    "ParentalLeavePro": leave_pro,
    # "UnionHH":    raw["V201544"].map({1: 1, 2: 0}),
    # "VotedBiden": raw["V201033"].map({1: 1, 2: 0}),     # Biden=1, Trump=0; others dropped
    # "Income":     raw["V201617x"].where(raw["V201617x"].between(1, 22)),
    # "Educ":       raw["V201510"].where(raw["V201510"].between(1, 8)),
})

print("Non-missing per column:\n", out.notna().sum())
clean = out.dropna()
print(f"\nComplete cases: {len(clean)} of {len(out)}")
if N_MAX and len(clean) > N_MAX:
    clean = clean.sample(N_MAX, random_state=SEED)
clean = clean.reset_index(drop=True)

clean.to_csv("anes_showmydata.tsv", sep="\t", index=False)
print(clean.head())
print("\nCorrelations with UnionTherm:\n", clean.corr()["UnionTherm"].round(2))

# print as pasteable text (select all of the output below and copy)
print("\n----- COPY BELOW -----")
print(clean.to_csv(sep="\t", index=False))
