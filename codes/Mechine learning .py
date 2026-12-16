 #Plain Python version exported from 01_machine_learning.ipynb
# Original code cells are kept unchanged; notebook text and declaration text are excluded.

# 0. Settings and toolkit
import os, re, glob, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, medfilt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
warnings.filterwarnings("ignore")

# ============ SETTINGS: change these ============
GROUP_DIR   = "group_data"
UCI_ROOT    = None            # None = auto-find the folder that holds "Inertial Signals"
FS, WIN, STEP = 50, 128, 64   # sampling rate, window length (2.56 s), step (50% overlap)
TRIM_S      = 3               # seconds trimmed from both ends of each recording
CAL_LEVELS  = [0, 2, 5, 10, 20]   # study 2: calibration windows per activity
CAL_WEIGHT  = 20              # study 2: how much more a calibration window counts than a public one
SEED        = 42
# ================================================

random.seed(SEED); np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
ACT = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "laying"}
ACT_ID = {v: k for k, v in ACT.items()}
ALIAS = {"lying": "laying", "walk": "walking", "sit": "sitting", "stand": "standing"}

# 1. Public dataset (UCI HAR, raw signals)
def find_uci_root():
    for base in [".", "/content", os.path.expanduser("~/.cache/kagglehub"), "/kaggle"]:
        for dp, _, fn in os.walk(base):
            if os.path.basename(dp) == "Inertial Signals" and "total_acc_x_train.txt" in fn:
                return os.path.dirname(os.path.dirname(dp))

root = UCI_ROOT or find_uci_root()
assert root, "UCI folder with 'Inertial Signals' not found. Upload it to Colab (or set UCI_ROOT)."
print("UCI folder:", root)

def read_uci(split):
    axes = [np.loadtxt(f"{root}/{split}/Inertial Signals/total_acc_{a}_{split}.txt") for a in "xyz"]
    return np.stack(axes, -1).astype(np.float32), np.loadtxt(f"{root}/{split}/y_{split}.txt").astype(int)

U_tr, uy_tr = read_uci("train")
U_te, uy_te = read_uci("test")
print("train", U_tr.shape, "| test", U_te.shape, "| NaNs:", int(np.isnan(U_tr).sum() + np.isnan(U_te).sum()))
print("train windows per activity:", {ACT[k]: int(v) for k, v in zip(*np.unique(uy_tr, return_counts=True))})

# 2. Our recordings: load and clean
def read_csv_axes(path):
    df = pd.read_csv(path)
    low = {c: c.lower() for c in df.columns}
    tcol = (next((c for c in df.columns if "seconds_elapsed" in low[c]), None)
            or next((c for c in df.columns if "time" in low[c]), None))
    axcols = [next((c for c in df.columns if re.search(rf"\b{a}\b", low[c]) and c != tcol), None) for a in "xyz"]
    if tcol is None or None in axcols:
        raise ValueError(f"{os.path.basename(path)}: no time/x/y/z columns found. Columns: {list(df.columns)}")
    d = df[[tcol] + axcols].apply(pd.to_numeric, errors="coerce").dropna()
    t = d[tcol].values.astype(float)
    return (t / 1e9 if t.max() > 1e8 else t), d[axcols].values.astype(float)

def clean_signal(t, a):
    o = np.argsort(t); t, a = t[o], a[o]
    ok = np.append(True, np.diff(t) > 0)
    dup = int((~ok).sum()); t, a = t[ok], a[ok]; t = t - t[0]
    if np.median(np.linalg.norm(a, axis=1)) > 3:          # m/s^2 -> g
        a = a / 9.81
    grid = np.arange(TRIM_S, t[-1] - TRIM_S, 1 / FS)
    if len(grid) < WIN:
        return None, dup
    s = np.column_stack([np.interp(grid, t, a[:, i]) for i in range(3)])
    s = np.column_stack([medfilt(s[:, i], 3) for i in range(3)])
    b, a_ = butter(3, 20, fs=FS)
    return filtfilt(b, a_, s, axis=0), dup

G, gy, gp, grec = [], [], [], []
dups = 0
for ri, path in enumerate(sorted(glob.glob(f"{GROUP_DIR}/*.csv"))):
    name = os.path.splitext(os.path.basename(path))[0].lower()
    if "meta" in name:                       # skip the app's meta-device / meta-time files
        continue
    name = name.replace("_-_raw_data", "")   # m1_walking_-_Raw_Data  ->  m1_walking
    if "_" not in name:
        print("skipped (use person_activity.csv):", name); continue
    person, act = name.split("_", 1); act = ALIAS.get(act, act)
    if act not in ACT_ID:
        print("skipped (unknown activity):", name); continue
    s, d = clean_signal(*read_csv_axes(path)); dups += d
    if s is None:
        print("skipped (too short):", name); continue
    w = np.stack([s[i:i + WIN] for i in range(0, len(s) - WIN + 1, STEP)])
    G.append(w); gy += [ACT_ID[act]] * len(w); gp += [person] * len(w); grec += [ri] * len(w)

G = np.concatenate(G).astype(np.float32); gy = np.array(gy); gp = np.array(gp); grec = np.array(grec)
people = sorted(set(gp))
print("duplicate timestamps removed:", dups, "| windows:", G.shape, "| people:", people)
print(pd.crosstab(pd.Series(gp, name="person"), pd.Series([ACT[i] for i in gy], name="activity")))

# 3. Match activities and define three ways to describe a window
ACTS = sorted(set(gy.tolist())); NAMES = [ACT[i] for i in ACTS]
print("activities used:", NAMES)
keep = lambda X, y: (X[np.isin(y, ACTS)], y[np.isin(y, ACTS)])
U_tr, uy_tr = keep(U_tr, uy_tr); U_te, uy_te = keep(U_te, uy_te)
U_all, uy_all = np.concatenate([U_tr, U_te]), np.concatenate([uy_tr, uy_te])

def spectrum_feats(s):
    f = np.abs(np.fft.rfft(s - s.mean(1, keepdims=True), axis=1))
    freqs = np.fft.rfftfreq(s.shape[1], 1 / FS)
    dom = freqs[f[:, 1:].argmax(1) + 1]
    p = f[:, 1:] ** 2; p = p / (p.sum(1, keepdims=True) + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    return dom, ent, f.mean(1)

def f_raw(W):        # raw axes: keeps gravity, so it knows the phone's tilt
    out = []
    for i in range(3):
        s = W[:, :, i]; dom, ent, fm = spectrum_feats(s)
        out += [s.mean(1), s.std(1), s.min(1), s.max(1), fm]
    return np.column_stack(out)

def f_mag(W):        # magnitude only: ignores which way the phone points
    m = np.linalg.norm(W, axis=2); dom, ent, fm = spectrum_feats(m)
    zc = (np.diff(np.sign(m - m.mean(1, keepdims=True)), axis=1) != 0).mean(1)
    return np.column_stack([m.mean(1), m.std(1), m.min(1), m.max(1), np.percentile(m, 10, 1),
                            np.percentile(m, 50, 1), np.percentile(m, 90, 1), dom, ent, zc])

def f_dyn(W):        # motion only: gravity removed, only how the phone is moving
    d = W - W.mean(1, keepdims=True); m = np.linalg.norm(d, axis=2)
    dom, ent, fm = spectrum_feats(m)
    jerk = np.abs(np.diff(d, axis=1)).mean((1, 2))
    return np.column_stack([d[:, :, 0].std(1), d[:, :, 1].std(1), d[:, :, 2].std(1),
                            m.mean(1), m.std(1), np.abs(m).max(1), jerk, dom, ent, fm])

FEATS = {"raw axes": f_raw, "magnitude only": f_mag, "motion only": f_dyn}

def classic():
    return {"LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "ExtraTrees": ExtraTreesClassifier(300, random_state=SEED, n_jobs=-1),
            "GradBoost": HistGradientBoostingClassifier(max_iter=150, random_state=SEED)}

# 4. Recording results (helper used by the studies below)
log, preds = [], {}
def record(study, feat, model, test_on, y, p):
    log.append(dict(study=study, features=feat, model=model, test_on=test_on,
                    accuracy=accuracy_score(y, p), macro_F1=f1_score(y, p, average="macro")))
    preds[(study, feat, model)] = (y, p)

def evaluate(study, Xtr, ytr, Xte, yte, test_on):
    for feat, fn in FEATS.items():
        Ftr, Fte = fn(Xtr), fn(Xte)
        for name, m in classic().items():
            record(study, feat, name, test_on, yte, m.fit(Ftr, ytr).predict(Fte))
    print(study, "done")

# 4. Study 0: sanity check (public to public)
evaluate("S0 public to public", U_tr, uy_tr, U_te, uy_te, "UCI test people")
L = pd.DataFrame(log)
display(L.pivot_table(index="model", columns="features", values="accuracy").round(3))

# 5. Study 1: does it travel? (public to our pockets)
evaluate("S1 public to ours", U_all, uy_all, G, gy, "our recordings")
L = pd.DataFrame(log)
s1 = L[L.study == "S1 public to ours"].pivot_table(index="model", columns="features", values="accuracy").round(3)
display(s1)
classic_s1 = L[(L.study == "S1 public to ours") & (L.features != "raw windows")]
BEST = classic_s1.groupby("features")["accuracy"].mean().idxmax()
print("Description of the signal that travelled best (mean of the classic models):", BEST)
gap = (L[L.study == "S0 public to public"].groupby("features")["accuracy"].mean()
       - L[L.study == "S1 public to ours"].groupby("features")["accuracy"].mean()).dropna().round(3)
print("Accuracy lost on the move (public-to-public minus public-to-ours):"); display(gap)

# 6. Study 2: how much of *you* does an attacker need?
def split_person(person, k, gap=3):
    cal, test = [], []
    for r in np.unique(grec[gp == person]):
        idx = np.where(grec == r)[0]; half = len(idx) // 2
        pool = idx[:max(half - gap, 1)]
        if k > 0:
            pick = np.unique(np.linspace(0, len(pool) - 1, k).round().astype(int)); cal += list(pool[pick])
        test += list(idx[half:])
    return np.array(cal, dtype=int), np.array(test, dtype=int)

fn = FEATS[BEST]; F_uci = fn(U_all); rows2 = []
for person in people:
    for k in CAL_LEVELS:
        cal, test = split_person(person, k)
        X = np.vstack([F_uci, fn(G[cal])]) if len(cal) else F_uci
        y = np.concatenate([uy_all, gy[cal]]) if len(cal) else uy_all
        w = np.concatenate([np.ones(len(F_uci)), np.full(len(cal), CAL_WEIGHT)]) if len(cal) else None
        m = ExtraTreesClassifier(300, random_state=SEED, n_jobs=-1).fit(X, y, sample_weight=w)
        rows2.append(dict(person=person, calibration_windows_per_activity=k,
                          seconds_per_activity=round(k * WIN / FS, 1),
                          accuracy=accuracy_score(gy[test], m.predict(fn(G[test])))))
S2 = pd.DataFrame(rows2)
tab2 = S2.pivot(index="calibration_windows_per_activity", columns="person", values="accuracy")
tab2["mean"] = tab2.mean(1); display(tab2.round(3)); tab2.round(3).to_csv("study2_calibration.csv")

ax = tab2.drop(columns="mean").plot(marker="o", figsize=(7, 4)); tab2["mean"].plot(ax=ax, color="k", lw=3, marker="s", label="mean")
ax.set_xlabel("own-data windows added per activity (each about 2.6 s of recording)"); ax.set_ylabel("accuracy on that person")
ax.set_ylim(0, 1.05); ax.set_title(f"How little of a person does it take? ({BEST}, ExtraTrees)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/study2_calibration.png", dpi=200); plt.show()

# 7. Study 3: is "anonymous" motion data really anonymous?
rows3 = []
for a in ACTS:
    who = [p for p in people if ((gp == p) & (gy == a)).any()]
    if len(who) < 2: continue
    tr_i, te_i, tr_l, te_l = [], [], [], []
    for p in who:
        for r in np.unique(grec[(gp == p) & (gy == a)]):
            idx = np.where(grec == r)[0]; cut = int(len(idx) * 0.6)
            tr_i += list(idx[:cut]); tr_l += [p] * cut
            te_i += list(idx[cut + 3:]); te_l += [p] * (len(idx) - cut - 3)
    for feat in ("raw axes", "motion only"):
        f = FEATS[feat]
        m = ExtraTreesClassifier(300, random_state=SEED, n_jobs=-1).fit(f(G[tr_i]), tr_l)
        rows3.append(dict(activity=ACT[a], features=feat, accuracy=accuracy_score(te_l, m.predict(f(G[te_i]))), chance=1 / len(who)))
S3 = pd.DataFrame(rows3); display(S3.round(3)); S3.round(3).to_csv("study3_reidentification.csv", index=False)
pv = S3.pivot(index="activity", columns="features", values="accuracy")
ax = pv.plot(kind="bar", figsize=(8, 4)); ax.axhline(S3.chance.mean(), color="r", ls="--", label="chance")
ax.set_ylabel("accuracy at telling people apart"); ax.set_ylim(0, 1.05); ax.legend(); plt.xticks(rotation=0)
ax.set_title("Can the same sensor data tell us apart?"); plt.tight_layout()
plt.savefig("figures/study3_reidentification.png", dpi=200); plt.show()

# 8. Charts, confusion matrices and evidence for the slides
L = pd.DataFrame(log); L.to_csv("results_all.csv", index=False)
print("Macro F1:"); display(L.pivot_table(index=["study", "model"], columns="features", values="macro_F1").round(3))

for study in ("S0 public to public", "S1 public to ours"):
    t = L[L.study == study].pivot_table(index="model", columns="features", values="accuracy")
    ax = t.plot(kind="bar", figsize=(9, 4)); ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy"); ax.set_title(study)
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(f"figures/{study.split()[0]}_accuracy.png", dpi=200); plt.show()

def cm(study, feat, model, fname):
    y, p = preds[(study, feat, model)]
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y, p, labels=ACTS, display_labels=NAMES, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax, xticks_rotation=45)
    ax.set_title(f"{study}: {model} on {feat}"); plt.tight_layout(); plt.savefig(f"figures/{fname}.png", dpi=200); plt.show()
cm("S1 public to ours", "raw axes", "ExtraTrees", "cm_S1_raw")
cm("S1 public to ours", BEST, "ExtraTrees", "cm_S1_best")

rows = []
for nm, X, y in [("UCI (waist)", U_all, uy_all), ("ours (pocket)", G, gy)]:
    for a in ACTS:
        mm = X[y == a].mean((0, 1)); rows.append(dict(dataset=nm, activity=ACT[a], x=mm[0], y=mm[1], z=mm[2]))
grav = pd.DataFrame(rows).round(2); grav.to_csv("gravity_by_activity.csv", index=False)
print("Average acceleration (g) per axis. Gravity lands on different axes when the phone sits in a pocket instead of at the waist:")
display(grav.pivot(index="activity", columns="dataset", values=["x", "y", "z"]))

# 9. Save
import shutil
shutil.make_archive("results_package", "zip", ".", "figures")
print("Saved: results_all.csv, study2_calibration.csv, study3_reidentification.csv, gravity_by_activity.csv, figures/, results_package.zip")
