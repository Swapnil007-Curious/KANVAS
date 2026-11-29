"""Export the canonical KAAM and everything the static demo shows to docs/ (model.json, examples.json, demo.json and
the plan_cpu overlay figure).

    python scripts/export_web.py

The demo page (docs/index.html, a static port of the Streamlit app in app/) runs the model in the browser from
these files. The model is the canonical KAAM of the paper: full trace, random split 42, seed 0
(results/runs/full/random/s42, first state in kaam_states.pt), the model behind the curves, the SHAP check and the
case audits.

Everything except three user-level counts is read from tracked files, so the export runs from a clone without the
raw trace:
  results/runs/full/random/s42/{kaam_states.pt, preprocess.json, split.npz, kaam.npz}
  data/processed/publication/kanvas_feature_matrix.csv.gz   (identifier-free, rows in build order)
  results/analysis/full/{model_ci.csv, fold_auc.csv}         (the paper's test AUCs)
  results/interpret/{cases.json, plan_cpu_protocols.csv, user_concentration.csv}
  results/posthoc/louo_like.csv                              (canonical model without User 1's test tasks)
The one-core failure rates of User 1 and of the other users, and User 1's share of the recurring request, need the
user column, which no published file carries. They are computed from data/processed/v2/full_1h.parquet when that
local build exists (only the aggregate counts leave it) and are otherwise carried over from the existing
docs/demo.json.

demo.json holds what the page needs beyond the model: each feature's training distribution (for percentiles,
histograms and the widget ranges), every distinct training request with its runs and failures, the four case
audits, the recurring request and the facts of the Audit tab.

model.json holds each feature's learned curve phi_i on 800 points across the training clip bounds (raw units),
the exact curve value at every value a discrete feature takes in training ("levels"), the bias, the training
mean of each curve (so contributions are measured against the average training task), the preprocessing
constants and the paper's AUC table. The page computes

    logit = bias + sum_i phi_i(clip(x_i)),   phi_i = exact level value if clip(x_i) is a level, else
                                             piecewise-linear interpolation on the 800-point grid

which ``web_logit`` below does in numpy, line for line with docs/kaam.js. KAAM has no categorical inputs; every
feature is numeric, and the five request and machine-size features are discrete, which is what ``levels`` covers.

examples.json holds 30 real test tasks of the canonical split (the ten features in raw units and the true label,
nothing else), spread over caught failures, correct all-clears, missed failures and false alarms at the paper's
0.5 threshold. Test labels are read through kanvas.testaccess, so the export adds one line to
results/test_access_log.jsonl.

The script stops if the model does not reproduce its saved test predictions, the paper's average-task logit or
the four case audits, or if the page's arithmetic drifts from the model by 1e-3 in probability on any test task.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUN = ROOT / "results" / "runs" / "full" / "random" / "s42"
MATRIX = ROOT / "data" / "processed" / "publication" / "kanvas_feature_matrix.csv.gz"
ANALYSIS = ROOT / "results" / "analysis" / "full"
CASES = ROOT / "results" / "interpret" / "cases.json"
INTERPRET = ROOT / "results" / "interpret"
POSTHOC = ROOT / "results" / "posthoc"
FULL_BUILD = ROOT / "data" / "processed" / "v2" / "full_1h.parquet"  # git-ignored; holds the user column
DOCS = ROOT / "docs"
REQUEST_KEY = ["plan_cpu", "plan_mem", "plan_gpu", "inst_num", "cap_gpu"]  # "this exact request on this machine size"
# The app's case names and the fixed rules that pick them (app/export_demo.py), keyed by the paper's names.
CASE_NAMES = {"True positive": ("True positive", "correctly caught failure with the highest predicted risk"),
              "True negative": ("True negative", "correctly cleared task with the lowest predicted risk"),
              "False negative": ("Missed failure", "failure the model missed, with the highest predicted risk"),
              "False positive": ("False alarm", "false alarm with the highest predicted risk")}
MAX_VALUES = 80  # app/export_demo.py: a feature with at most 80 distinct training values keeps value counts
N_GRID = 800  # 200 left three test tasks, one of them the paper's missed failure, on the wrong side of 0.5
MAX_LEVELS = 100  # a feature with at most this many distinct clipped training values is discrete
THRESHOLD = 0.5
PARITY_TOL = 1e-3
EXAMPLES = {"True positive": 8, "True negative": 7, "False negative": 8, "False positive": 7}

FEATURES = ["plan_cpu", "plan_mem", "plan_gpu", "inst_num", "avg_cpu_usr", "avg_gpu_util", "avg_cpu_kernel",
            "avg_load_1", "cap_gpu", "avg_net_receive"]

# What a person reads. display value = raw / scale.
META = {
    "plan_cpu": dict(label="CPU request", unit="cores", scale=100, digits=1, group="request",
                     raw_unit="100 = 1 core", source="pai_task_table.plan_cpu",
                     help="CPU cores the task asked for."),
    "plan_mem": dict(label="Memory request", unit="GB", scale=1, digits=2, group="request", raw_unit="GB",
                     source="pai_task_table.plan_mem", help="Memory the task asked for."),
    "plan_gpu": dict(label="GPU request", unit="GPUs", scale=100, digits=2, group="request",
                     raw_unit="100 = 1 GPU", source="pai_task_table.plan_gpu",
                     help="GPUs the task asked for; fractions share a GPU."),
    "inst_num": dict(label="Instances", unit="instances", scale=1, digits=0, group="request", raw_unit="count",
                     source="pai_task_table.inst_num", help="Copies of the task requested."),
    "avg_cpu_usr": dict(label="Machine user CPU", unit="%", scale=1, digits=1, group="machine", raw_unit="percent",
                        source="pai_machine_metric.machine_cpu_usr",
                        help="User-space CPU on the assigned machine, averaged over other jobs that ended there "
                             "in the hour before the task started."),
    "avg_gpu_util": dict(label="Machine GPU use", unit="%", scale=1, digits=0, group="machine",
                         raw_unit="percent, summed over GPUs", source="pai_machine_metric.machine_gpu",
                         help="GPU utilisation on the machine in the same hour, summed over its GPUs, so values "
                              "above 100% are normal."),
    "avg_cpu_kernel": dict(label="Machine kernel CPU", unit="%", scale=1, digits=1, group="machine",
                           raw_unit="percent", source="pai_machine_metric.machine_cpu_kernel",
                           help="Kernel-space CPU on the machine in the same hour."),
    "avg_load_1": dict(label="Machine load", unit="", scale=1, digits=1, group="machine",
                       raw_unit="1-minute load average", source="pai_machine_metric.machine_load_1",
                       help="1-minute load average on the machine in the same hour."),
    "cap_gpu": dict(label="Machine size", unit="GPUs installed", scale=1, digits=0, group="machine",
                    raw_unit="count", source="pai_machine_spec.cap_gpu", help="GPUs installed on the machine."),
    "avg_net_receive": dict(label="Machine network in", unit="MB/s", scale=1e6, digits=0, group="machine",
                            raw_unit="bytes/s", source="pai_machine_metric.machine_net_receive",
                            help="Network receive rate on the machine in the same hour."),
}

# Columns of the paper's AUC table, in its order (results/analysis/full/model_ci.csv).
COLUMNS = [("random", "all", "Random"), ("time", "all", "Time, all"), ("time", "known users", "Time, known users"),
           ("time", "new users", "Time, new users"), ("grouped", "all", "User-grouped"),
           ("louo-d1", "all", "Without User 1"), ("louo-d14", "all", "Without Users 1, 4")]
MODELS = [("kaam", "KAAM"), ("lr", "Logistic regression"), ("mlp", "MLP"), ("lgbm", "LightGBM")]


# ----------------------------------------------------------------------------- the page's arithmetic
def web_phi(model: dict, name: str, raw) -> np.ndarray:
    """phi_name at raw values, as docs/kaam.js computes it: clip, exact level if any, else linear interpolation."""
    lo, hi = model["preprocess"]["clip"][name]
    v = np.clip(np.asarray(raw, dtype=np.float64), lo, hi)
    xs = np.asarray(model["curves"][name]["x"], dtype=np.float64)
    ys = np.asarray(model["curves"][name]["phi"], dtype=np.float64)
    # interval [xs[i], xs[i+1]] with xs[i] <= v < xs[i+1]; ends clamp to the first / last grid value
    i = np.clip(np.searchsorted(xs, v, side="right") - 1, 0, len(xs) - 2)
    t = (v - xs[i]) / (xs[i + 1] - xs[i])
    out = np.where(v <= xs[0], ys[0], np.where(v >= xs[-1], ys[-1], ys[i] + t * (ys[i + 1] - ys[i])))
    lev = model["levels"].get(name)
    if lev:
        lx = np.asarray(lev["x"], dtype=np.float64)
        lp = np.asarray(lev["phi"], dtype=np.float64)
        j = np.clip(np.searchsorted(lx, v), 0, len(lx) - 1)
        hit = np.abs(lx[j] - v) <= 1e-9 * np.maximum(1.0, np.abs(v))
        out = np.where(hit, lp[j], out)
    return out


def web_logit(model: dict, X: pd.DataFrame) -> np.ndarray:
    """Logit of each row of X (raw units, columns named by feature)."""
    return model["bias"] + sum(web_phi(model, n, X[n].to_numpy()) for n in model["features"])


def web_predict(model: dict, X: pd.DataFrame) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-web_logit(model, X)))


# ----------------------------------------------------------------------------- the PyTorch side
def load_canonical():
    """(model, preprocessor, split) of the canonical KAAM."""
    import torch

    from kanvas import models_v2 as M
    from kanvas.data import FEATURE_NAMES
    from kanvas.preprocess import Preprocessor

    assert list(FEATURE_NAMES) == FEATURES
    j = json.loads((RUN / "preprocess.json").read_text(encoding="utf-8"))
    pp = Preprocessor(tuple(FEATURES), {k: tuple(v) for k, v in j["clip_bounds"].items()},
                      {k: tuple(v) for k, v in j["ranges"].items()})
    model = M.load_kaam(torch.load(RUN / "kaam_states.pt", weights_only=False)[0])
    z = np.load(RUN / "split.npz")
    return model, pp, {k: z[k] for k in ("train", "val", "test")}


def torch_phi(model, name: str, scaled) -> np.ndarray:
    import torch

    with torch.no_grad():
        return model.edges[name](torch.as_tensor(np.asarray(scaled, dtype=np.float32))).numpy().astype(np.float64)


def torch_predict(model, pp, X: pd.DataFrame) -> np.ndarray:
    import torch

    xs = torch.as_tensor(pp.transform(X[FEATURES]).to_numpy(np.float32))
    with torch.no_grad():
        return model(xs).numpy().astype(np.float64)


def load_matrix() -> pd.DataFrame:
    return pd.read_csv(MATRIX, usecols=["task_id"] + FEATURES)


# ----------------------------------------------------------------------------- export
def _sig(v: float, digits: int = 10) -> float:
    return float(f"{v:.{digits}g}")


def build_model_json(model, pp, X_train: pd.DataFrame, test_auc: float, n_test: int) -> dict:
    bias = float(model.bias.detach())
    phi_mean, curves, levels, train = {}, {}, {}, {}
    for n in FEATURES:
        lo, hi = pp.clip_bounds[n]
        assert tuple(pp.ranges[n]) == (lo, hi), n  # clip bounds are the scaling range here
        clipped = X_train[n].clip(lo, hi).to_numpy()
        phi_mean[n] = float(torch_phi(model, n, pp.to_scaled(n, clipped)).mean())
        # N_GRID points across the clip bounds; endpoints exact, inner points rounded, phi evaluated at the stored x
        grid = np.array([lo] + [_sig(v) for v in np.linspace(lo, hi, N_GRID)[1:-1]] + [hi])
        curves[n] = {"x": [float(v) for v in grid],
                     "phi": [round(float(v), 6) for v in torch_phi(model, n, pp.to_scaled(n, grid))]}
        uniq, counts = np.unique(clipped, return_counts=True)
        if len(uniq) <= MAX_LEVELS:
            levels[n] = {"x": [float(v) for v in uniq], "count": [int(c) for c in counts],
                         "phi": [round(float(v), 6) for v in torch_phi(model, n, pp.to_scaled(n, uniq))]}
            entry = {}
        else:
            c, edges = np.histogram(clipped, bins=40, range=(lo, hi))
            entry = {"hist": {"lo": lo, "hi": hi, "counts": [int(v) for v in c]}}
        entry.update({"p5": float(np.quantile(clipped, 0.05)), "p95": float(np.quantile(clipped, 0.95)),
                      "median": float(np.quantile(clipped, 0.5, method="lower")),
                      "below_clip": int((X_train[n] < lo).sum()), "above_clip": int((X_train[n] > hi).sum())})
        train[n] = entry
    baseline = bias + sum(phi_mean.values())

    ci = pd.read_csv(ANALYSIS / "model_ci.csv")
    table = []
    for key, label in MODELS:
        cells = []
        for proto, subset, _ in COLUMNS:
            r = ci[(ci.protocol == proto) & (ci.subset == subset) & (ci.model == key)].iloc[0]
            # six decimals, so the page's three-decimal display rounds once, as the paper does
            cells.append({"auc": round(float(r.auc), 6), "lo": round(float(r.ci_low), 6),
                          "hi": round(float(r.ci_high), 6)})
        table.append({"model": label, "cells": cells})
    folds = pd.read_csv(ANALYSIS / "fold_auc.csv")
    fold_rows = [{"model": label, "auc": [round(float(folds[(folds.fold == f) & (folds.model == key)].auc.iloc[0]), 6)
                                          for f in sorted(folds.fold.unique())]} for key, label in MODELS]
    fold_info = [{"fold": f, "test_users": int(g.test_users.iloc[0]), "test_tasks": int(g.n_test.iloc[0])}
                 for f, g in folds.groupby("fold", sort=True)]

    return {
        "format": "kanvas-web/1",
        "model": {"name": "KAAM", "description": "canonical KAAM: full trace, random split 42, seed 0",
                  "run": "results/runs/full/random/s42", "state": "kaam_states.pt[0]", "parameters": 151,
                  "train_tasks": int(len(X_train)), "test_tasks": n_test, "test_auc": round(test_auc, 6),
                  "threshold": THRESHOLD},
        "features": FEATURES,
        "meta": META,
        "preprocess": {"clip": {n: list(pp.clip_bounds[n]) for n in FEATURES},
                       "scale": {n: list(pp.ranges[n]) for n in FEATURES},
                       "note": "Clip each raw value to the training 1st and 99th percentiles, then min-max scale "
                               "with the clipped training range (the model's input). The curves here are already "
                               "in raw units, so the page only clips."},
        "bias": bias,
        "phi_mean": phi_mean,
        "baseline_logit": baseline,
        "curves": curves,
        "levels": levels,
        "categorical": {},
        "train": train,
        "paper": {"source": "results/analysis/full/model_ci.csv, fold_auc.csv",
                  "dataset": "full trace, 539,816 tasks",
                  "score": "test ROC-AUC: mean over test sets of the mean over five seeds, 95% bootstrap interval "
                           "(users resampled for the user-grouped split)",
                  "columns": [c[2] for c in COLUMNS], "rows": table,
                  "grouped_folds": {"folds": fold_info, "rows": fold_rows}},
    }


def pick_examples(X_test: pd.DataFrame, y_test: np.ndarray, p_test: np.ndarray) -> list:
    """30 distinct test tasks spread over risk within each outcome group; the group extremes are the paper's cases."""
    flagged = p_test >= THRESHOLD
    groups = {"True positive": (y_test == 1) & flagged, "True negative": (y_test == 0) & ~flagged,
              "False negative": (y_test == 1) & ~flagged, "False positive": (y_test == 0) & flagged}
    used, out = set(), []
    for name, k in EXAMPLES.items():
        idx = np.where(groups[name])[0]
        idx = idx[np.argsort(p_test[idx], kind="stable")]
        keys = [tuple(r) for r in X_test.iloc[idx][FEATURES].to_numpy()]
        picked = []
        for target in np.linspace(0, len(idx) - 1, k).round().astype(int):
            # nearest row to the target rank whose feature vector is not taken yet
            for step in range(len(idx)):
                for pos in (target + step, target - step):
                    if 0 <= pos < len(idx) and keys[pos] not in used:
                        break
                else:
                    continue
                break
            used.add(keys[pos])
            picked.append(int(idx[pos]))
        for i in picked:
            out.append({"group": name, "row": i, "risk": float(p_test[i]), "label": int(y_test[i])})
    return out


# ----------------------------------------------------------------------------- the app's data (docs/demo.json)
def _request_mask(X: pd.DataFrame, values: dict) -> np.ndarray:
    return np.all([X[k].to_numpy() == values[k] for k in REQUEST_KEY], axis=0)


def user_facts(X: pd.DataFrame, y_all: np.ndarray, split: dict, template: dict, fp_request: dict) -> dict:
    """Counts that need the user column: from the local full build if present, else from the existing demo.json."""
    if not FULL_BUILD.exists():
        old = DOCS / "demo.json"
        if not old.exists():
            raise SystemExit(f"{FULL_BUILD} is missing and there is no earlier docs/demo.json to take the "
                             "user-level counts from")
        print(f"note: {FULL_BUILD.name} not found; user-level counts carried over from docs/demo.json")
        return json.loads(old.read_text(encoding="utf-8"))["user_facts"]
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_experiments import dominant_users

    users = pd.read_parquet(FULL_BUILD, columns=["user"])["user"].to_numpy()
    assert len(users) == len(X)
    u1, _ = dominant_users()  # the paper's User 1
    tr = split["train"]
    Xt, yt, ut = X.iloc[tr], y_all[tr], users[tr]
    is1 = ut == u1
    one = Xt["plan_cpu"].to_numpy() == 100  # one core, as in notebook 06
    others = one & ~is1
    tpl, fp = _request_mask(Xt, template), _request_mask(Xt, fp_request)
    return {"source": "canonical training split; user column from data/processed/v2/full_1h.parquet",
            "one_core_user1": {"tasks": int((one & is1).sum()), "failure_rate": float(yt[one & is1].mean())},
            "one_core_others": {"tasks": int(others.sum()), "users": int(len(np.unique(ut[others]))),
                                "failure_rate": float(yt[others].mean())},
            "not_one_core": {"tasks": int((~one).sum()), "failure_rate": float(yt[~one].mean())},
            "template_user1_share": float(is1[tpl].mean()),
            "fp_request_user1_share": float(is1[fp].mean()) if fp.any() else 0.0}


def plot_overlay(X_train: pd.DataFrame, pp, path: Path):
    """app/assets/plan_cpu_curve_overlay_dark.png redrawn with the canonical curve and the one trained without
    User 1 (same figure code as kanvas.robustness.plot_curve_overlay, colours sampled from the dark original)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, INK, INK2, AXIS, ZERO, GRID, RUG = "#14171d", "#f4f4f4", "#b8b7b1", "#3d3c33", "#424137", "#201f1d", "#7e7c76"
    runs = {"random/s42": ("random task-level split (canonical)", "#6ca2e3"),
            "louo/d1": ("split without User 1 (seed 0)", "#f1946f")}
    curves = pd.read_csv(INTERPRET / "plan_cpu_protocols.csv")
    rc = {"axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
          "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
          "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.8,
          "legend.frameon": False, "legend.labelcolor": INK}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        for run, (label, color) in runs.items():
            part = curves[curves["run"] == run]
            ax.plot(part["x"], part["phi"], color=color, lw=2.4, label=label)
        rug = X_train["plan_cpu"].clip(*pp.clip_bounds["plan_cpu"]).sample(600, random_state=0)
        ax.plot(rug, np.full(len(rug), 0.02), "|", color=RUG, alpha=0.25, ms=6, transform=ax.get_xaxis_transform())
        ax.axhline(0, color=ZERO, lw=0.8)
        ax.set_xlabel("plan_cpu (raw units)", fontsize=9)
        ax.set_ylabel("φ contribution to failure log-odds\n(centered on this window)", fontsize=9)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.legend(loc="best", fontsize=9)
        ax.set_title("plan_cpu: the curve the model learns, with and without User 1 in training", loc="left",
                     fontsize=12, pad=18)
        ax.text(0, 1.015, "φ over the canonical training 5th-95th percentile window, each centered on its own mean "
                "there", transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def build_demo_json(model_json, pp, split, X, y_all, X_test, y_test, p_test, examples, cases_json) -> dict:
    from sklearn.metrics import roc_auc_score

    X_train = X.iloc[split["train"]][FEATURES]
    y_train = y_all[split["train"]]
    # the four case audits, in the app's order and with its names and rules
    by_case = {e["paper_case"]: e for e in examples if "paper_case" in e}
    risk = dict(zip([e["id"] for e in examples], web_predict(model_json, pd.DataFrame([e["x"] for e in examples]))))
    cases = []
    for paper_name, (name, rule) in CASE_NAMES.items():
        e = by_case[paper_name]
        cases.append({"name": name, "rule": rule, "values": e["x"], "true_label": e["label"],
                      "risk": float(risk[e["id"]])})

    # training distributions, as the model sees the values (clipped to the training bounds)
    lo_hi = {}
    for n in FEATURES:
        clo, chi = pp.clip_bounds[n]
        vals = [c["values"][n] for c in cases]
        lo_hi[n] = (float(min(clo, *vals)), float(max(chi, *vals)))
    dist = {}
    for n in FEATURES:
        clo, chi = pp.clip_bounds[n]
        v = X_train[n].clip(clo, chi).to_numpy()
        uniq, counts = np.unique(v, return_counts=True)
        e = {"lo": lo_hi[n][0], "hi": lo_hi[n][1], "p5": float(np.quantile(v, 0.05)),
             "p95": float(np.quantile(v, 0.95)), "median": float(np.median(v))}
        if len(uniq) <= MAX_VALUES:
            e["values"], e["counts"] = [float(x) for x in uniq], [int(c) for c in counts]
        else:
            e["quantiles"] = [round(float(q), 8) for q in np.quantile(v, np.linspace(0, 1, 201))]
            c, edges = np.histogram(v, bins=40, range=(clo, chi))
            e["hist"] = {"counts": [int(x) for x in c], "edges": [float(x) for x in edges]}
        if n in REQUEST_KEY:  # every value a select widget offers (all rows, clipped)
            e["choices"] = [float(x) for x in np.unique(X[n].clip(clo, chi))]
        dist[n] = e

    # every distinct training request (clipped, like the widgets), as indices into the choices
    Xc = X_train[REQUEST_KEY].copy()
    for n in REQUEST_KEY:
        Xc[n] = Xc[n].clip(*pp.clip_bounds[n])
    g = Xc.assign(label=y_train).groupby(REQUEST_KEY)["label"].agg(["size", "sum"]).reset_index()
    index = {n: {x: i for i, x in enumerate(dist[n]["choices"])} for n in REQUEST_KEY}
    rows = [[index[n][float(r[n])] for n in REQUEST_KEY] for _, r in g.iterrows()]
    lookup = {tuple(dist[n]["choices"][i] for n, i in zip(REQUEST_KEY, row)): (int(s), int(f))
              for row, s, f in zip(rows, g["size"], g["sum"])}

    def request_of(case_name):
        c = next(c for c in cases if c["name"] == case_name)
        return {k: c["values"][k] for k in REQUEST_KEY}

    template, fp_request = request_of("True positive"), request_of("False alarm")
    t_runs, t_failed = lookup[tuple(template[k] for k in REQUEST_KEY)]
    f_runs, f_failed = lookup.get(tuple(fp_request[k] for k in REQUEST_KEY), (0, 0))
    is_tpl = _request_mask(X_test, template)
    auc_wo = float(roc_auc_score(y_test[~is_tpl], p_test[~is_tpl]))
    uf = user_facts(X, y_all, split, template, fp_request)
    fp_case = next(c for c in cases_json["cases"] if c["case"] == "False positive")

    ci = pd.read_csv(ANALYSIS / "model_ci.csv")

    def auc(proto, model, subset="all"):
        r = ci[(ci.protocol == proto) & (ci.subset == subset) & (ci.model == model)].iloc[0]
        return {"auc": float(r.auc), "lo": float(r.ci_low), "hi": float(r.ci_high)}

    conc = pd.read_csv(INTERPRET / "user_concentration.csv")
    top = conc[(conc.dataset == "full") & (conc.k == 1)].iloc[0]
    like = pd.read_csv(POSTHOC / "louo_like.csv")
    wo1 = like[(like.dataset == "full") & (like.population == "without User 1") & (like.model == "kaam")
               & like.trained_with.str.startswith("all users")].iloc[0]
    pc = pd.read_csv(INTERPRET / "plan_cpu_protocols.csv")

    def at_one_core(run):
        part = pc[pc["run"] == run]
        return float(part.iloc[(part["x"] - 100).abs().argmin()]["phi"])

    grouped = [auc("grouped", m)["auc"] for m in ("kaam", "lr", "mlp", "lgbm")]
    # one vertical scale for every curve: the curves' extremes rounded out to 0.25, as (-1.0, 1.75) was for v1
    ys = [p - model_json["phi_mean"][n] for n in FEATURES for p in model_json["curves"][n]["phi"]]
    y_range = [float(np.floor(min(ys) * 4) / 4), float(np.ceil(max(ys) * 4) / 4)]

    return {
        "format": "kanvas-demo/1",
        "metrics": {"test_auc": model_json["model"]["test_auc"], "test_tasks": model_json["model"]["test_tasks"],
                    "train_tasks": model_json["model"]["train_tasks"]},
        "threshold": THRESHOLD,
        "y_range": y_range,
        "dist": dist,
        "requests": {"columns": REQUEST_KEY, "rows": rows, "runs": [int(x) for x in g["size"]],
                     "failed": [int(x) for x in g["sum"]]},
        "cases": cases,
        "template": {"values": template, "train_runs": t_runs, "train_failed": t_failed,
                     "user1_share": uf["template_user1_share"], "test_tasks": int(is_tpl.sum()),
                     "test_auc_without": auc_wo},
        "fp_request": {"values": fp_request, "train_runs": f_runs, "train_failed": f_failed,
                       "user1_share": uf["fp_request_user1_share"],
                       "plan_cpu_contribution": float(fp_case["contribution"]["plan_cpu"])},
        "audit": {"top_user": {"failure_share": float(top.failure_share), "task_share": float(top.task_share)},
                  "auc_without_user1": {"auc": float(wo1.auc), "n_test": int(wo1.n_test)},
                  "grouped": auc("grouped", "kaam"), "grouped_range": [min(grouped), max(grouped)],
                  "random": {m: auc("random", m)["auc"] for m in ("kaam", "mlp", "lgbm")},
                  "plan_cpu_one_core": {"canonical": at_one_core("random/s42"),
                                        "without_user1": at_one_core("louo/d1")}},
        "user_facts": uf,
    }


def main():
    from sklearn.metrics import roc_auc_score

    from kanvas.testaccess import test_labels

    model, pp, split = load_canonical()
    X = load_matrix()
    assert X["task_id"].tolist() == list(range(len(X))) and len(X) == 539_816
    X_train, X_test = X.iloc[split["train"]][FEATURES], X.iloc[split["test"]][FEATURES]

    # 1. the model reproduces its saved test predictions (the right model, the right rows)
    p_test = torch_predict(model, pp, X_test)
    saved = np.load(RUN / "kaam.npz")["test_pred"][0].astype(np.float64)
    gap = float(np.abs(p_test - saved).max())
    print(f"canonical KAAM vs saved test predictions: max gap {gap:.2e} over {len(p_test):,} tasks")
    assert gap < 1e-6

    y_all = pd.read_csv(MATRIX, usecols=["label"])["label"].to_numpy()
    y_test = test_labels(y_all, split["test"], dataset="full", protocol="random", split="s42",
                         purpose="web demo export: examples and test AUC (scripts/export_web.py)")
    test_auc = float(roc_auc_score(y_test, p_test))
    print(f"test ROC-AUC {test_auc:.4f}")

    out = build_model_json(model, pp, X_train, test_auc, len(X_test))

    # 2. the paper's average training task and case audits
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    print(f"average training task logit {out['baseline_logit']:+.6f} (paper {cases['baseline_logit']:+.6f})")
    assert abs(out["baseline_logit"] - cases["baseline_logit"]) < 1e-5

    # 3. the page's arithmetic against the model on every test task
    p_web = web_predict(out, X_test)
    gap = np.abs(p_web - p_test)
    print(f"page arithmetic vs PyTorch, all test tasks: max {gap.max():.2e}, mean {gap.mean():.2e}; "
          f"test ROC-AUC {roc_auc_score(y_test, p_web):.4f}")
    assert gap.max() < PARITY_TOL
    # the app shows flagged / not flagged and names each case's outcome: no task may change side of the threshold
    flips = int(((p_web >= THRESHOLD) != (p_test >= THRESHOLD)).sum())
    print(f"test tasks on a different side of the {THRESHOLD} threshold: {flips}")
    assert flips == 0

    # 4. examples
    picks = pick_examples(X_test, y_test, p_test)
    for c in cases["cases"]:
        hit = [p for p in picks if p["group"] == c["case"] and abs(p["risk"] - c["risk"]) < 1e-6]
        assert len(hit) == 1, c["case"]
        assert all(abs(X_test.iloc[hit[0]["row"]][n] - c["raw"][n]) < 1e-9 * max(1, abs(c["raw"][n]))
                   for n in FEATURES), c["case"]
        hit[0]["paper_case"] = c["case"]
    examples = []
    for k, p in enumerate(picks, 1):
        row = X_test.iloc[p["row"]]
        e = {"id": k, "label": p["label"], "x": {n: float(row[n]) for n in FEATURES}}
        if "paper_case" in p:
            e["paper_case"] = p["paper_case"]
        examples.append(e)
    counts = pd.Series([p["group"] for p in picks]).value_counts().to_dict()
    print(f"examples: {len(examples)} ({counts}); paper cases included: "
          f"{sum('paper_case' in e for e in examples)}")
    assert len(examples) == 30 and len({tuple(e['x'].values()) for e in examples}) == 30

    DOCS.mkdir(exist_ok=True)
    (DOCS / "model.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    (DOCS / "examples.json").write_text(json.dumps({"source": "test split of the canonical KAAM (full trace, random "
                                                               "split 42); raw feature values and true label only",
                                                    "examples": examples}, separators=(",", ":")),
                                        encoding="utf-8")
    # 5. what the app shows beyond the model, and the redrawn overlay figure
    demo = build_demo_json(out, pp, split, X[FEATURES], y_all, X_test, y_test, p_test, examples, cases)
    t, a, u = demo["template"], demo["audit"], demo["user_facts"]
    print(f"recurring request: {t['train_runs']:,} training runs, {t['train_failed'] / t['train_runs']:.1%} failed, "
          f"{t['user1_share']:.1%} from User 1; {t['test_tasks']:,} test tasks, AUC without them "
          f"{t['test_auc_without']:.4f}; {len(demo['requests']['rows']):,} distinct training requests")
    print(f"one-core training tasks: User 1 {u['one_core_user1']['tasks']:,} at "
          f"{u['one_core_user1']['failure_rate']:.1%}, {u['one_core_others']['users']} other users "
          f"{u['one_core_others']['tasks']:,} at {u['one_core_others']['failure_rate']:.1%}, rest "
          f"{u['not_one_core']['tasks']:,} at {u['not_one_core']['failure_rate']:.1%}")
    print(f"plan_cpu at one core: canonical {a['plan_cpu_one_core']['canonical']:+.2f}, without User 1 "
          f"{a['plan_cpu_one_core']['without_user1']:+.2f}; y range {demo['y_range']}")
    (DOCS / "demo.json").write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")
    plot_overlay(X_train, pp, DOCS / "assets" / "plan_cpu_curve_overlay_dark.png")
    for f in ("model.json", "examples.json", "demo.json", "assets/plan_cpu_curve_overlay_dark.png"):
        print(f"wrote docs/{f}: {(DOCS / f).stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
