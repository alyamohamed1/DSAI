"""Final-report analyses (the "what remains to be tested" list of Progress Report 2).

1. Bootstrap 95% confidence intervals for the main test metrics.
2. Statistical comparison of Logistic Regression and Random Forest (McNemar test + paired bootstrap).
3. Probability calibration (reliability curve, Brier score).
4. A decision threshold chosen on training data (out-of-fold predictions) to miss fewer fearful cats.
5. Error analysis: errors by distance from the class threshold and by group at the chosen threshold.

Run after scripts/train_tabular.py (it reuses the tuned hyperparameters and the saved intake model).
The test split is only used for reporting; every choice is made on the training split.

Usage: python scripts/final_analysis.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning,ignore::FutureWarning")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from catsense import config as C
from catsense import data, evaluate
from catsense.features import feature_columns
from catsense.models import build

N_BOOT = 2000
FN_COST = 2.0  # a missed fearful cat is treated as twice as costly as a false "fearful" flag
THRESHOLDS = np.round(np.arange(0.20, 0.801, 0.01), 2)
BLUE, RED, GREY = "#4C72B0", "#C44E52", "#8C8C8C"


def tuned_pipeline(results: pd.DataFrame, model: str, numeric, categorical):
    """Rebuilds the CV-selected configuration from tabular_results.csv (no new tuning)."""
    row = results[(results.feature_set == "combined") & (results.model == model)].iloc[0]
    pipe, _ = build(model, numeric, categorical)
    return pipe.set_params(**{f"clf__{k}": v for k, v in json.loads(row.best_params).items()})


def bootstrap(y, preds: dict, scores: dict, rng) -> pd.DataFrame:
    """Percentile bootstrap over test cats; the same resamples are used for every model (paired)."""
    y = np.asarray(y)
    names = list(preds)
    draws = {n: [] for n in names}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        for n in names:
            draws[n].append(evaluate.binary_metrics(y[idx], preds[n][idx], scores[n][idx]))
    rows = []
    for n in names:
        d = pd.DataFrame(draws[n])
        point = evaluate.binary_metrics(y, preds[n], scores[n])
        for metric in ["accuracy", "recall", "precision", "macro_f1", "roc_auc"]:
            lo, hi = np.percentile(d[metric], [2.5, 97.5])
            rows.append({"model": n, "metric": metric, "estimate": point[metric], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows), {n: pd.DataFrame(draws[n]) for n in names}


def costs(y, proba):
    out = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        m = evaluate.binary_metrics(y, pred, proba)
        out.append({"threshold": t, "fn": fn, "fp": fp, "cost": FN_COST * fn + fp, **m})
    return pd.DataFrame(out)


def kitten_fnr(test, pred):
    k = (test["AGE_BEHAVIOUR"] < 1) & (test[C.TARGET] == 1)
    return float((pred[k.to_numpy()] == 0).mean())


def main():
    log = []

    def say(msg=""):
        print(msg)
        log.append(msg)

    rng = np.random.default_rng(C.RANDOM_STATE)
    df = data.load_clean()
    train, test, threshold = data.split(df)
    y_train, y_test = train[C.TARGET].to_numpy(), test[C.TARGET].to_numpy()
    results = pd.read_csv(C.RESULTS / "tabular_results.csv")
    numeric, categorical = feature_columns("combined", train)
    X_train, X_test = train[numeric + categorical], test[numeric + categorical]

    lr = tuned_pipeline(results, "logreg", numeric, categorical).fit(X_train, y_train)
    rf = tuned_pipeline(results, "random_forest", numeric, categorical).fit(X_train, y_train)
    intake = joblib.load(C.MODELS / "intake_model.joblib")
    X_intake_train = train[intake["numeric"] + intake["categorical"]]
    X_intake_test = test[intake["numeric"] + intake["categorical"]]

    scores = {
        "Baseline": np.full(len(test), y_train.mean()),
        "Logistic Regression": lr.predict_proba(X_test)[:, 1],
        "Random Forest": rf.predict_proba(X_test)[:, 1],
        "10-item intake form": intake["model"].predict_proba(X_intake_test)[:, 1],
    }
    preds = {"Baseline": np.zeros(len(test), dtype=int)}
    preds.update({n: (s >= 0.5).astype(int) for n, s in scores.items() if n != "Baseline"})

    # 1. Bootstrap confidence intervals
    ci, draws = bootstrap(y_test, preds, scores, rng)
    ci.to_csv(C.RESULTS / "final_bootstrap_ci.csv", index=False)
    say(f"1. Bootstrap 95% CIs ({N_BOOT} resamples of the {len(test)} test cats)")
    say(ci[ci.metric.isin(["macro_f1", "roc_auc", "recall"])].round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    sub = ci[ci.metric == "macro_f1"].iloc[::-1]
    ax.errorbar(sub.estimate, sub.model, xerr=[sub.estimate - sub.ci_low, sub.ci_high - sub.estimate],
                fmt="o", color=BLUE, capsize=4)
    for _, r in sub.iterrows():
        ax.annotate(f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", (r.ci_high, r.model),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_xlim(0.25, 1.0)
    ax.set_xlabel("Held-out test macro-F1 (95% bootstrap CI)")
    ax.set_title("Model comparison with uncertainty")
    fig.tight_layout(); fig.savefig(C.FIGURES / "final_ci_macro_f1.png", dpi=150); plt.close(fig)

    # 2. Logistic Regression vs Random Forest
    lr_ok = preds["Logistic Regression"] == y_test
    rf_ok = preds["Random Forest"] == y_test
    b, c = int((lr_ok & ~rf_ok).sum()), int((~lr_ok & rf_ok).sum())
    p_mcnemar = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    diff = draws["Logistic Regression"] - draws["Random Forest"]
    tests = pd.DataFrame([
        {"test": "McNemar exact (accuracy)", "lr_only_correct": b, "rf_only_correct": c, "p_value": p_mcnemar},
        *[{"test": f"paired bootstrap LR - RF ({m})", "difference": float(diff[m].mean()),
           "ci_low": float(np.percentile(diff[m], 2.5)), "ci_high": float(np.percentile(diff[m], 97.5))}
          for m in ["macro_f1", "roc_auc", "recall"]],
    ])
    tests.to_csv(C.RESULTS / "final_model_tests.csv", index=False)
    say("\n2. Logistic Regression vs Random Forest")
    say(tests.round(4).to_string(index=False))

    # 3. Calibration
    say("\n3. Calibration on the test split")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], ":", color=GREY, label="Perfect calibration")
    cal_rows = []
    for name, color in [("Logistic Regression", BLUE), ("Random Forest", RED), ("10-item intake form", "#55A868")]:
        frac, mean = calibration_curve(y_test, scores[name], n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, scores[name])
        ece = float(np.mean(np.abs(frac - mean)))
        cal_rows.append({"model": name, "brier": brier, "mean_abs_calibration_gap": ece})
        ax.plot(mean, frac, "o-", color=color, ms=4, label=f"{name} (Brier {brier:.3f})")
    ax.set_xlabel("Mean predicted probability (decile)"); ax.set_ylabel("Observed share of higher-fear cats")
    ax.set_title("Reliability curves (held-out test)"); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(C.FIGURES / "final_calibration.png", dpi=150); plt.close(fig)
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(C.RESULTS / "final_calibration.csv", index=False)
    say(cal.round(4).to_string(index=False))

    # 4. Decision threshold chosen on out-of-fold training predictions (cost: FN = 2 x FP)
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    say(f"\n4. Decision threshold (minimum out-of-fold cost on training data, FN cost = {FN_COST:g} x FP)")
    thr_rows, chosen = [], {}
    for name, model, Xtr, Xte in [("Logistic Regression", lr, X_train, X_test),
                                  ("10-item intake form", intake["model"], X_intake_train, X_intake_test)]:
        oof = cross_val_predict(clone(model), Xtr, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        curve = costs(y_train, oof)
        t = float(curve.loc[curve.cost.idxmin(), "threshold"])
        chosen[name] = (t, curve)
        proba = model.predict_proba(Xte)[:, 1]
        for label, cut in [("0.50 (default)", 0.5), (f"{t:.2f} (cost-tuned)", t)]:
            pred = (proba >= cut).astype(int)
            m = evaluate.binary_metrics(y_test, pred, proba)
            thr_rows.append({
                "model": name, "threshold": label, **{k: m[k] for k in ["accuracy", "precision", "recall", "macro_f1"]},
                "false_negatives": int(((pred == 0) & (y_test == 1)).sum()),
                "false_positives": int(((pred == 1) & (y_test == 0)).sum()),
                "kitten_fnr": kitten_fnr(test, pred),
            })
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(C.RESULTS / "final_threshold.csv", index=False)
    say(thr.round(3).to_string(index=False))

    t_lr, curve = chosen["Logistic Regression"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(curve.threshold, curve.recall, color=RED, label="Recall (higher fear)")
    ax.plot(curve.threshold, curve.precision, color=BLUE, label="Precision (higher fear)")
    ax.plot(curve.threshold, curve.macro_f1, color=GREY, label="Macro-F1")
    ax2 = ax.twinx()
    ax2.plot(curve.threshold, curve.cost, "k--", lw=1, label=f"Cost = {FN_COST:g}·FN + FP")
    ax2.set_ylabel("Out-of-fold cost")
    ax.axvline(t_lr, color="k", lw=0.8); ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.text(t_lr, 0.05, f" chosen {t_lr:.2f}", fontsize=8)
    ax.set_xlabel("Decision threshold on P(higher fear)"); ax.set_ylim(0, 1)
    ax.set_title("Threshold choice on training data (5-fold out-of-fold, LR)")
    lines = ax.get_legend_handles_labels(); lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=7, loc="center right")
    fig.tight_layout(); fig.savefig(C.FIGURES / "final_threshold.png", dpi=150); plt.close(fig)

    # 5. Error analysis
    say("\n5. Error analysis (Logistic Regression)")
    margin = (test[C.TARGET_SCORE] - threshold).abs()
    bands = pd.cut(margin, [0, 0.25, 0.5, 1.0, np.inf], labels=["<0.25", "0.25-0.5", "0.5-1.0", ">1.0"])
    err = (pd.DataFrame({"distance_from_threshold": bands, "error": ~lr_ok})
           .groupby("distance_from_threshold", observed=True)["error"].agg(n="size", error_rate="mean").reset_index())
    err["share_of_all_errors"] = (err.error_rate * err.n) / (~lr_ok).sum()
    err.to_csv(C.RESULTS / "final_error_by_margin.csv", index=False)
    say(err.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(err.distance_from_threshold.astype(str), err.error_rate, color=BLUE)
    for i, r in err.iterrows():
        ax.text(i, r.error_rate + 0.01, f"{r.error_rate:.0%}\nn={r.n}", ha="center", fontsize=8)
    ax.set_xlabel("|fearfulness score - training median| (SD units)"); ax.set_ylabel("Test error rate")
    ax.set_ylim(0, max(err.error_rate) * 1.35)
    ax.set_title("Errors concentrate near the class boundary")
    fig.tight_layout(); fig.savefig(C.FIGURES / "final_error_margin.png", dpi=150); plt.close(fig)

    pred_tuned = (scores["Logistic Regression"] >= t_lr).astype(int)
    groups = evaluate.subgroup_errors(test, preds["Logistic Regression"]).assign(threshold="0.50")
    groups_t = evaluate.subgroup_errors(test, pred_tuned).assign(threshold=f"{t_lr:.2f}")
    pd.concat([groups, groups_t]).to_csv(C.RESULTS / "final_subgroup_errors.csv", index=False)
    show = pd.concat([groups, groups_t])
    show = show[show.attribute.isin(["SEX", "age_band", "OTHER_CATS"])]
    say(show.pivot_table(index=["attribute", "group"], columns="threshold",
                         values="false_negative_rate").round(3).to_string())

    # Hardest test cats: confident mistakes (for the report's error discussion)
    conf = test.assign(p=scores["Logistic Regression"], wrong=~lr_ok)
    conf = conf[conf.wrong].assign(confidence=lambda d: (d.p - 0.5).abs()).sort_values("confidence", ascending=False)
    conf[["CATID", "BREEDGROUP", "SEX", "AGE_BEHAVIOUR", C.TARGET_SCORE, C.TARGET, "p"]].head(20).to_csv(
        C.RESULTS / "final_confident_errors.csv", index=False)
    say(f"confident errors (|p-0.5| > 0.3): {(conf.confidence > 0.3).sum()} of {len(conf)} errors")

    # The app flags cats at or above the cost-tuned threshold of the intake model for staff follow-up
    t_intake = chosen["10-item intake form"][0]
    intake["follow_up_threshold"] = t_intake
    joblib.dump(intake, C.MODELS / "intake_model.joblib")
    say(f"\nintake model follow-up threshold saved: {t_intake:.2f}")
    (C.RESULTS / "final_analysis.log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
