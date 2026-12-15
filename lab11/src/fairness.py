"""Lab 11 task 3: group fairness of an income classifier on UCI Adult (income > 50K).

    python lab11/src/fairness.py            # downloads Adult once (sklearn fetch_openml, cached in data/openml)
    python lab11/src/fairness.py --force

Model: one-hot + standardised features -> logistic regression (sklearn). `sex` and `race` are NOT
features; they are used only to slice the evaluation (and, for the mitigation, to pick a threshold).
Splits (stratified, seed 42): 70% train+val / 30% test; 20% of the first part is a validation set on
which the per-group thresholds are chosen, so the test set is never used for any choice.
Metrics per group: n, accuracy, positive (predicted >50K) rate, TPR, FPR. Groups with < min_group_n samples
or < 30 positives are flagged low_confidence; *_confident gaps use only the other groups.
  DPD = max - min positive rate;  EOD = max(TPR max-min, FPR max-min)   (over the groups of one attribute)
Mitigation: per-group thresholds (post-processing). For each group of the attribute, the threshold on the
validation set whose TPR is closest to the overall validation TPR at 0.5 ("equal opportunity").
Proxy check: how well the remaining features predict `sex` (AUC of a second logistic regression).
Outputs: results/fairness_groups.csv, fairness_summary.csv, fairness.json, fairness.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import LAB_DIR, RES, cached, load_cfg, save_json


def load_adult(cfg):
    F = cfg["fairness"]
    home = (LAB_DIR / F["data_home"]).resolve()
    d = fetch_openml("adult", version=2, as_frame=True, data_home=str(home), parser="auto")
    X = d.data.copy()
    y = (d.target.astype(str).str.strip().str.startswith(">50K")).astype(int).to_numpy()
    for c in X.select_dtypes("category").columns:
        X[c] = X[c].astype(str).replace("nan", "missing")
    return X, y


def make_model(feats_num, feats_cat):
    pre = ColumnTransformer([("num", StandardScaler(), feats_num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), feats_cat)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def group_table(y, pred, groups, min_n):
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        yt, yp = y[m], pred[m]
        pos, neg = yt == 1, yt == 0
        rows.append({"group": g, "n": int(m.sum()), "n_pos": int(pos.sum()),
                     "accuracy": float((yt == yp).mean()), "positive_rate": float(yp.mean()),
                     "tpr": float(yp[pos].mean()) if pos.any() else np.nan,
                     "fpr": float(yp[neg].mean()) if neg.any() else np.nan,
                     "low_confidence": bool(m.sum() < min_n or pos.sum() < 30)})
    return pd.DataFrame(rows)


def gaps(t):
    """DPD and EOD over the groups of one attribute (all groups, incl. low-confidence ones)."""
    dpd = t.positive_rate.max() - t.positive_rate.min()
    tpr_d, fpr_d = t.tpr.max() - t.tpr.min(), t.fpr.max() - t.fpr.min()
    c = t[~t.low_confidence]                                    # only groups with n >= min_n and >= 30 positives
    return {"dpd": float(dpd), "tpr_diff": float(tpr_d), "fpr_diff": float(fpr_d), "eod": float(max(tpr_d, fpr_d)),
            "dpd_confident": float(c.positive_rate.max() - c.positive_rate.min()),
            "eod_confident": float(max(c.tpr.max() - c.tpr.min(), c.fpr.max() - c.fpr.min()))}


def tpr_thresholds(p, y, groups, target):
    """Per group: the threshold (grid 0.01 .. 0.99) whose validation TPR is closest to `target`."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    th = {}
    for g in pd.unique(groups):
        m = (groups == g) & (y == 1)
        if m.sum() == 0:
            th[g] = 0.5
            continue
        tprs = np.array([(p[m] >= t).mean() for t in grid])
        th[g] = float(grid[np.argmin(np.abs(tprs - target))])
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    F = cfg["fairness"]
    out = RES / "fairness.json"
    res = cached(out, args.force)
    if res is None:
        X, y = load_adult(cfg)
        S = X[F["sensitive"]].copy()
        S["sex_race"] = S["sex"] + " / " + S["race"]
        Xf = X.drop(columns=F["sensitive"] + F["drop"])
        num = list(Xf.select_dtypes("number").columns)
        cat = [c for c in Xf.columns if c not in num]
        idx = np.arange(len(y))
        i_trv, i_te = train_test_split(idx, test_size=F["test_size"], stratify=y, random_state=cfg["seed"])
        i_tr, i_va = train_test_split(i_trv, test_size=F["val_size"], stratify=y[i_trv], random_state=cfg["seed"])
        model = make_model(num, cat).fit(Xf.iloc[i_tr], y[i_tr])
        p_va = model.predict_proba(Xf.iloc[i_va])[:, 1]
        p_te = model.predict_proba(Xf.iloc[i_te])[:, 1]
        t0 = F["threshold"]
        pred0 = (p_te >= t0).astype(int)
        y_te = y[i_te]

        groups, summary, thresholds = [], [], {}
        target_tpr = float((p_va[y[i_va] == 1] >= t0).mean())
        for attr in ["sex", "race", "sex_race"]:
            g_te = S[attr].to_numpy()[i_te]
            t = group_table(y_te, pred0, g_te, F["min_group_n"])
            groups.append(t.assign(attribute=attr, variant="before"))
        for attr in F["sensitive"]:                             # mitigation, one attribute at a time
            g_va, g_te = S[attr].to_numpy()[i_va], S[attr].to_numpy()[i_te]
            th = tpr_thresholds(p_va, y[i_va], g_va, target_tpr)
            thresholds[attr] = th
            pred1 = (p_te >= np.vectorize(th.get)(g_te)).astype(int)
            t_after = group_table(y_te, pred1, g_te, F["min_group_n"])
            groups.append(t_after.assign(attribute=attr, variant=f"per-group thresholds ({attr})"))
            t_before = [g for g in groups if g.attribute.iloc[0] == attr and g.variant.iloc[0] == "before"][0]
            for variant, t_, pr in (("before", t_before, pred0), (f"per-group thresholds ({attr})", t_after, pred1)):
                summary.append({"attribute": attr, "variant": variant, "accuracy": float((pr == y_te).mean()),
                                "positive_rate": float(pr.mean()), **gaps(t_)})
            # the other attribute after this mitigation (side effect)
            other = [a for a in F["sensitive"] if a != attr][0]
            t_o = group_table(y_te, pred1, S[other].to_numpy()[i_te], F["min_group_n"])
            summary.append({"attribute": other, "variant": f"per-group thresholds ({attr})",
                            "accuracy": float((pred1 == y_te).mean()), "positive_rate": float(pred1.mean()), **gaps(t_o)})

        # proxy check: can the non-sensitive features recover sex?
        ys = (S["sex"].to_numpy() == "Male").astype(int)
        proxy = make_model(num, cat).fit(Xf.iloc[i_tr], ys[i_tr])
        auc_all = roc_auc_score(ys[i_te], proxy.predict_proba(Xf.iloc[i_te])[:, 1])
        rel = ["relationship", "marital-status"]
        proxy2 = make_model([], rel).fit(Xf.iloc[i_tr][rel], ys[i_tr])
        auc_rel = roc_auc_score(ys[i_te], proxy2.predict_proba(Xf.iloc[i_te][rel])[:, 1])
        coefs = model[-1].coef_[0]
        names = model[0].get_feature_names_out()
        top = sorted(zip(names, coefs), key=lambda t: -abs(t[1]))[:8]

        res = {"n_total": int(len(y)), "n_train": len(i_tr), "n_val": len(i_va), "n_test": len(i_te),
               "base_rate_test": float(y_te.mean()), "features": num + cat,
               "excluded_features": F["sensitive"] + F["drop"], "model": "StandardScaler/OneHot + LogisticRegression",
               "threshold": t0, "target_tpr_val": target_tpr, "group_thresholds": thresholds,
               "test_accuracy": float((pred0 == y_te).mean()),
               "test_auc": float(roc_auc_score(y_te, p_te)),
               "proxy_sex_auc_all_features": float(auc_all), "proxy_sex_auc_relationship_marital": float(auc_rel),
               "top_coefficients": [[n, float(c)] for n, c in top],
               "groups": pd.concat(groups).to_dict("records"), "summary": summary}
        save_json(res, out)
    g = pd.DataFrame(res["groups"])
    s = pd.DataFrame(res["summary"])
    cols = ["attribute", "variant", "group", "n", "n_pos", "accuracy", "positive_rate", "tpr", "fpr", "low_confidence"]
    g[cols].to_csv(RES / "fairness_groups.csv", index=False)
    s.to_csv(RES / "fairness_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(g[cols].round(3).to_string(index=False))
        print(s.round(4).to_string(index=False))
    print({k: res[k] for k in ("test_accuracy", "test_auc", "proxy_sex_auc_all_features",
                               "proxy_sex_auc_relationship_marital", "group_thresholds")})

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, attr in zip(ax, ["sex", "race"]):
        d = g[g.attribute == attr]
        piv = d.pivot(index="group", columns="variant", values="tpr")
        piv.plot.bar(ax=a, rot=20)
        a.set_ylabel("TPR (recall of >50K)"); a.set_title(f"TPR by {attr}, test set"); a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fairness.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
