"""Shared helpers for the Section 3.3.2 subgroup notebooks.

Every member uses these so that Table 3 rows, confusion tables, and saved models
are produced the same way for every subgroup. Run from `notebooks/`.

Typical use (see TEMPLATE_Subgroup.ipynb):
    X, y = load_subgroup(SUBGROUP)
    rank_features(X, y)
    report, oof = cv_report(pipeline, X, y, FEATURES)
    threshold_options(oof, y)
    cv_report(pipeline, X, y, FEATURES, threshold)[0]
    pipeline.fit(X[FEATURES], y)
    model = SubgroupModel(SUBGROUP, FEATURES, pipeline, threshold)
    table3_row(model, "First Last")
    confusion_tables(model)
    test_flag_count(model)
    save_and_verify(model)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from preprocessing import ID_COL, TARGET_COL, SubgroupModel

DATA_DIR = Path("../data")
MODEL_DIR = Path("../models")
SEED = 42
TEST_FLAG_LIMIT = 202   # spec: flags must be < 20% of the 1012 test companies, so at most 202

# Data

def load_subgroup(k):
    """Original train rows of subgroup `k`: features X (raw values) and target y (0/1)."""
    df = pd.read_csv(DATA_DIR / "subgroups" / f"subgroup_{k}.csv")
    df.columns = df.columns.str.strip()
    y = df[TARGET_COL].to_numpy()
    X = df.drop(columns=[ID_COL, TARGET_COL])
    return X, y

def rank_features(X, y, random_state=SEED):
    """Rank raw features by mutual information with bankruptcy *within this subgroup*.
    Columns with a single value in this subgroup, or that are exact copies of
    another column are dropped (keeps first alphabetically).
    """
    keep, seen = [], {}
    for col in sorted(X.columns):
        if X[col].nunique() <= 1:
            continue

        key = tuple(X[col].to_numpy())
        if key not in seen:
            seen[key] = col
            keep.append(col)

    Xk = X[keep]
    mi = mutual_info_classif(Xk, y, random_state=random_state)
    out = pd.DataFrame({
        "mutual_info": mi,
        "median (healthy)": Xk[y == 0].median().to_numpy(),
        "median (bankrupt)": Xk[y == 1].median().to_numpy(),
    }, index=Xk.columns).sort_values("mutual_info", ascending=False)
    out.index.name = "feature"
    return out

# Cross-validation

def make_cv(y, n_splits=5, random_state=SEED):
    """Stratified K-fold with at most one fold per bankrupt company.
    Use this for the StackingClassifier's `cv` too; with only 2 or 3 bankrupt
    companies, 5 folds would leave some training folds with none.
    """
    n_pos = int(np.sum(y == 1))
    if n_pos < 2:
        raise ValueError(f"Need at least 2 bankrupt companies for cross-validation, found {n_pos}.")

    return StratifiedKFold(n_splits=min(n_splits, n_pos), shuffle=True, random_state=random_state)

def _counts(y, pred):
    tt = int(np.sum((y == 1) & (pred == 1)))
    tf = int(np.sum((y == 1) & (pred == 0)))
    ft = int(np.sum((y == 0) & (pred == 1)))
    ff = int(np.sum((y == 0) & (pred == 0)))
    return {"FF": ff, "FT": ft, "TF": tf, "TT": tt,
            "acc (Eq. 1)": round(tt / (tt + tf), 4) if tt + tf else float("nan"),
            "healthy flagged %": round(100 * ft / (ft + ff), 2) if ft + ff else float("nan")}

def cv_report(pipeline, X, y, features, threshold=0.5, n_splits=5, random_state=SEED):
    """Estimates model performance on companies it hasn't seen.
    Every prediction comes from a model that didn't train on that company.
    Returns `(report, proba)`: a one-row table of counts at `threshold`, and each
    company's out-of-fold bankruptcy probability.
    If cross-validation isn't possible, `report` holds a note and `proba` is None.
    """
    cv = make_cv(y, n_splits, random_state)
    try:
        proba = cross_val_predict(clone(pipeline), X[features], y, cv=cv, method="predict_proba")[:, 1]
    except ValueError as e:
        # Typically caused by a training fold with no bankrupt company (only 2-3 in the subgroup)
        return pd.DataFrame([{"note": f"cross-validation not possible for this subgroup: {e}"}]), None

    row = {"folds": cv.get_n_splits(), "threshold": threshold, **_counts(y, (proba >= threshold).astype(int))}
    return pd.DataFrame([row], index=["out-of-fold"]), proba

def threshold_options(proba, y):
    """For each threshold that changes how many bankrupt companies are caught, return TT and false positives.
    `proba` should be the out-of-fold probabilities from `cv_report`.
    Pick the threshold that catches what you need while flagging the fewest healthy companies.
    """
    rows = []
    for t in np.unique(proba[y == 1])[::-1]:
        pred = (proba >= t).astype(int)
        c = _counts(y, pred)
        rows.append({"threshold": float(t), "TT": c["TT"], "TF": c["TF"], "FT (healthy flagged)": c["FT"],
                     "acc (Eq. 1)": c["acc (Eq. 1)"]})
    return pd.DataFrame(rows)

# Reporting on the full subgroup

def _stack_and_inputs(model, X):
    """Return the fitted StackingClassifier and the inputs its base models see."""
    pipe = model.pipeline
    Xf = X[model.features]

    if isinstance(pipe, Pipeline):
        stack = pipe[-1]
        Xt = pipe[:-1].transform(Xf) if len(pipe) > 1 else Xf
    else:
        stack, Xt = pipe, Xf

    if not isinstance(stack, StackingClassifier):
        raise TypeError("The model's last step must be a StackingClassifier.")

    return stack, Xt

def table3_row(model, student_name):
    """This subgroup's Table 3 row, computed on its full original train data."""
    X, y = load_subgroup(model.subgroup)
    c = _counts(y, model.predict(X))
    return pd.DataFrame([{
        "Subgroup ID": model.subgroup,
        "Name of Student": student_name,
        "Number of Companies": len(y),
        "Number of Bankrupt": int(y.sum()),
        "Stacking model TT": c["TT"],
        "Stacking model TF": c["TF"],
        "Nfeatures": model.n_features,
    }]).set_index("Subgroup ID")

def confusion_tables(model):
    """Confusion counts for each base model and the meta-model on the full subgroup data."""
    X, y = load_subgroup(model.subgroup)
    stack, Xt = _stack_and_inputs(model, X)
    rows = {f"base: {name}": _counts(y, np.asarray(est.predict(Xt)).astype(int))
            for name, est in stack.named_estimators_.items()}
    rows[f"meta: stacking model (threshold {model.threshold:g})"] = _counts(y, model.predict(X))
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"Subgroup {model.subgroup}"
    return out

# Team checks

def test_flag_count(model):
    """How many test companies are routed to this subgroup, and how many this model flags.
    Uses only test features, without labels. All subgroups together may flag at most 202 test companies.
    """
    test = pd.read_csv(DATA_DIR / "raw" / "test_data.csv")
    test.columns = test.columns.str.strip()
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    router = joblib.load(MODEL_DIR / "cluster_router.joblib")
    routed = router.predict(preprocessor.transform(test)) == model.subgroup
    flagged = int(model.predict(test[routed]).sum()) if routed.any() else 0
    return pd.DataFrame([{"test companies routed here": int(routed.sum()),
                          "flagged bankrupt": flagged,
                          "share of team limit": f"{flagged} / {TEST_FLAG_LIMIT}"}],
                        index=[f"Subgroup {model.subgroup}"])

def save_and_verify(model):
    """Save to ../models/subgroup_<k>.joblib, reload it, and check it predicts identically."""
    path = MODEL_DIR / f"subgroup_{model.subgroup}.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    X, _ = load_subgroup(model.subgroup)

    if not np.array_equal(reloaded.predict(X), model.predict(X)):
        raise AssertionError("Reloaded model predicts differently from the one in memory.")

    if not isinstance(reloaded, SubgroupModel):
        raise TypeError("Saved object is not a SubgroupModel.")

    return path
