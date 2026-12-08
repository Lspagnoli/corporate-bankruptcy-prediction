"""Preprocessing and model classes shared by the notebooks.

They live in a module so that objects saved with joblib in one notebook can be
loaded in another.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import QuantileTransformer

ID_COL = "Index"
TARGET_COL = "Bankrupt?"

def _clean(X):
    """Strip the leading spaces from column names and drop the Index and target columns."""
    X = X.copy()
    X.columns = X.columns.str.strip()
    return X.drop(columns=[c for c in (ID_COL, TARGET_COL) if c in X.columns])

class FeatureReducer(BaseEstimator, TransformerMixin):
    """Reduce the 95 raw features to `n_features` features for clustering.

    Fitted on the training data only:
      1. Drop near-constant columns (one value in >= `max_dominant_share` of rows).
      2. Quantile-transform each column to a standard normal. Some raw columns have
         values around 1e9 next to values between 0 and 1, and this keeps them
         from dominating the distances.
      3. Rank features by mutual information with bankruptcy.
      4. Going down that ranking, drop exact duplicates and any feature with
         |r| > `corr_threshold` to one already kept.
      5. Keep the top `n_features`.
    """

    def __init__(self, n_features=50, corr_threshold=0.90, max_dominant_share=0.99,
                 random_state=42):
        self.n_features = n_features
        self.corr_threshold = corr_threshold
        self.max_dominant_share = max_dominant_share
        self.random_state = random_state

    def fit(self, X, y):
        X = _clean(X)

        dominant = X.apply(lambda c: c.value_counts(normalize=True).iloc[0])
        self.dropped_constant_ = dominant[dominant >= self.max_dominant_share].index.tolist()
        self.input_cols_ = [c for c in X.columns if c not in self.dropped_constant_]

        self.quantile_ = QuantileTransformer(
            output_distribution="normal", n_quantiles=1000, random_state=self.random_state
        ).fit(X[self.input_cols_])
        Z = pd.DataFrame(self.quantile_.transform(X[self.input_cols_]), columns=self.input_cols_)

        mutual_info = pd.Series(
            mutual_info_classif(Z, y, random_state=self.random_state), index=self.input_cols_
        )

        # Exact duplicate columns get slightly different MI scores. Keep the alphabetically
        # first one with the group's best score, and mark the rest as redundant (r = 1.0).
        kept_dup, dropped_dup = {}, {}
        for col in self.input_cols_:
            for rep in kept_dup:
                if X[col].equals(X[rep]):
                    kept_dup[rep].append(col)
                    break
            else:
                kept_dup[col] = [col]

        for group in kept_dup.values():
            if len(group) > 1:
                rep = min(group)
                mutual_info[rep] = mutual_info[group].max()
                for dup in group:
                    if dup != rep:
                        dropped_dup[dup] = rep

        self.mutual_info_ = mutual_info.drop(list(dropped_dup)).sort_values(ascending=False)

        corr = Z.corr().abs()
        kept, self.dropped_correlated_ = [], {d: (rep, 1.0) for d, rep in dropped_dup.items()}
        for col in self.mutual_info_.index:
            partner = next((k for k in kept if corr.loc[col, k] > self.corr_threshold), None)
            if partner is None:
                kept.append(col)
            else:
                self.dropped_correlated_[col] = (partner, round(corr.loc[col, partner], 3))

        self.features_ = kept[: self.n_features]
        self.dropped_low_info_ = kept[self.n_features:]
        return self

    def transform(self, X):
        X = _clean(X)
        Z = pd.DataFrame(self.quantile_.transform(X[self.input_cols_]),
                         columns=self.input_cols_, index=X.index)
        return Z[self.features_]

    def get_feature_names_out(self, input_features=None):
        return list(self.features_)

# Section 3.3 models, saved with joblib

class ClusterRouter:
    """Predicts a company's subgroup from its preprocessed features (the output of preprocessor.joblib)."""

    def __init__(self, features, model):
        self.features = list(features)
        self.model = model

    def predict(self, Z):
        return self.model.predict(Z[self.features])


class SubgroupModel:
    """One subgroup's features, fitted pipeline and threshold.

    `predict` takes raw company rows and returns 0/1 bankruptcy predictions.
    """

    def __init__(self, subgroup, features, pipeline, threshold):
        self.subgroup = subgroup
        self.features = list(features)
        self.pipeline = pipeline
        self.threshold = threshold

    @property
    def n_features(self):
        return len(self.features)

    def predict_proba(self, X_raw):
        return self.pipeline.predict_proba(_clean(X_raw)[self.features])[:, 1]

    def predict(self, X_raw):
        return (self.predict_proba(X_raw) >= self.threshold).astype(int)
