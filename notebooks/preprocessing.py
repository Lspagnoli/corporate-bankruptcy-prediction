"""Shared preprocessing for the bankruptcy-prediction project (Section 3.1).

Kept in its own module so the fitted object can be saved with joblib in the
training notebook and loaded in the generalization notebook (joblib needs the
class definition to be importable when it unpickles the object).
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import QuantileTransformer

ID_COL = "Index"
TARGET_COL = "Bankrupt?"


class FeatureReducer(BaseEstimator, TransformerMixin):
    """Reduce the 95 raw features to `n_features` clustering-ready features.

    Steps (all learned from the training data only):
      1. Drop near-constant columns (one value covers >= `max_dominant_share` of rows).
         Also find columns that are exact copies of each other (the raw data has two
         such pairs, e.g. "Current Liability to Equity" == "Current Liabilities/Equity").
      2. Quantile-transform every remaining column to a standard normal.
         Several raw columns contain placeholder-like values around 1e9-1e10 next
         to values in [0, 1]; a rank-based transform neutralises them and puts
         every feature on the same scale, which distance-based clustering needs.
      3. Rank features by mutual information with the target.
      4. Walk that ranking and drop any feature whose |correlation| with an
         already-kept feature exceeds `corr_threshold` (keeps the more informative
         member of each redundant pair).
      5. Keep the top `n_features` survivors.
    """

    def __init__(self, n_features=50, corr_threshold=0.90, max_dominant_share=0.99,
                 random_state=42):
        self.n_features = n_features
        self.corr_threshold = corr_threshold
        self.max_dominant_share = max_dominant_share
        self.random_state = random_state

    @staticmethod
    def _clean(X):
        X = X.copy()
        X.columns = X.columns.str.strip()
        return X.drop(columns=[c for c in (ID_COL, TARGET_COL) if c in X.columns])

    def fit(self, X, y):
        X = self._clean(X)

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

        # Exact duplicates get different MI scores from the estimator's random noise.
        # Keep the alphabetically first name of each duplicate group, give it the
        # group's best score (so its rank is unchanged), and record the others as
        # redundant with r = 1.0. MI is still computed on every column above so the
        # noise, and therefore every other feature's score, is unaffected.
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
        X = self._clean(X)
        Z = pd.DataFrame(self.quantile_.transform(X[self.input_cols_]),
                         columns=self.input_cols_, index=X.index)
        return Z[self.features_]

    def get_feature_names_out(self, input_features=None):
        return list(self.features_)

# Section 3.3 objects (saved with joblib, loaded in the generalization notebook)
def _strip(X):
    X = X.copy()
    X.columns = X.columns.str.strip()
    return X


class ClusterRouter:
    """§3.3.1: predicts a company's subgroup ID from the preprocessed features.

    Expects the output of the fitted FeatureReducer (``preprocessor.joblib``).
    """

    def __init__(self, features, model):
        self.features = list(features)
        self.model = model

    def predict(self, Z):
        return self.model.predict(Z[self.features])


class SubgroupModel:
    """§3.3.2: one subgroup's preprocessing + fitted stacking model in a single object.

    ``predict`` takes the *original* (raw) company rows, selects this subgroup's
    features, applies the subgroup's own scaling, and thresholds the stacking
    model's bankruptcy probability.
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
        return self.pipeline.predict_proba(_strip(X_raw)[self.features])[:, 1]

    def predict(self, X_raw):
        return (self.predict_proba(X_raw) >= self.threshold).astype(int)
