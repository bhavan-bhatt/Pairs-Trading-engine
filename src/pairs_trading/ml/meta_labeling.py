"""Triple-barrier meta-labeling (López de Prado)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def triple_barrier_labels(
    prices: pd.Series,
    events: pd.DatetimeIndex,
    pt_sl: tuple[float, float] = (2.0, 2.0),
    max_holding_days: int = 20,
) -> pd.DataFrame:
    """
    López de Prado's Triple-Barrier Method.
    Label = +1 if upper hit first, -1 if lower, 0 if time runs out.
    """
    records = []
    vol = prices.pct_change().rolling(21).std().bfill()

    for event_date in events:
        if event_date not in prices.index:
            continue
        idx_loc = prices.index.get_loc(event_date)
        sigma = float(vol.loc[event_date])
        if sigma <= 0 or np.isnan(sigma):
            sigma = float(prices.pct_change().std())
        entry = float(prices.loc[event_date])
        upper = entry * (1 + pt_sl[0] * sigma)
        lower = entry * (1 - pt_sl[1] * sigma)

        label = 0
        exit_date = event_date
        exit_price = entry

        for j in range(1, max_holding_days + 1):
            if idx_loc + j >= len(prices):
                break
            d = prices.index[idx_loc + j]
            px = float(prices.iloc[idx_loc + j])
            if px >= upper:
                label = 1
                exit_date = d
                exit_price = px
                break
            if px <= lower:
                label = -1
                exit_date = d
                exit_price = px
                break
            exit_date = d
            exit_price = px

        ret = (exit_price - entry) / entry
        records.append(
            {
                "event_date": event_date,
                "exit_date": exit_date,
                "label": label,
                "return": ret,
            }
        )

    return pd.DataFrame(records)


def build_meta_features(
    spread: pd.Series,
    z: pd.Series,
    half_life: float,
    regime_probs: pd.DataFrame,
    market_features: pd.DataFrame,
) -> pd.DataFrame:
    """Per-event feature vector for meta-labeling."""
    df = pd.DataFrame(index=spread.index)
    df["z"] = z
    df["z_slope_5d"] = z.diff(5)
    df["spread_vol_21d"] = spread.rolling(21).std()
    df["half_life"] = half_life
    df = df.join(regime_probs, how="left")
    df = df.join(market_features, how="left", rsuffix="_mkt")
    df["day_of_week"] = df.index.dayofweek
    return df.dropna(how="any")


class MetaLabeler:
    """
    Binary classifier on meta_features → will this signal work?
    Uses purged train/test split via embargo.
    """

    def __init__(
        self,
        model_type: str = "random_forest",
        purge_days: int = 20,
        embargo_days: int = 5,
        probability_threshold: float = 0.5,
        seed: int = 42,
    ):
        self.model_type = model_type
        self.purge_days = purge_days
        self.embargo_days = embargo_days
        self.probability_threshold = probability_threshold
        self.seed = seed
        self._model = None
        self._feature_cols: list[str] = []
        self._importance: Optional[pd.DataFrame] = None

    def _make_model(self):
        if self.model_type == "lightgbm" and lgb is not None:
            return lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                random_state=self.seed,
                verbose=-1,
            )
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=self.seed,
            class_weight="balanced",
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weights: Optional[pd.Series] = None,
    ) -> None:
        clean = X.dropna()
        y_aligned = y.loc[clean.index].astype(int)
        # Binary: label > 0 means signal worked
        y_bin = (y_aligned > 0).astype(int)
        self._feature_cols = list(clean.columns)
        weights = sample_weights.loc[clean.index].values if sample_weights is not None else None
        self._model = self._make_model()
        self._model.fit(clean.values, y_bin.values, sample_weight=weights)

        perm = permutation_importance(
            self._model, clean.values, y_bin.values, n_repeats=5, random_state=self.seed
        )
        self._importance = pd.DataFrame(
            {"feature": self._feature_cols, "importance": perm.importances_mean}
        ).sort_values("importance", ascending=False)

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        if self._model is None:
            raise RuntimeError("Call fit() first")
        clean = X[self._feature_cols].dropna()
        if hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(clean.values)[:, 1]
        else:
            probs = self._model.predict(clean.values)
        return pd.Series(probs, index=clean.index, name="meta_prob")

    def filter_signals(self, X: pd.DataFrame) -> pd.Series:
        """Return boolean mask: take trade if meta_prob > threshold."""
        probs = self.predict_proba(X)
        return probs > self.probability_threshold

    def feature_importance(self) -> pd.DataFrame:
        if self._importance is None:
            return pd.DataFrame(columns=["feature", "importance"])
        return self._importance.copy()

    def purged_cv_split(
        self,
        event_dates: pd.DatetimeIndex,
        n_splits: int = 5,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Purged K-fold with embargo for overlapping labels."""
        dates = np.array(sorted(event_dates))
        n = len(dates)
        fold_size = n // n_splits
        splits = []
        for i in range(n_splits):
            test_start = i * fold_size
            test_end = n if i == n_splits - 1 else (i + 1) * fold_size
            test_idx = np.arange(test_start, test_end)
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_idx] = False
            # Purge + embargo around test fold
            t0, t1 = dates[test_start], dates[test_end - 1]
            purge = pd.Timedelta(days=self.purge_days + self.embargo_days)
            for j, d in enumerate(dates):
                if t0 - purge <= d <= t1 + purge:
                    train_mask[j] = False
            train_idx = np.where(train_mask)[0]
            splits.append((train_idx, test_idx))
        return splits
