"""
Signal Model
============
ML pipeline implementing López de Prado's (2018) methodology:

1. Purged k-fold cross-validation (prevents information leakage)
2. Triple-barrier labeled targets (already done in pipeline)
3. Three model tiers: Logistic Regression → Random Forest → XGBoost
4. Honest evaluation: accuracy, precision, recall, Sharpe of signals

Key insight from López de Prado:
    "In finance, the hardest problem is not prediction. It's validation."
    Standard train/test splits leak information across time.
    Purged CV removes training samples that overlap with test windows.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")


# ── Purged K-Fold Cross-Validation (López de Prado, 2018) ────────────────────

class PurgedKFold:
    """
    Time-series cross-validation with purging.

    Standard k-fold shuffles data, which is wrong for time series
    because future information leaks into training.

    Purged k-fold:
    1. Splits data into sequential folds
    2. Removes ("purges") training samples whose forward
       horizon overlaps with the test window
    3. Optionally adds an embargo gap after each test window

    Reference: Advances in Financial Machine Learning, Ch. 7
    """

    def __init__(self, n_splits: int = 5, embargo: int = 5):
        self.n_splits = n_splits
        self.embargo  = embargo     # bars to drop after test window

    def split(self, X: pd.DataFrame):
        n = len(X)
        fold_size = n // self.n_splits

        for k in range(self.n_splits):
            test_start = k * fold_size
            test_end   = (k + 1) * fold_size if k < self.n_splits - 1 else n

            # Embargo: drop bars immediately after test window
            embargo_end = min(test_end + self.embargo, n)

            # Training: everything before test (excluding purge zone)
            # Purge: remove last `horizon` bars before test (they look forward into test)
            purge_start = max(0, test_start - 5)   # 5-bar forward horizon
            train_idx   = list(range(0, purge_start))

            # Also add bars after the embargo
            if embargo_end < n:
                train_idx += list(range(embargo_end, n))

            test_idx = list(range(test_start, test_end))

            if len(train_idx) == 0 or len(test_idx) == 0:
                continue

            yield train_idx, test_idx


# ── Feature selection ─────────────────────────────────────────────────────────

FEATURE_COLS = [
    # Fama-French factors
    "momentum_5d", "momentum_21d", "momentum_63d",
    "volatility_5d", "volatility_21d",
    "volume_ratio", "log_volume",

    # Shiller mean-reversion
    "z_score_20", "z_score_60",
    "mean_rev_signal",
    "rsi_14", "bb_position",

    # López de Prado
    "frac_diff_close", "frac_diff_vol",

    # Microstructure
    "bid_ask_proxy", "atr_ratio",
    "vol_imbalance",
    "macd_histogram",
]


# ── Signal Model ──────────────────────────────────────────────────────────────

class SignalModel:
    """
    Three-tier model hierarchy:
        Tier 1: Logistic Regression  — interpretable baseline
        Tier 2: Random Forest        — captures non-linearities
        Tier 3: XGBoost              — production model

    Interview talking point:
        "I start with logistic regression to establish a baseline
        I can fully explain, then upgrade to ensemble methods.
        A clean baseline with honest evaluation beats a black-box
        model with overclaimed accuracy."
    """

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type
        self.model      = None
        self.scaler     = StandardScaler()
        self.feature_cols = FEATURE_COLS
        self.cv_results   = {}
        self.is_fitted    = False

    def _build_model(self):
        if self.model_type == "logistic":
            return LogisticRegression(
                C=0.1, max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "xgboost":
            return xgb.XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
                verbosity=0,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _prepare(self, df: pd.DataFrame):
        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].copy()
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(X.median(), inplace=True)
        return X

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """
        Train with purged k-fold cross-validation.
        Returns CV metrics.
        """
        X = self._prepare(df)
        y = df["label"].values

        # Map labels: -1, 0, 1 → 0, 1, 2 for XGBoost multiclass
        label_map    = {-1: 0, 0: 1, 1: 2}
        inv_label_map = {0: -1, 1: 0, 2: 1}
        y_mapped = np.array([label_map[yi] for yi in y])

        pkf = PurgedKFold(n_splits=5, embargo=5)
        fold_accs = []
        all_preds = np.zeros(len(y), dtype=int)
        all_proba = np.zeros((len(y), 3))

        if verbose:
            print(f"\n  Training {self.model_type} with purged 5-fold CV...")

        for fold, (train_idx, test_idx) in enumerate(pkf.split(X)):
            X_train = X.iloc[train_idx].values
            y_train = y_mapped[train_idx]
            X_test  = X.iloc[test_idx].values
            y_test  = y_mapped[test_idx]

            # Scale
            scaler   = StandardScaler()
            X_train  = scaler.fit_transform(X_train)
            X_test   = scaler.transform(X_test)

            model = self._build_model()
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            acc   = accuracy_score(y_test, preds)
            fold_accs.append(acc)

            all_preds[test_idx] = preds
            if hasattr(model, "predict_proba"):
                all_proba[test_idx] = model.predict_proba(X_test)

            if verbose:
                print(f"    Fold {fold+1}: accuracy = {acc:.3f}")

        # Final model on all data
        X_all = self.scaler.fit_transform(X.values)
        self.model = self._build_model()
        self.model.fit(X_all, y_mapped)
        self.is_fitted = True

        # Map predictions back
        preds_original = np.array([inv_label_map[p] for p in all_preds])

        # Signal quality metrics
        signal_mask = preds_original != 0
        signal_returns = df["ret_fwd"].values[signal_mask]
        signal_preds   = preds_original[signal_mask]
        directed_returns = signal_returns * signal_preds

        sharpe = (directed_returns.mean() / (directed_returns.std() + 1e-9)
                  * np.sqrt(252)) if len(directed_returns) > 0 else 0

        self.cv_results = {
            "model_type":     self.model_type,
            "cv_accuracy":    float(np.mean(fold_accs)),
            "cv_std":         float(np.std(fold_accs)),
            "signal_sharpe":  float(sharpe),
            "n_signals":      int(signal_mask.sum()),
            "signal_rate":    float(signal_mask.mean()),
            "features_used":  [c for c in self.feature_cols if c in df.columns],
        }

        if verbose:
            self._print_results()

        return self.cv_results

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate signals: -1 (sell), 0 (hold), 1 (buy).
        Returns array of signals.
        """
        assert self.is_fitted, "Call train() first"
        X = self._prepare(df)
        X_scaled = self.scaler.transform(X.values)
        raw = self.model.predict(X_scaled)
        inv = {0: -1, 1: 0, 2: 1}
        return np.array([inv[r] for r in raw])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return class probabilities [P(sell), P(hold), P(buy)]."""
        assert self.is_fitted, "Call train() first"
        X = self._prepare(df)
        X_scaled = self.scaler.transform(X.values)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_scaled)
        return None

    def _print_results(self):
        r = self.cv_results
        print(f"\n  ╔══════════════════════════════════════╗")
        print(f"  ║  SIGNAL MODEL — {r['model_type'].upper():>10}           ║")
        print(f"  ╠══════════════════════════════════════╣")
        print(f"  ║  CV Accuracy    : {r['cv_accuracy']:.3f} ± {r['cv_std']:.3f}      ║")
        print(f"  ║  Signal Sharpe  : {r['signal_sharpe']:>6.3f}              ║")
        print(f"  ║  Signal Rate    : {r['signal_rate']:.1%}              ║")
        print(f"  ║  N Signals      : {r['n_signals']:>5}                ║")
        print(f"  ║  Features       : {len(r['features_used']):>5}                ║")
        print(f"  ╚══════════════════════════════════════╝")

    def feature_importance(self) -> pd.Series:
        """Return feature importances (tree models only)."""
        assert self.is_fitted
        available = [c for c in self.feature_cols]
        if hasattr(self.model, "feature_importances_"):
            return pd.Series(
                self.model.feature_importances_,
                index=available[:len(self.model.feature_importances_)]
            ).sort_values(ascending=False)
        return pd.Series(dtype=float)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from data.pipeline import DataPipeline

    dp  = DataPipeline(["AAPL"])
    df  = dp.fetch_and_engineer("AAPL", period="2y")

    print("\n── Tier 1: Logistic Regression ──")
    m1 = SignalModel("logistic")
    m1.train(df)

    print("\n── Tier 2: Random Forest ──")
    m2 = SignalModel("random_forest")
    m2.train(df)

    print("\n── Tier 3: XGBoost ──")
    m3 = SignalModel("xgboost")
    r  = m3.train(df)

    print("\nTop features (XGBoost):")
    fi = m3.feature_importance()
    for feat, imp in fi.head(8).items():
        bar = "█" * int(imp * 200)
        print(f"  {feat:25s} {imp:.4f}  {bar}")
