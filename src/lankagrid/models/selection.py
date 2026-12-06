"""Feature selection by a filter, embedded and stability funnel.

Every statistic is computed on the training rows of one fold only, so the validation years used to compare
models never influence which features are kept. Embedded importance is measured on the last year of each
fold's training rows (an inner holdout), not on the fold's validation year.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.outliers_influence import variance_inflation_factor

from lankagrid.models.preprocess import linear_preprocessor


@dataclass(frozen=True)
class SelectionConfig:
    """Thresholds of the selection funnel, fixed before the funnel is run."""

    near_constant_share: float = 0.99   # most frequent value on more than this share of rows
    max_missing_share: float = 0.20     # missing on more than this share, unless missing by design
    redundancy_rho: float = 0.95        # absolute Spearman correlation treated as duplicate information
    vif_limit: float = 10.0             # reported, resolved through the redundancy rule
    psi_limit: float = 0.25             # population stability index above this is a significant shift
    psi_bins: int = 10
    holdout_days: int = 365             # inner holdout for permutation importance
    permutation_repeats: int = 10
    min_fold_share: float = 0.8         # selected in at least this share of folds (4 of 5)


def quality_screen(X: pd.DataFrame, cfg: SelectionConfig, missing_by_design: tuple[str, ...] = ()) -> pd.DataFrame:
    """Missing share, share of the most frequent value and the resulting quality flags for each feature."""
    rows = {}
    for name in X.columns:
        column = X[name]
        present = column.dropna()
        dominant = present.value_counts(normalize=True).iloc[0] if len(present) else 1.0
        rows[name] = {"missing share": column.isna().mean(), "most frequent value share": dominant,
                      "distinct values": present.nunique()}
    table = pd.DataFrame(rows).T
    table["near constant"] = table["most frequent value share"] > cfg.near_constant_share
    table["too many missing"] = (table["missing share"] > cfg.max_missing_share) & ~table.index.isin(missing_by_design)
    return table


def population_stability(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index of the present values of current against reference.

    Numeric features are cut at the deciles of the reference. Features with few distinct values and
    categories are compared value by value. Missing values are left out, because missingness is covered by
    the quality screen and would otherwise turn data gaps into apparent drift.
    """
    eps = 1e-4
    reference, current = reference.dropna(), current.dropna()
    if reference.empty or current.empty:
        return float("nan")
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > 12:
        edges = np.unique(np.quantile(reference.to_numpy(dtype=float), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    p = reference.astype(str).value_counts(normalize=True)
    q = current.astype(str).value_counts(normalize=True)
    levels = p.index.union(q.index)
    p, q = p.reindex(levels, fill_value=0) + eps, q.reindex(levels, fill_value=0) + eps
    return float(((q - p) * np.log(q / p)).sum())


def drift_screen(X: pd.DataFrame, cfg: SelectionConfig) -> pd.Series:
    """PSI of each feature in the last holdout_days of the rows against all earlier rows."""
    cut = X.index.max() - pd.Timedelta(days=cfg.holdout_days)
    early, late = X[X.index <= cut], X[X.index > cut]
    return pd.Series({c: population_stability(early[c], late[c], cfg.psi_bins) for c in X.columns}, name="PSI")


def spearman_pairs(X: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Pairs of numeric features whose absolute Spearman correlation exceeds the threshold."""
    corr = X.corr(method="spearman").abs()
    names = list(corr.columns)
    rows = [(a, b, corr.loc[a, b]) for i, a in enumerate(names) for b in names[i + 1:] if corr.loc[a, b] > threshold]
    return pd.DataFrame(rows, columns=["feature a", "feature b", "abs Spearman"])


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each numeric feature, after median imputation and standardisation."""
    filled = X.fillna(X.median())
    filled = filled.loc[:, filled.std() > 0]
    z = ((filled - filled.mean()) / filled.std()).to_numpy()
    z = np.column_stack([np.ones(len(z)), z])
    return pd.Series([variance_inflation_factor(z, i + 1) for i in range(filled.shape[1])], index=filled.columns,
                     name="VIF")


def mutual_information(X: pd.DataFrame, z: pd.Series, seed: int) -> pd.Series:
    """Mutual information with the target. Categories and flags are treated as discrete."""
    encoded = X.copy()
    discrete = []
    for name in X.columns:
        column = X[name]
        if isinstance(column.dtype, pd.CategoricalDtype):
            encoded[name] = column.cat.codes
        is_discrete = isinstance(column.dtype, pd.CategoricalDtype) or column.dropna().nunique() <= 12
        discrete.append(is_discrete)
        if is_discrete:
            encoded[name] = encoded[name].fillna(-1)
    encoded = encoded.fillna(encoded.median())
    scores = mutual_info_regression(encoded.to_numpy(dtype=float), z.to_numpy(), discrete_features=np.array(discrete),
                                    random_state=seed)
    return pd.Series(scores, index=X.columns, name="mutual information")


def source_feature(output_name: str, features: list[str]) -> str:
    """The input feature an encoded column comes from (one hot, missing indicator or the feature itself)."""
    name = output_name.removeprefix("missingindicator_")
    matches = [f for f in features if name == f or name.startswith(f + "_")]
    if not matches:
        raise ValueError(f"cannot map {output_name!r} to a feature")
    return max(matches, key=len)


def lasso_selected(X: pd.DataFrame, z: pd.Series, seed: int) -> pd.Series:
    """Largest absolute standardised Lasso coefficient per feature (0 when the Lasso drops it).

    The penalty path is scored by five time ordered splits of the training rows, and the penalty is set by
    the one standard error rule: the largest penalty whose error is within one standard error of the best.
    """
    prep = linear_preprocessor(X)
    design = prep.fit_transform(X)
    search = LassoCV(cv=TimeSeriesSplit(n_splits=5), random_state=seed, max_iter=20000).fit(design, z)
    errors = search.mse_path_.mean(axis=1)
    se = search.mse_path_.std(axis=1, ddof=1) / np.sqrt(search.mse_path_.shape[1])
    best = int(np.argmin(errors))
    alpha = search.alphas_[errors <= errors[best] + se[best]].max()
    final = Lasso(alpha=alpha, max_iter=20000).fit(design, z)
    names = prep.get_feature_names_out()
    coef = pd.Series(np.abs(final.coef_), index=[source_feature(n, list(X.columns)) for n in names])
    return coef.groupby(level=0).max().reindex(X.columns, fill_value=0.0).rename("abs Lasso coefficient")


def permutation_scores(X: pd.DataFrame, z: pd.Series, cfg: SelectionConfig, seed: int) -> pd.DataFrame:
    """Permutation importance of a gradient boosting reference model on the last holdout_days of the rows.

    Importance is the increase in mean absolute error of the ratio target when a feature is shuffled.
    A feature is significant when its mean importance exceeds two standard errors of the repeats.
    """
    cut = X.index.max() - pd.Timedelta(days=cfg.holdout_days)
    fit_rows, hold_rows = X.index <= cut, X.index > cut
    if fit_rows.sum() < cfg.holdout_days or hold_rows.sum() < 30:
        raise ValueError("not enough rows for the inner holdout")
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                          categorical_features="from_dtype", random_state=seed)
    model.fit(X[fit_rows], z[fit_rows])
    result = permutation_importance(model, X[hold_rows], z[hold_rows], scoring="neg_mean_absolute_error",
                                    n_repeats=cfg.permutation_repeats, random_state=seed)
    se = result.importances_std / np.sqrt(cfg.permutation_repeats)
    return pd.DataFrame({"permutation importance": result.importances_mean, "standard error": se,
                         "significant": result.importances_mean - 2 * se > 0}, index=X.columns)


def fold_selection(X: pd.DataFrame, z: pd.Series, cfg: SelectionConfig, seed: int) -> pd.DataFrame:
    """Embedded selection on one fold's training rows: Lasso and permutation importance."""
    keep = z.notna().to_numpy()
    X, z = X[keep], z[keep]
    lasso = lasso_selected(X, z, seed)
    perm = permutation_scores(X, z, cfg, seed)
    return pd.concat([lasso, perm], axis=1).assign(
        **{"selected by Lasso": lambda d: d["abs Lasso coefficient"] > 0,
           "selected": lambda d: (d["abs Lasso coefficient"] > 0) | d["significant"]})


def stability(selections: dict[int, pd.DataFrame], cfg: SelectionConfig) -> pd.DataFrame:
    """Share of folds in which each feature is selected by each method, and whether it meets the rule."""
    table = pd.DataFrame({
        "Lasso share": pd.concat({k: v["selected by Lasso"] for k, v in selections.items()}, axis=1).mean(axis=1),
        "permutation share": pd.concat({k: v["significant"] for k, v in selections.items()}, axis=1).mean(axis=1),
        "selected share": pd.concat({k: v["selected"] for k, v in selections.items()}, axis=1).mean(axis=1),
    })
    table["stable"] = table["selected share"] >= cfg.min_fold_share - 1e-9
    return table


def resolve_redundancy(pairs: pd.DataFrame, relevance: pd.Series) -> dict[str, str]:
    """For each redundant pair, drop the feature with the lower relevance. Returns dropped -> kept."""
    dropped: dict[str, str] = {}
    for a, b in pairs[["feature a", "feature b"]].itertuples(index=False):
        if a in dropped or b in dropped:
            continue
        keep, drop = (a, b) if relevance.get(a, 0) >= relevance.get(b, 0) else (b, a)
        dropped[drop] = keep
    return dropped


# Components that only make sense together: a sine without its cosine fixes the phase of the yearly cycle.
FEATURE_UNITS = (("doy_sin", "doy_cos"), ("doy_sin2", "doy_cos2"))


def redundancy_counts(pairs_by_fold: dict[int, pd.DataFrame]) -> pd.Series:
    """Number of folds in which each pair of features is redundant."""
    frames = [p[["feature a", "feature b"]] for p in pairs_by_fold.values() if not p.empty]
    if not frames:
        return pd.Series(dtype=int, name="folds")
    return pd.concat(frames).value_counts().rename("folds")


def decision_table(quality: pd.DataFrame, psi: pd.DataFrame, pair_folds: pd.Series, relevance: pd.Series,
                   stable: pd.DataFrame, n_folds: int, cfg: SelectionConfig,
                   units: tuple[tuple[str, ...], ...] = FEATURE_UNITS) -> pd.DataFrame:
    """Apply the funnel rules in order and record the first rule that removes each feature.

    1. Quality: too many missing values (outside features that are missing by design). Near constant
       features and the VIF are reported by the caller, not used here: a rare event flag is not a defect.
    2. Drift: PSI above cfg.psi_limit in at least cfg.min_fold_share of the folds.
    3. Stability: selected by an embedded method in fewer than cfg.min_fold_share of the folds. A component
       of a unit that fails only this rule is kept when another component of the unit passes.
    4. Redundancy: among the features still kept, in a pair redundant in at least cfg.min_fold_share of the
       folds, the one with lower relevance is removed. Pairs are taken in a fixed order (most folds first,
       then by name), so the result does not depend on the input order.
    5. Units: a unit is removed as a whole when one of its components is removed by rule 1, 2 or 4.
    """
    needed = cfg.min_fold_share * n_folds - 1e-9
    table = pd.DataFrame(index=quality.index)
    table["missing share"] = quality["missing share"]
    table["folds with PSI above limit"] = (psi > cfg.psi_limit).sum(axis=1).reindex(table.index, fill_value=0)
    table["mutual information"] = relevance.reindex(table.index)
    table["selected share"] = stable["selected share"].reindex(table.index, fill_value=0.0)
    table["note"] = ""
    reason = pd.Series("", index=table.index)
    reason[quality["too many missing"].astype(bool)] = "quality: too many missing values"
    reason[(reason == "") & (table["folds with PSI above limit"] >= needed)] = "drift: distribution shifts over time"
    reason[(reason == "") & (table["selected share"] < cfg.min_fold_share - 1e-9)] = "not stable: selected in too few folds"
    for unit in units:
        present = [f for f in unit if f in reason.index]
        if any(reason[f] == "" for f in present):
            for f in present:
                if reason[f].startswith("not stable"):
                    reason[f] = ""
                    table.loc[f, "note"] = "kept with its pair"
    ordered = sorted(pair_folds.items(), key=lambda item: (-item[1], item[0]))
    for (a, b), folds in ordered:
        if folds < needed or reason.get(a, "x") or reason.get(b, "x"):
            continue
        drop, keep = (b, a) if relevance.get(a, 0) >= relevance.get(b, 0) else (a, b)
        reason[drop] = f"redundant with {keep}"
    for unit in units:
        present = [f for f in unit if f in reason.index]
        removed = [f for f in present if reason[f] and not reason[f].startswith("not stable")]
        if removed:
            for f in present:
                if reason[f] == "":
                    reason[f] = f"removed with its pair {removed[0]}"
    table["decision"] = np.where(reason == "", "keep", "drop")
    table["reason"] = reason
    return table


def backward_group_elimination(columns: list[str], groups: dict[str, list[str]],
                               score: Callable[[list[str]], dict[str, pd.Series]],
                               min_folds: int, min_gain: float = 0.0) -> tuple[list[str], pd.DataFrame]:
    """Wrapper confirmation of a feature set by backward elimination of feature groups.

    score(columns) returns, for each reference model, the validation MAE of every fold. A group is a
    candidate for removal only when removing it lowers the MAE of every reference model in at least
    min_folds folds and lowers their mean MAE, summed over the models, by more than min_gain (GWh).
    A group whose removal would leave no feature is never removed. Among the candidates the group with the largest mean improvement, summed over the
    models, is removed, and the search repeats until no group qualifies.
    Returns the final columns and one row per group tested in each round.
    """
    current = list(columns)
    rows = []
    for round_number in range(1, len(groups) + 1):
        base = score(current)
        best_group, best_gain = None, 0.0
        for group, members in groups.items():
            remaining = [c for c in current if c not in members]
            if not set(members) & set(current) or not remaining:
                continue
            trial = score(remaining)
            changes = {model: trial[model] - base[model] for model in base}
            gain = sum(change.mean() for change in changes.values())
            qualifies = all(int((change < 0).sum()) >= min_folds for change in changes.values()) and gain < -min_gain
            rows.append({"round": round_number, "group": group, "qualifies": qualifies,
                         **{f"{model} mean MAE change": change.mean() for model, change in changes.items()},
                         **{f"{model} folds improved": int((change < 0).sum()) for model, change in changes.items()}})
            if qualifies and gain < best_gain:
                best_group, best_gain = group, gain
        if best_group is None:
            break
        current = [c for c in current if c not in groups[best_group]]
    return current, pd.DataFrame(rows)
