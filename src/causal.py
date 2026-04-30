import pandas as pd
from pathlib import Path

from econml.dml import CausalForestDML

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def stratified_cate(
    df: pd.DataFrame,
    group_col: str,
    treatment_col: str = "is_weekend",
    outcome_col: str = "duration_min",
    min_group_size: int = 500,
    min_treat_control: int = 50,
) -> pd.DataFrame:

    rows = []

    for level, g in df.groupby(group_col):
        if len(g) < min_group_size:
            continue

        treated = g[g[treatment_col] == 1][outcome_col]
        control = g[g[treatment_col] == 0][outcome_col]

        if len(treated) < min_treat_control or len(control) < min_treat_control:
            continue

        effect = treated.mean() - control.mean()

        rows.append({
            group_col: level,
            "n_rows": len(g),
            "treated_mean": treated.mean(),
            "control_mean": control.mean(),
            "cate_minutes": effect,
        })

    df_out = pd.DataFrame(rows)

    # Formatting
    df_out = df_out[
        [group_col, "n_rows", "treated_mean", "control_mean", "cate_minutes"]
    ]

    return df_out.round(3).sort_values("cate_minutes", ascending=False).reset_index(drop=True)

def _prepare_forest_data(
    df: pd.DataFrame,
    outcome_col: str = "duration_min",
    treat_col: str = "is_weekend",
    feature_cols: list[str] | None = None,
):
    """
    Prepare data for CausalForestDML:
    - y: outcome
    - T: binary treatment
    - X: covariates used for heterogeneity & confounding
    - preprocessor: ColumnTransformer that encodes categoricals
    """

    if feature_cols is None:
        # Same idea as before: controls + heterogeneity drivers
        feature_cols = ["hour", "season", "user_type", "model"]

    df = df.copy()

    y = df[outcome_col].to_numpy()
    T = df[treat_col].to_numpy().astype(int)

    X = df[feature_cols].copy()

    num_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(X[col])]
    cat_cols = [col for col in feature_cols if col not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    X_enc = preprocessor.fit_transform(X)

    return X_enc, y, T, preprocessor, feature_cols

def fit_causal_forest_weekend(
    df: pd.DataFrame,
    outcome_col: str = "duration_min",
    treat_col: str = "is_weekend",
    feature_cols: list[str] | None = None,
    random_state: int = 42,
):
    """
    Fit a CausalForestDML to estimate the effect of weekend (vs weekday)
    on trip duration, allowing the effect to vary by user_type, season, etc.

    Returns
    -------
    df_out : DataFrame
        Copy of df with an extra column 'cate_minutes_forest'.
    est : CausalForestDML
        Fitted causal forest estimator.
    preprocessor : ColumnTransformer
        Fitted encoder for the features (so you can reuse it if needed).
    """

    X_enc, y, T, preprocessor, feature_cols = _prepare_forest_data(
        df,
        outcome_col=outcome_col,
        treat_col=treat_col,
        feature_cols=feature_cols,
    )

    # Nuisance models for E[Y|X,T] and P[T|X]
    model_y = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=random_state,
    )

    model_t = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=random_state,
    )

    est = CausalForestDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=True,
        n_estimators=1000,
        min_samples_leaf=20,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1,
    )

    est.fit(
        Y=y,
        T=T,
        X=X_enc,
        W=None,          # no separate controls; everything is in X
    )

    # Individual CATE estimates (in minutes of duration)
    tau_hat = est.effect(X_enc)

    df_out = df.copy()
    df_out["cate_minutes_forest"] = tau_hat

    return df_out, est, preprocessor

