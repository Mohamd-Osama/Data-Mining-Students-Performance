import re
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    label_binarize,
)

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

MAX_PLOT_POINTS = 2000
HIGH_CARDINALITY_THRESHOLD = 50
DEFAULT_RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.3
DEFAULT_TOP_CORR_THRESHOLD = 0.05

DEFAULT_LEAKAGE_ID_COLS = [
    "exam_score",
    "student_id",
    "performance_grade",
    "pass_status",
    "performance_level",
    "questions_correct",
    "questions_attempted",
]

LINEAR_MODELS = {
    "Linear Regression",
    "Ridge Regression",
    "LogisticRegression",
}

HERO_HEADER_HTML = """
<div style="
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
    padding: 1.5rem 2rem;
    border-radius: 14px;
    border: 1px solid rgba(56, 189, 248, 0.25);
    margin-bottom: 1.25rem;
">
    <div style="
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(125, 211, 252, 0.3);
        margin-bottom: 0.6rem;
    ">
        Data Mining Project
    </div>
    <h1 style="
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.2;
    ">
        Student Performance &mdash; Analytics &amp; ML Studio
    </h1>
    <p style="
        color: #cbd5e1;
        margin: 0;
        font-size: 0.98rem;
    ">
        Data Preprocessing &bull; Interactive Visualization &bull; Leakage-Free Modeling &bull; Live Target Prediction
    </p>
</div>
"""


# ---------------------------------------------------------------------------
# Utility Helpers & Leakage-Free Custom Transformers
# ---------------------------------------------------------------------------


def is_real_numeric(series: pd.Series) -> bool:
    """Return True for numeric dtypes excluding boolean columns."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_categorical_like(series: pd.Series) -> bool:
    """Return True for object, category, or string dtypes across pandas versions."""
    return (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
    )


def safe_read_csv(uploaded_file) -> pd.DataFrame | None:
    """Read an uploaded CSV file safely without exposing raw tracebacks."""
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
        if df.empty or df.shape[1] == 0:
            st.error("The uploaded CSV file is empty or has no valid columns.")
            return None
        return df
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error("Could not parse the CSV file. Verify format and UTF-8 encoding.")
        return None
    except Exception:
        st.error("An unexpected error occurred while reading the CSV file.")
        return None


def detect_task_type(target: pd.Series) -> str:
    """Auto-detect whether a target column represents Classification or Regression."""
    if not is_real_numeric(target):
        return "Classification"
    clean_target = target.dropna()
    n_unique = clean_target.nunique()
    n_total = len(clean_target)
    if n_unique <= 2:
        return "Classification"
    if n_unique <= 15 and n_total > 0 and (n_unique / n_total) < 0.05:
        if np.all(np.isclose(clean_target % 1, 0)):
            return "Classification"
    return "Regression"


def compute_outlier_bounds(
    df: pd.DataFrame,
    method: str,
    factor: float = 1.5,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> dict[str, tuple[float, float]]:
    """Compute numeric clipping/filtering bounds strictly from training data."""
    bounds: dict[str, tuple[float, float]] = {}
    for col in df.columns:
        if not is_real_numeric(df[col]):
            continue
        values = df[col].dropna()
        if values.empty:
            continue
        if method == "IQR":
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                bounds[col] = (float(q1 - factor * iqr), float(q3 + factor * iqr))
        elif method == "Z-Score":
            mean_val = float(values.mean())
            std_val = float(values.std(ddof=0))
            if std_val > 0:
                bounds[col] = (mean_val - factor * std_val, mean_val + factor * std_val)
        elif method == "Percentile":
            low, high = values.quantile([lower_q, upper_q])
            bounds[col] = (float(low), float(high))
    return bounds


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Clip numeric features using bounds learned exclusively on training data."""

    def __init__(
        self,
        method: str = "IQR",
        factor: float = 1.5,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
    ):
        self.method = method
        self.factor = factor
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.bounds_ = compute_outlier_bounds(
            X,
            method=self.method,
            factor=self.factor,
            lower_q=self.lower_q,
            upper_q=self.upper_q,
        )
        return self

    def transform(self, X):
        X_out = X.copy()
        for col, (low, high) in self.bounds_.items():
            if col in X_out.columns:
                X_out[col] = X_out[col].clip(lower=low, upper=high)
        return X_out


class TargetCorrelationFilter(BaseEstimator, TransformerMixin):
    """Keep numeric features whose |r| with target meets threshold (fit on train only)."""

    def __init__(self, threshold: float = DEFAULT_TOP_CORR_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y):
        y_series = pd.Series(np.asarray(y, dtype=float), index=X.index)
        num_cols = [c for c in X.columns if is_real_numeric(X[c])]
        self.cat_cols_ = [c for c in X.columns if c not in num_cols]
        self.used_fallback_ = False

        valid_num_cols = [c for c in num_cols if X[c].dropna().nunique() > 1]
        if valid_num_cols and y_series.dropna().nunique() > 1:
            correlations = X[valid_num_cols].corrwith(y_series).abs().dropna()
            selected_num = (
                correlations[correlations >= self.threshold]
                .sort_values(ascending=False)
                .index.tolist()
            )
            if not selected_num and not self.cat_cols_ and not correlations.empty:
                selected_num = [str(correlations.idxmax())]
                self.used_fallback_ = True
        else:
            selected_num = []
            if num_cols and not self.cat_cols_:
                selected_num = [num_cols[0]]
                self.used_fallback_ = True

        self.selected_num_cols_ = selected_num
        self.cols_to_keep_ = [
            c for c in X.columns if c in self.selected_num_cols_ or c in self.cat_cols_
        ]
        return self

    def transform(self, X):
        return X[self.cols_to_keep_].copy()


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop highly correlated redundant numeric features fit on training data only."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        num_cols = [c for c in X.columns if is_real_numeric(X[c])]
        self.cols_to_drop_ = []
        if len(num_cols) >= 2:
            corr_matrix = X[num_cols].corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            self.cols_to_drop_ = [
                col for col in upper.columns if any(upper[col] > self.threshold)
            ]
        return self

    def transform(self, X):
        return X.drop(columns=self.cols_to_drop_, errors="ignore")


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """SelectKBest wrapper that caps k safely to the post-encoding feature count."""

    def __init__(self, score_func, k: int = 10):
        self.score_func = score_func
        self.k = k

    def fit(self, X, y):
        n_features = X.shape[1]
        if n_features == 0:
            raise ValueError("No features remain before feature selection.")
        effective_k = max(1, min(int(self.k), n_features))
        self.selector_ = SelectKBest(score_func=self.score_func, k=effective_k)
        self.selector_.fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_support(self):
        return self.selector_.get_support()


def make_scaler(scaler_choice: str, model_name: str):
    """Return the configured scaler instance or 'passthrough'."""
    if scaler_choice == "Auto (Linear Models Only)":
        return StandardScaler() if model_name in LINEAR_MODELS else "passthrough"
    if scaler_choice == "StandardScaler":
        return StandardScaler()
    if scaler_choice == "MinMaxScaler":
        return MinMaxScaler()
    if scaler_choice == "RobustScaler":
        return RobustScaler()
    return "passthrough"


def get_available_models(task: str, random_state: int, n_classes: int = 2) -> dict:
    """Return models matching Modeling.ipynb hyperparameters first."""
    if task == "Regression":
        models = {
            "GradientBoostingRegressor": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=random_state,
            ),
        }
        if HAS_XGBOOST:
            models["XGBRegressor"] = XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=random_state,
                tree_method="hist",
            )
        models["HistGradientBoostingRegressor"] = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=random_state,
        )
        models.update({
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(random_state=random_state),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
        })
        return models

    models = {
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            random_state=random_state,
        ),
        "HistGradientBoostingClassifier (balanced)": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=random_state,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
    }
    if HAS_XGBOOST:
        eval_metric = "mlogloss" if n_classes > 2 else "logloss"
        models["XGBClassifier"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=random_state,
            tree_method="hist",
            eval_metric=eval_metric,
        )
    return models


def get_default_models(task: str, model_names: list[str], n_classes: int) -> list[str]:
    """Select default models matching Modeling.ipynb per task type."""
    if task == "Regression":
        preferred = [
            "GradientBoostingRegressor",
            "XGBRegressor",
            "HistGradientBoostingRegressor",
        ]
    elif n_classes == 2:
        preferred = [
            "HistGradientBoostingClassifier",
            "HistGradientBoostingClassifier (balanced)",
            "RandomForestClassifier",
        ]
    else:
        preferred = [
            "HistGradientBoostingClassifier",
            "LogisticRegression",
            "RandomForestClassifier",
        ]
    chosen = [m for m in preferred if m in model_names]
    return chosen if chosen else model_names[:3]


def extract_feature_names(pipeline: Pipeline, n_fallback: int) -> list[str]:
    """Recover post-encoding, post-selection feature names from a fitted Pipeline."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        names = [re.sub(r"^(num|cat)__", "", name) for name in preprocessor.get_feature_names_out()]

        for step_name in ("variance_filter", "feature_selector"):
            step = pipeline.named_steps.get(step_name)
            if step is not None and hasattr(step, "get_support"):
                support = step.get_support()
                names = [n for n, keep in zip(names, support) if keep]

        if len(names) == n_fallback:
            return names
    except Exception:
        pass
    return [f"feature_{i}" for i in range(n_fallback)]


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame | None:
    """Return sorted feature importance DataFrame if supported by the estimator."""
    estimator = pipeline.named_steps["model"]
    raw_imp = None
    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        if coef.ndim == 1:
            raw_imp = np.abs(coef)
        elif coef.ndim == 2:
            raw_imp = np.abs(coef[0]) if coef.shape[0] == 1 else np.abs(coef).mean(axis=0)

    if raw_imp is None or raw_imp.size == 0:
        return None

    feature_names = extract_feature_names(pipeline, len(raw_imp))
    return (
        pd.DataFrame({"Feature": feature_names, "Importance": raw_imp})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def build_feature_schema(X_train: pd.DataFrame) -> dict[str, dict]:
    """Build training-only metadata and safe defaults for the live prediction form."""
    schema: dict[str, dict] = {}
    for col in X_train.columns:
        series = X_train[col]
        valid = series.dropna()
        if is_real_numeric(series):
            if valid.empty:
                schema[col] = {
                    "kind": "numeric",
                    "default": 0.0,
                    "is_int": False,
                    "min": 0.0,
                    "max": 0.0,
                    "step": 0.1,
                    "fmt": "%.2f",
                }
                continue

            unique_vals = sorted(valid.unique().tolist())
            if len(unique_vals) <= 2 and all(v in (0, 1, 0.0, 1.0) for v in unique_vals):
                mode_val = int(round(float(valid.mode().iloc[0])))
                schema[col] = {
                    "kind": "binary",
                    "options": [0, 1],
                    "default": mode_val,
                }
                continue

            is_int = bool(
                pd.api.types.is_integer_dtype(series)
                or np.all(np.isclose(valid.to_numpy(dtype=float) % 1, 0))
            )
            median_val = float(valid.median())
            min_val = float(valid.min())
            max_val = float(valid.max())
            if is_int:
                schema[col] = {
                    "kind": "numeric",
                    "default": int(round(median_val)),
                    "is_int": True,
                    "min": int(round(min_val)),
                    "max": int(round(max_val)),
                    "step": 1,
                    "fmt": "%d",
                }
            else:
                spread = max(max_val - min_val, 0.01)
                small_scale = (max_val - min_val) < 1.0
                decimals = 4 if small_scale else 2
                min_step = 0.0001 if small_scale else 0.01
                schema[col] = {
                    "kind": "numeric",
                    "default": round(median_val, decimals),
                    "is_int": False,
                    "min": round(min_val, decimals),
                    "max": round(max_val, decimals),
                    "step": round(max(spread / 100.0, min_step), decimals),
                    "fmt": f"%.{decimals}f",
                }
        else:
            if valid.empty:
                schema[col] = {
                    "kind": "categorical",
                    "options": [""],
                    "default": None,
                }
            else:
                options = valid.value_counts().index.tolist()
                schema[col] = {
                    "kind": "categorical",
                    "options": options,
                    "default": options[0],
                }
    return schema


def build_prediction_dataframe(
    trained_features: list[str],
    schema: dict[str, dict],
    user_inputs: dict,
) -> pd.DataFrame:
    """Build a single-row DataFrame aligned with the fitted pipeline dtypes."""
    row: dict[str, list] = {}
    for col in trained_features:
        meta = schema[col]
        val = user_inputs.get(col, meta["default"])
        if meta["kind"] == "categorical" and val == "":
            val = np.nan
        row[col] = [val]

    input_df = pd.DataFrame(row)[trained_features]
    for col in trained_features:
        if schema[col]["kind"] in ("numeric", "binary"):
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce").astype(float)
        else:
            input_df[col] = input_df[col].astype(object)
    return input_df


def build_modeling_pipeline(
    model_name: str,
    estimator,
    task: str,
    scaler_choice: str,
    outlier_method: str,
    outlier_action: str,
    outlier_factor: float,
    outlier_lq: float,
    outlier_uq: float,
    fs_method: str,
    fs_target_corr_thresh: float,
    fs_corr_thresh: float,
    fs_k: int,
) -> Pipeline:
    """Assemble a leakage-free scikit-learn Pipeline for a single estimator."""
    steps: list[tuple[str, object]] = []

    if outlier_method != "None" and outlier_action == "Cap / Clip (Winsorize)":
        steps.append(
            (
                "outlier_cap",
                OutlierCapper(
                    method=outlier_method,
                    factor=outlier_factor,
                    lower_q=outlier_lq,
                    upper_q=outlier_uq,
                ),
            )
        )

    if fs_method == "Target Correlation (|r| >= threshold)":
        steps.append(
            (
                "target_corr_filter",
                TargetCorrelationFilter(threshold=fs_target_corr_thresh),
            )
        )
    elif fs_method == "Correlation Threshold (Drop Redundant Numeric)":
        steps.append(("corr_filter", CorrelationFilter(threshold=fs_corr_thresh)))

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", make_scaler(scaler_choice, model_name)),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", cat_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )
    steps.append(("preprocessor", preprocessor))
    steps.append(("variance_filter", VarianceThreshold(threshold=0.0)))

    if fs_method == "Top-K Mutual Information":
        score_fn = mutual_info_regression if task == "Regression" else mutual_info_classif
        steps.append(("feature_selector", SafeSelectKBest(score_func=score_fn, k=fs_k)))
    elif fs_method == "Top-K F-Score":
        score_fn = f_regression if task == "Regression" else f_classif
        steps.append(("feature_selector", SafeSelectKBest(score_func=score_fn, k=fs_k)))

    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def reset_leakage_defaults(default_cols: list[str]) -> None:
    """Restore the default leakage/ID column exclusion list."""
    st.session_state["mod_leakage_cols"] = list(default_cols)


# ---------------------------------------------------------------------------
# Streamlit App Layout
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Data Mining Project — Student Performance",
    layout="wide",
)

st.markdown(HERO_HEADER_HTML, unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a CSV Dataset", type=["csv"])

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if "data" not in st.session_state or st.session_state.get("file_id") != file_id:
        loaded_df = safe_read_csv(uploaded_file)
        if loaded_df is None:
            st.stop()
        st.session_state.data = loaded_df
        st.session_state.file_id = file_id
        st.session_state.file_name = uploaded_file.name
        st.session_state.pop("mod_results", None)
        st.session_state.pop("mod_last_prediction", None)

    data = st.session_state.data

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Rows", f"{data.shape[0]:,}")
    kpi2.metric("Columns", f"{data.shape[1]:,}")
    kpi3.metric("Missing Values", f"{int(data.isna().sum().sum()):,}")
    kpi4.metric("Duplicate Rows", f"{int(data.duplicated().sum()):,}")

    st.caption(f"Active file: {st.session_state.get('file_name', 'uploaded.csv')}")

    tab1, tab2, tab3 = st.tabs(["Data Preprocessing", "Data Visualization", "Modeling & Prediction"])

    # -----------------------------------------------------------------------
    # TAB 1: DATA PREPROCESSING
    # -----------------------------------------------------------------------
    with tab1:
        st.subheader("Data Preview")
        prev_c1, prev_c2, prev_c3 = st.columns(3)
        with prev_c1:
            show_preview = st.checkbox("Show Dataset Preview", value=True)
        with prev_c2:
            show_dtypes = st.checkbox("Show Data Types & Summary")
        with prev_c3:
            show_uniques = st.checkbox("Show Unique Categorical Values")

        if show_preview:
            st.dataframe(data.head(10), use_container_width=True)

        if show_dtypes:
            summary_df = pd.DataFrame({
                "Data Type": data.dtypes.astype(str),
                "Missing Values": data.isna().sum(),
                "Unique Values": data.nunique(),
            })
            st.dataframe(summary_df, use_container_width=True)

        if show_uniques:
            for column in data.select_dtypes(include=["object", "category", "string"]).columns:
                st.write(f"**{column}**: {data[column].unique()}")

        st.divider()
        st.subheader("Clean Rows & Columns")

        rc1, rc2 = st.columns(2)
        with rc1:
            dup_col = st.selectbox(
                "Select column to check duplicates:",
                ["All Columns"] + list(data.columns),
            )
            if dup_col == "All Columns":
                dup_count = int(data.duplicated().sum())
            else:
                dup_count = int(data[dup_col].duplicated().sum())

            st.write(f"Duplicate Rows: **{dup_count:,}**")
            if st.button("Drop Duplicate Rows"):
                if dup_col == "All Columns":
                    data = data.drop_duplicates(keep="first").reset_index(drop=True)
                else:
                    data = data.drop_duplicates(subset=[dup_col], keep="first").reset_index(drop=True)
                st.session_state.data = data
                st.success("Duplicate rows dropped!")

        with rc2:
            columns_to_drop = st.multiselect("Select columns to drop:", data.columns)
            if st.button("Drop Columns"):
                if columns_to_drop:
                    data = data.drop(columns=columns_to_drop)
                    st.session_state.data = data
                    st.success(f"Dropped {len(columns_to_drop)} column(s).")
                else:
                    st.warning("Please select at least one column to drop.")

        columns_to_check = st.multiselect("Select columns to check for NaN values:", data.columns)
        if columns_to_check:
            st.write(data[columns_to_check].isna().sum())
        if st.button("Drop Rows with NaN"):
            if columns_to_check:
                data = data.dropna(subset=columns_to_check).reset_index(drop=True)
                st.session_state.data = data
                st.success("Dropped rows containing NaN in the selected column(s).")
            else:
                st.warning("Please select at least one column to check for NaN values.")

        st.divider()
        st.subheader("Clean Column Values & Outliers")

        clean_col = st.selectbox("Select Column to clean:", data.columns)
        with st.expander("View Value Counts", expanded=False):
            st.write(data[clean_col].value_counts())

        clean_strategy = st.selectbox(
            "Select Cleaning Operation:",
            (
                "Standardize Text (Strip & Title Case)",
                "Strip Prefix from Text",
                "Replace Specific Value",
                "Convert Column to Numeric",
                "Clip Numeric Values (Min / Max)",
                "Filter Rows by Numeric Range",
            ),
        )

        if clean_strategy == "Strip Prefix from Text":
            prefix_text = st.text_input("Prefix to remove:", value="")
            if st.button("Apply Prefix Removal"):
                data[clean_col] = (
                    data[clean_col].astype(str).str.replace(prefix_text, "", regex=False).str.strip()
                )
                st.session_state.data = data
                st.success(f"Removed '{prefix_text}' from '{clean_col}'.")

        elif clean_strategy == "Standardize Text (Strip & Title Case)":
            if st.button("Apply Text Standardization"):
                data[clean_col] = data[clean_col].apply(
                    lambda x: x.strip().title() if isinstance(x, str) else x
                )
                st.session_state.data = data
                st.success(f"Standardized text in '{clean_col}'.")

        elif clean_strategy == "Replace Specific Value":
            old_val = st.text_input("Value to replace:")
            replace_with_nan = st.checkbox("Replace with NaN")
            new_val = "" if replace_with_nan else st.text_input("New value:")
            if st.button("Apply Value Replacement"):
                match_val = old_val
                target_val = np.nan if replace_with_nan else new_val
                if is_real_numeric(data[clean_col]):
                    try:
                        match_val = float(old_val)
                        if not replace_with_nan:
                            target_val = float(new_val)
                    except ValueError:
                        st.warning("Enter valid numeric values for a numeric column.")
                        match_val = None
                if match_val is not None:
                    data[clean_col] = data[clean_col].replace(match_val, target_val)
                    st.session_state.data = data
                    st.success(f"Replaced '{old_val}' in '{clean_col}'.")

        elif clean_strategy == "Convert Column to Numeric":
            if st.button("Convert to Numeric"):
                cleaned = (
                    data[clean_col]
                    .astype(str)
                    .str.replace(r"[^0-9.\-]", "", regex=True)
                    .replace("", np.nan)
                )
                data[clean_col] = pd.to_numeric(cleaned, errors="coerce")
                st.session_state.data = data
                st.success(f"Converted '{clean_col}' to numeric.")

        elif clean_strategy == "Clip Numeric Values (Min / Max)":
            cl1, cl2 = st.columns(2)
            with cl1:
                min_clip = st.number_input("Minimum value:", value=0.0)
            with cl2:
                max_clip = st.number_input("Maximum value:", value=100.0)
            if st.button("Apply Clip"):
                if is_real_numeric(data[clean_col]):
                    data[clean_col] = data[clean_col].clip(lower=min_clip, upper=max_clip)
                    st.session_state.data = data
                    st.success(f"Clipped '{clean_col}' between {min_clip} and {max_clip}.")
                else:
                    st.warning("Selected column must be numeric.")

        elif clean_strategy == "Filter Rows by Numeric Range":
            fl1, fl2 = st.columns(2)
            with fl1:
                min_valid = st.number_input("Keep rows >= :", value=10.0)
            with fl2:
                max_valid = st.number_input("Keep rows <= :", value=80.0)
            if st.button("Filter Outlier Rows"):
                if is_real_numeric(data[clean_col]):
                    mask = data[clean_col].isna() | (
                        (data[clean_col] >= min_valid) & (data[clean_col] <= max_valid)
                    )
                    data = data[mask].reset_index(drop=True)
                    st.session_state.data = data
                    st.success(f"Filtered '{clean_col}' to [{min_valid}, {max_valid}].")
                else:
                    st.warning("Selected column must be numeric.")

        st.divider()
        st.subheader("Handle Missing Values")

        if st.checkbox("Show Missing Values"):
            st.write(data.isna().sum())

        mv1, mv2 = st.columns(2)
        with mv1:
            col_option = st.selectbox("Select Column to treat missing values:", data.columns)
        with mv2:
            missing_values_clear = st.selectbox(
                "Select Missing Values Strategy:",
                (
                    "Replace with Mean",
                    "Replace with Median",
                    "Replace with Mode",
                    "Replace with 'Unknown'",
                    "Replace with Custom Value",
                ),
            )

        replaced_value = None

        if missing_values_clear == "Replace with Mean":
            if is_real_numeric(data[col_option]) and not data[col_option].dropna().empty:
                replaced_value = round(float(data[col_option].mean()), 4)
                st.write("Mean value of column is:", replaced_value)
            else:
                st.warning("Mean requires a numeric column with non-null values.")

        elif missing_values_clear == "Replace with Median":
            if is_real_numeric(data[col_option]) and not data[col_option].dropna().empty:
                replaced_value = float(data[col_option].median())
                st.write("Median value of column is:", replaced_value)
            else:
                st.warning("Median requires a numeric column with non-null values.")

        elif missing_values_clear == "Replace with Mode":
            mode_vals = data[col_option].mode()
            if not mode_vals.empty:
                replaced_value = mode_vals[0]
                st.write("Mode value of column is:", replaced_value)

        elif missing_values_clear == "Replace with 'Unknown'":
            replaced_value = "Unknown"
            st.write("Replacement value is:", replaced_value)

        elif missing_values_clear == "Replace with Custom Value":
            custom_val = st.text_input("Enter custom value:")
            if is_real_numeric(data[col_option]):
                if custom_val != "":
                    try:
                        replaced_value = float(custom_val)
                    except ValueError:
                        st.warning("Enter a valid number.")
            elif custom_val != "":
                replaced_value = custom_val

        if st.button("Replace Null Values"):
            if replaced_value is not None:
                data[col_option] = data[col_option].fillna(replaced_value)
                st.session_state.data = data
                st.success(f"Null values in '{col_option}' replaced with {replaced_value}.")
            else:
                st.warning("Invalid replacement strategy for this column.")

        st.divider()
        st.subheader("Handle Categorical Values")

        cat_cols = data.select_dtypes(include=["object", "category", "string"]).columns

        if len(cat_cols) > 0:
            ec1, ec2 = st.columns(2)
            with ec1:
                cat_col = st.selectbox("Select categorical column:", cat_cols)
            with ec2:
                encode_type = st.selectbox(
                    "Select Encoding Type:",
                    ("One-Hot Encoding", "Ordinal Encoding"),
                )
            unique_vals = list(data[cat_col].dropna().unique())
            st.write("Unique values:", unique_vals)

            if encode_type == "One-Hot Encoding":
                if st.button("Apply Encoding"):
                    data = pd.get_dummies(data, columns=[cat_col], dtype=int)
                    st.session_state.data = data
                    st.success(f"Applied One-Hot Encoding to '{cat_col}'.")

            elif encode_type == "Ordinal Encoding":
                order_text = st.text_input(
                    "Enter values in order (comma-separated):",
                    ", ".join(str(v) for v in unique_vals),
                )
                if st.button("Apply Encoding"):
                    ordered_vals = [x.strip() for x in order_text.split(",")]
                    mapping = {val: i for i, val in enumerate(ordered_vals)}
                    data[cat_col] = data[cat_col].map(mapping)
                    st.session_state.data = data
                    st.success(f"Applied Ordinal Encoding to '{cat_col}'.")
        else:
            st.success("All categorical columns are encoded!")

        st.divider()
        st.subheader("Final Processed Data")
        st.write(f"Final Shape: **{data.shape[0]:,}** rows - **{data.shape[1]:,}** columns")
        st.dataframe(data.head(20), use_container_width=True)

        st.download_button(
            label="Download Processed CSV",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="processed_data.csv",
            mime="text/csv",
        )

    # -----------------------------------------------------------------------
    # TAB 2: DATA VISUALIZATION
    # -----------------------------------------------------------------------
    with tab2:
        cleaned_file = st.file_uploader(
            "Upload Cleaned CSV for Visualization (Optional):",
            type=["csv"],
            key="viz_uploaded_file",
        )
        if cleaned_file is not None:
            viz_loaded = safe_read_csv(cleaned_file)
            viz_data = viz_loaded if viz_loaded is not None else data
        else:
            viz_data = data

        filter_col = st.selectbox("Filter charts by column:", ["None"] + list(viz_data.columns))
        if filter_col != "None":
            selected_vals = st.multiselect(
                f"Select {filter_col} values:",
                viz_data[filter_col].dropna().unique(),
            )
            if selected_vals:
                viz_data = viz_data[viz_data[filter_col].isin(selected_vals)]

        if len(viz_data) > 0:
            st.divider()
            st.subheader("Single Column Visualization")

            sc1, sc2 = st.columns(2)
            with sc1:
                col = st.selectbox("Select column to visualize:", viz_data.columns)
            is_cat = is_categorical_like(viz_data[col])

            if is_cat:
                with sc2:
                    chart_type = st.selectbox(
                        "Select Chart Type:", ("Bar Chart", "Pie Chart", "Donut Chart")
                    )

                if chart_type == "Bar Chart":
                    counts = viz_data[col].value_counts()
                    fig = px.bar(
                        x=counts.index,
                        y=counts.values,
                        labels={"x": col, "y": "Count"},
                        title=f"Bar Chart of {col}",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Pie Chart":
                    fig = px.pie(viz_data, names=col, title=f"Pie Chart of {col}")
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Donut Chart":
                    fig = px.pie(viz_data, names=col, hole=0.4, title=f"Donut Chart of {col}")
                    st.plotly_chart(fig, use_container_width=True)

            else:
                with sc2:
                    chart_type = st.selectbox("Select Chart Type:", ("Histogram", "Box Plot"))

                if chart_type == "Histogram":
                    fig = px.histogram(viz_data, x=col, nbins=25, title=f"Histogram of {col}")
                    st.plotly_chart(fig, use_container_width=True)

                elif chart_type == "Box Plot":
                    fig = px.box(viz_data, y=col, title=f"Box Plot of {col}")
                    st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Compare Two Columns")

            cc1, cc2 = st.columns(2)
            with cc1:
                x_col = st.selectbox("Select X-axis column:", viz_data.columns, key="viz_x")
            with cc2:
                y_col = st.selectbox("Select Y-axis column:", viz_data.columns, key="viz_y")

            x_is_cat = is_categorical_like(viz_data[x_col])
            y_is_num = is_real_numeric(viz_data[y_col])

            if x_is_cat and y_is_num:
                comp_chart = st.selectbox(
                    "Select Comparison Chart:",
                    ("Grouped Bar Chart (Average)", "Box Plot"),
                )

                if comp_chart == "Grouped Bar Chart (Average)":
                    avg_df = viz_data.groupby(x_col, as_index=False, observed=True)[y_col].mean()
                    fig = px.bar(avg_df, x=x_col, y=y_col, title=f"Average {y_col} by {x_col}")
                    st.plotly_chart(fig, use_container_width=True)

                elif comp_chart == "Box Plot":
                    fig = px.box(viz_data, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                    st.plotly_chart(fig, use_container_width=True)

            elif is_real_numeric(viz_data[x_col]) and y_is_num:
                st.selectbox("Select Comparison Chart:", ("Scatter Plot",), key="viz_num_comp")
                sample_df = viz_data.sample(min(MAX_PLOT_POINTS, len(viz_data)), random_state=42)
                fig = px.scatter(sample_df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
                st.plotly_chart(fig, use_container_width=True)

            else:
                st.info("Select a Categorical/Numeric X column with a Numeric Y column to compare.")

            st.divider()
            st.subheader("Correlation Heatmap")
            if st.checkbox("Show Correlation Heatmap"):
                num_cols = [c for c in viz_data.columns if is_real_numeric(viz_data[c])]
                selected_num = st.multiselect(
                    "Select numeric columns:", num_cols, default=num_cols[:8]
                )
                if len(selected_num) >= 2:
                    corr_matrix = viz_data[selected_num].corr().round(2)
                    fig_heatmap = px.imshow(corr_matrix, text_auto=True, title="Correlation Matrix")
                    st.plotly_chart(fig_heatmap, use_container_width=True)
                else:
                    st.warning("Please select at least 2 numeric columns.")
        else:
            st.warning("No data available to plot with the current filter.")

    # -----------------------------------------------------------------------
    # TAB 3: MODELING & LIVE PREDICTION (LEAKAGE-FREE PIPELINE)
    # -----------------------------------------------------------------------
    with tab3:
        st.subheader("Dynamic ML Modeling & Live Prediction")

        mod_uploaded_file = st.file_uploader(
            "Upload CSV for Modeling (Optional — defaults to active dataset):",
            type=["csv"],
            key="mod_uploaded_file",
        )
        if mod_uploaded_file is not None:
            mod_source_id = f"mod_{mod_uploaded_file.name}_{mod_uploaded_file.size}"
            mod_loaded = safe_read_csv(mod_uploaded_file)
            mod_data = mod_loaded if mod_loaded is not None else data
        else:
            mod_source_id = st.session_state.get("file_id", "session_data")
            mod_data = data

        if mod_data.shape[1] < 2:
            st.warning("Dataset must have at least 2 columns (1 feature + 1 target) for modeling.")
        else:
            # Reset modeling state when dataset source changes
            if st.session_state.get("mod_last_source_id") != mod_source_id:
                for k in (
                    "mod_leakage_cols",
                    "mod_target",
                    "mod_task_mode",
                    "mod_features",
                    "mod_prev_feat_cfg",
                    "mod_models",
                    "mod_clip_enabled",
                    "mod_inspect_model",
                    "mod_pred_model",
                    "mod_results",
                    "mod_last_prediction",
                    "mod_show_all_pred_features",
                ):
                    st.session_state.pop(k, None)
                st.session_state["mod_last_source_id"] = mod_source_id

            # ---------------------------------------------------------------
            # STEP 1: Editable Leakage / ID Columns Exclusion List
            # ---------------------------------------------------------------
            st.markdown("#### 1. Manage Leakage / ID Columns")
            all_cols = list(mod_data.columns)
            available_default_leakage = [c for c in DEFAULT_LEAKAGE_ID_COLS if c in all_cols]

            if "mod_leakage_cols" not in st.session_state:
                st.session_state["mod_leakage_cols"] = list(available_default_leakage)
            else:
                st.session_state["mod_leakage_cols"] = [
                    c for c in st.session_state["mod_leakage_cols"] if c in all_cols
                ]

            lk_col1, lk_col2 = st.columns([5, 1])
            with lk_col1:
                leakage_cols = st.multiselect(
                    "Leakage / ID Columns Excluded from Features (add or remove freely):",
                    options=all_cols,
                    key="mod_leakage_cols",
                    help=(
                        "These columns are excluded from input features (X) without deleting them "
                        "from the dataset, so you can still choose any column as your Target (y)."
                    ),
                )
            with lk_col2:
                st.write("")
                st.write("")
                st.button(
                    "Reset Defaults",
                    on_click=reset_leakage_defaults,
                    args=(available_default_leakage,),
                    use_container_width=True,
                    disabled=(not available_default_leakage),
                )

            # ---------------------------------------------------------------
            # STEP 2: Target Column, Task Type & Input Features
            # ---------------------------------------------------------------
            st.markdown("#### 2. Select Target, Task Type & Input Features")
            default_target = "exam_score" if "exam_score" in all_cols else all_cols[-1]
            if st.session_state.get("mod_target") not in all_cols:
                st.session_state["mod_target"] = default_target

            col_cfg1, col_cfg2 = st.columns(2)
            with col_cfg1:
                target_col = st.selectbox(
                    "Select Target Column (y):",
                    options=all_cols,
                    key="mod_target",
                )

            detected_task = detect_task_type(mod_data[target_col])
            task_options = (f"Auto ({detected_task})", "Regression", "Classification")
            if st.session_state.get("mod_task_mode") not in task_options:
                st.session_state["mod_task_mode"] = task_options[0]

            with col_cfg2:
                task_mode = st.selectbox(
                    "Task Type:",
                    options=task_options,
                    key="mod_task_mode",
                )
            task = detected_task if task_mode.startswith("Auto") else task_mode

            feature_candidates = [c for c in all_cols if c != target_col]
            current_leakage_set = frozenset(leakage_cols)
            effective_leakage = [c for c in leakage_cols if c != target_col]

            if target_col in current_leakage_set:
                st.caption(
                    f"`{target_col}` is active as the Target (y). "
                    f"{len(effective_leakage)} other leakage/ID column(s) remain excluded from input features (X)."
                )
            elif effective_leakage:
                st.caption(
                    f"Excluded from input features (X): {', '.join(effective_leakage)}"
                )

            # Keep input features synchronized when user edits leakage list or switches target
            default_features = [c for c in feature_candidates if c not in current_leakage_set]
            prev_cfg = st.session_state.get("mod_prev_feat_cfg")
            if "mod_features" not in st.session_state or prev_cfg is None or prev_cfg[0] != mod_source_id:
                st.session_state["mod_features"] = list(default_features)
            else:
                _, prev_target, prev_leakage_set = prev_cfg
                synced = [c for c in st.session_state["mod_features"] if c in feature_candidates]
                added_leakage = current_leakage_set - prev_leakage_set
                removed_leakage = prev_leakage_set - current_leakage_set
                synced = [c for c in synced if c not in added_leakage]
                for col in removed_leakage:
                    if col in feature_candidates and col not in synced:
                        synced.append(col)
                if (
                    target_col != prev_target
                    and prev_target in feature_candidates
                    and prev_target not in current_leakage_set
                    and prev_target not in synced
                ):
                    synced.append(prev_target)
                st.session_state["mod_features"] = synced

            st.session_state["mod_prev_feat_cfg"] = (mod_source_id, target_col, current_leakage_set)

            selected_features = st.multiselect(
                "Input Features (X):",
                options=feature_candidates,
                key="mod_features",
            )

            high_card_cols = [
                c
                for c in selected_features
                if is_categorical_like(mod_data[c])
                and mod_data[c].nunique(dropna=True) > HIGH_CARDINALITY_THRESHOLD
            ]
            if high_card_cols:
                st.warning(
                    f"High-cardinality categorical columns detected ({', '.join(high_card_cols)}). "
                    "Dense One-Hot Encoding may consume significant memory; consider adding ID-like "
                    "columns to the Leakage / ID list above."
                )

            # ---------------------------------------------------------------
            # STEP 3: Split, Preprocessing, Models & Train
            # ---------------------------------------------------------------
            st.markdown("#### 3. Configure Pipeline & Train Models")

            n_classes_preview = int(mod_data[target_col].dropna().nunique())
            is_binary_preview = task == "Classification" and n_classes_preview == 2
            model_context = (mod_source_id, target_col, task, is_binary_preview)
            if st.session_state.get("mod_last_context") != model_context:
                st.session_state.pop("mod_models", None)
                st.session_state["mod_clip_enabled"] = (
                    task == "Regression" and target_col == "exam_score"
                )
                st.session_state["mod_last_context"] = model_context

            if "mod_clip_enabled" not in st.session_state:
                st.session_state["mod_clip_enabled"] = (
                    task == "Regression" and target_col == "exam_score"
                )

            with st.expander("Train-Test Split & Reproducibility", expanded=False):
                s_col1, s_col2, s_col3 = st.columns(3)
                with s_col1:
                    test_size = st.slider(
                        "Test Set Size:",
                        min_value=0.1,
                        max_value=0.4,
                        value=DEFAULT_TEST_SIZE,
                        step=0.05,
                        key="mod_test_size",
                    )
                with s_col2:
                    random_state = int(
                        st.number_input(
                            "Random State:",
                            min_value=0,
                            max_value=999999,
                            value=DEFAULT_RANDOM_STATE,
                            step=1,
                            key="mod_random_state",
                        )
                    )
                with s_col3:
                    use_stratify = st.checkbox(
                        "Stratify Split (Classification)",
                        value=True,
                        disabled=(task != "Classification"),
                        key="mod_stratify",
                    )

            with st.expander("Leakage-Free Preprocessing & Feature Selection", expanded=False):
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    missing_strategy = st.selectbox(
                        "Missing Value Strategy:",
                        options=(
                            "Impute Inside Pipeline (Median / Mode)",
                            "Drop Rows with Missing Values (Post-Split)",
                        ),
                        key="mod_missing_strategy",
                    )
                    outlier_method = st.selectbox(
                        "Outlier Detection Method (Numeric):",
                        options=("None", "IQR", "Z-Score", "Percentile"),
                        key="mod_outlier_method",
                    )
                    outlier_action = st.selectbox(
                        "Outlier Action:",
                        options=("Cap / Clip (Winsorize)", "Remove Rows (Train Only)"),
                        disabled=(outlier_method == "None"),
                        key="mod_outlier_action",
                    )
                    outlier_factor = 1.5
                    outlier_lq, outlier_uq = 0.01, 0.99
                    if outlier_method == "IQR":
                        outlier_factor = st.number_input(
                            "IQR Multiplier:",
                            min_value=0.5,
                            max_value=5.0,
                            value=1.5,
                            step=0.1,
                            key="mod_outlier_factor",
                        )
                    elif outlier_method == "Z-Score":
                        outlier_factor = st.number_input(
                            "Z-Score Threshold:",
                            min_value=1.5,
                            max_value=6.0,
                            value=3.0,
                            step=0.1,
                            key="mod_outlier_factor",
                        )
                    elif outlier_method == "Percentile":
                        outlier_lq = st.number_input(
                            "Lower Quantile:",
                            min_value=0.0,
                            max_value=0.45,
                            value=0.01,
                            step=0.01,
                            key="mod_outlier_lq",
                        )
                        outlier_uq = st.number_input(
                            "Upper Quantile:",
                            min_value=0.55,
                            max_value=1.0,
                            value=0.99,
                            step=0.01,
                            key="mod_outlier_uq",
                        )

                    clip_enabled = st.checkbox(
                        "Clip Regression Predictions",
                        disabled=(task != "Regression"),
                        key="mod_clip_enabled",
                    )
                    clip_min = 0.0
                    clip_max = 100.0
                    if task == "Regression" and clip_enabled:
                        c_min_col, c_max_col = st.columns(2)
                        with c_min_col:
                            clip_min = st.number_input(
                                "Prediction Min:",
                                value=0.0,
                                key="mod_clip_min",
                            )
                        with c_max_col:
                            clip_max = st.number_input(
                                "Prediction Max:",
                                value=100.0,
                                key="mod_clip_max",
                            )

                with p_col2:
                    scaler_choice = st.selectbox(
                        "Numeric Feature Scaling:",
                        options=(
                            "Auto (Linear Models Only)",
                            "StandardScaler",
                            "MinMaxScaler",
                            "RobustScaler",
                            "None",
                        ),
                        key="mod_scaler",
                    )
                    fs_method = st.selectbox(
                        "Feature Selection (Fit on Train Only):",
                        options=(
                            "Target Correlation (|r| >= threshold)",
                            "None",
                            "Correlation Threshold (Drop Redundant Numeric)",
                            "Top-K Mutual Information",
                            "Top-K F-Score",
                        ),
                        key="mod_fs_method",
                    )
                    fs_target_corr_thresh = DEFAULT_TOP_CORR_THRESHOLD
                    fs_corr_thresh = 0.9
                    fs_k = 10
                    if fs_method == "Target Correlation (|r| >= threshold)":
                        fs_target_corr_thresh = st.slider(
                            "Min |r| with Target:",
                            min_value=0.0,
                            max_value=0.9,
                            value=DEFAULT_TOP_CORR_THRESHOLD,
                            step=0.01,
                            key="mod_fs_target_corr_thresh",
                        )
                        if task == "Classification" and n_classes_preview > 2:
                            st.caption(
                                "Note: Matches Modeling.ipynb; for unordered text multiclass labels, "
                                "Top-K Mutual Information or F-Score is generally preferred."
                            )
                    elif fs_method == "Correlation Threshold (Drop Redundant Numeric)":
                        fs_corr_thresh = st.slider(
                            "Correlation Threshold (|r| > threshold):",
                            min_value=0.5,
                            max_value=0.99,
                            value=0.9,
                            step=0.01,
                            key="mod_fs_corr_thresh",
                        )
                    elif fs_method.startswith("Top-K"):
                        fs_k = int(
                            st.number_input(
                                "Top K Features (after encoding):",
                                min_value=1,
                                max_value=500,
                                value=min(10, max(1, len(selected_features))),
                                step=1,
                                key="mod_fs_k",
                            )
                        )

            model_registry = get_available_models(task, random_state, n_classes_preview)
            model_names = list(model_registry.keys())
            default_models = get_default_models(task, model_names, n_classes_preview)

            if "mod_models" not in st.session_state:
                st.session_state["mod_models"] = list(default_models)
            else:
                st.session_state["mod_models"] = [
                    m for m in st.session_state["mod_models"] if m in model_names
                ]

            selected_models = st.multiselect(
                f"Select {task} Models to Train & Compare:",
                options=model_names,
                key="mod_models",
            )
            if not HAS_XGBOOST:
                st.caption("Tip: Install `xgboost` (`pip install xgboost`) to enable XGBoost models.")

            if st.button(
                "Train & Evaluate Models",
                key="mod_train_btn",
                type="primary",
                use_container_width=True,
            ):
                if not selected_features:
                    st.warning("Please select at least one input feature.")
                elif not selected_models:
                    st.warning("Please select at least one model.")
                elif outlier_method == "Percentile" and outlier_lq >= outlier_uq:
                    st.warning("Lower Quantile must be strictly less than Upper Quantile.")
                elif task == "Regression" and clip_enabled and clip_min >= clip_max:
                    st.warning("Prediction Min must be strictly less than Prediction Max.")
                else:
                    work_df = mod_data[selected_features + [target_col]].copy()

                    missing_target_count = int(work_df[target_col].isna().sum())
                    if missing_target_count > 0:
                        work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
                        st.info(f"Dropped {missing_target_count} rows with missing target values.")

                    X = work_df[selected_features].copy()
                    y_raw = work_df[target_col].copy()

                    # Normalize boolean/nullable numeric features and replace infinities with NaN
                    for feat in X.columns:
                        if pd.api.types.is_bool_dtype(X[feat]):
                            X[feat] = X[feat].astype(int)
                        elif is_real_numeric(X[feat]):
                            if isinstance(X[feat].dtype, pd.api.extensions.ExtensionDtype):
                                X[feat] = X[feat].astype(float)
                            X[feat] = X[feat].replace([np.inf, -np.inf], np.nan)

                    if task == "Regression" and not is_real_numeric(y_raw):
                        st.error("Regression requires a numeric target column.")
                        st.stop()

                    if len(work_df) < 10:
                        st.error("At least 10 valid rows are required to train and evaluate models.")
                        st.stop()

                    class_names: list[str] = []
                    stratify_vec = None
                    if task == "Classification":
                        class_counts = y_raw.value_counts()
                        if len(class_counts) < 2:
                            st.error("Classification requires at least 2 distinct target classes.")
                            st.stop()

                        if use_stratify:
                            rare_classes = class_counts[class_counts < 2].index.tolist()
                            if rare_classes:
                                keep_mask = ~y_raw.isin(rare_classes)
                                X = X.loc[keep_mask].reset_index(drop=True)
                                y_raw = y_raw.loc[keep_mask].reset_index(drop=True)
                                st.warning(
                                    f"Dropped {len(rare_classes)} rare class(es) with < 2 samples "
                                    "to enable stratified splitting."
                                )
                            if y_raw.nunique() < 2:
                                st.error("Fewer than 2 classes remain after filtering rare classes.")
                                st.stop()
                            stratify_vec = y_raw

                        label_encoder = LabelEncoder()
                        y = pd.Series(label_encoder.fit_transform(y_raw), index=y_raw.index)
                        class_names = [str(c) for c in label_encoder.classes_]
                        if stratify_vec is not None:
                            stratify_vec = y
                    else:
                        y = pd.to_numeric(y_raw, errors="coerce")
                        valid_y = y.notna()
                        X = X.loc[valid_y].reset_index(drop=True)
                        y = y.loc[valid_y].reset_index(drop=True)

                    # 1. SPLIT FIRST (Strictly leakage-free)
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size,
                            random_state=random_state,
                            stratify=stratify_vec,
                        )
                    except ValueError:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size,
                            random_state=random_state,
                        )
                        st.warning("Stratified split was not feasible; fell back to random split.")

                    # 2. Optional post-split row dropping for missing values
                    if missing_strategy == "Drop Rows with Missing Values (Post-Split)":
                        train_valid = ~X_train.isna().any(axis=1)
                        test_valid = ~X_test.isna().any(axis=1)
                        X_train, y_train = X_train.loc[train_valid], y_train.loc[train_valid]
                        X_test, y_test = X_test.loc[test_valid], y_test.loc[test_valid]
                        if len(X_train) < 5 or len(X_test) < 1:
                            st.error("Too few rows remain after dropping missing values. Use Imputation instead.")
                            st.stop()

                    # 3. Optional outlier row removal (TRAIN ONLY — never drop test rows)
                    train_outliers_removed = 0
                    if outlier_method != "None" and outlier_action == "Remove Rows (Train Only)":
                        bounds = compute_outlier_bounds(
                            X_train,
                            method=outlier_method,
                            factor=outlier_factor,
                            lower_q=outlier_lq,
                            upper_q=outlier_uq,
                        )
                        inlier_mask = pd.Series(True, index=X_train.index)
                        for b_col, (low, high) in bounds.items():
                            inlier_mask &= X_train[b_col].isna() | (
                                (X_train[b_col] >= low) & (X_train[b_col] <= high)
                            )
                        train_outliers_removed = int((~inlier_mask).sum())
                        if int(inlier_mask.sum()) >= 5:
                            X_train = X_train.loc[inlier_mask]
                            y_train = y_train.loc[inlier_mask]
                        else:
                            st.warning("Outlier filter would leave < 5 train rows; skipped row removal.")
                            train_outliers_removed = 0

                    # Build training-only feature schema for live prediction inputs
                    feature_schema = build_feature_schema(X_train)
                    target_stats = (
                        {
                            "mean": float(y_train.mean()),
                            "min": float(y_train.min()),
                            "max": float(y_train.max()),
                        }
                        if task == "Regression"
                        else {}
                    )

                    is_binary_cls = task == "Classification" and len(class_names) == 2
                    model_registry = get_available_models(
                        task, random_state, len(class_names) if task == "Classification" else 2
                    )

                    metrics_rows: list[dict] = []
                    model_artifacts: dict[str, dict] = {}
                    failed_models: list[str] = []
                    active_raw_features: list[str] = []
                    used_corr_fallback = False

                    with st.spinner("Training models inside leakage-free pipelines..."):
                        for m_name in selected_models:
                            try:
                                pipe = build_modeling_pipeline(
                                    model_name=m_name,
                                    estimator=model_registry[m_name],
                                    task=task,
                                    scaler_choice=scaler_choice,
                                    outlier_method=outlier_method,
                                    outlier_action=outlier_action,
                                    outlier_factor=outlier_factor,
                                    outlier_lq=outlier_lq,
                                    outlier_uq=outlier_uq,
                                    fs_method=fs_method,
                                    fs_target_corr_thresh=fs_target_corr_thresh,
                                    fs_corr_thresh=fs_corr_thresh,
                                    fs_k=fs_k,
                                )
                                start_time = time.perf_counter()
                                pipe.fit(X_train, y_train)
                                train_time_sec = time.perf_counter() - start_time

                                if not active_raw_features:
                                    if "target_corr_filter" in pipe.named_steps:
                                        tcf = pipe.named_steps["target_corr_filter"]
                                        active_raw_features = list(tcf.cols_to_keep_)
                                        used_corr_fallback = bool(tcf.used_fallback_)
                                    elif "corr_filter" in pipe.named_steps:
                                        dropped = set(pipe.named_steps["corr_filter"].cols_to_drop_)
                                        active_raw_features = [
                                            c for c in selected_features if c not in dropped
                                        ]
                                    else:
                                        active_raw_features = list(selected_features)

                                y_pred = pipe.predict(X_test)
                                if task == "Regression" and clip_enabled:
                                    y_pred = np.clip(y_pred, clip_min, clip_max)

                                imp_df = extract_feature_importance(pipe)

                                if task == "Regression":
                                    mae = float(mean_absolute_error(y_test, y_pred))
                                    mse = float(mean_squared_error(y_test, y_pred))
                                    rmse = float(np.sqrt(mse))
                                    r2 = float(r2_score(y_test, y_pred))
                                    metrics_rows.append({
                                        "Model": m_name,
                                        "MAE": round(mae, 4),
                                        "MSE": round(mse, 4),
                                        "RMSE": round(rmse, 4),
                                        "R2": round(r2, 4),
                                        "TrainTime_sec": round(train_time_sec, 4),
                                    })
                                    model_artifacts[m_name] = {
                                        "pipeline": pipe,
                                        "y_test": y_test.to_numpy(),
                                        "y_pred": np.asarray(y_pred),
                                        "feature_importance": imp_df,
                                    }
                                else:
                                    acc = float(accuracy_score(y_test, y_pred))
                                    f1_macro = float(
                                        f1_score(y_test, y_pred, average="macro", zero_division=0)
                                    )
                                    f1_weighted = float(
                                        f1_score(y_test, y_pred, average="weighted", zero_division=0)
                                    )

                                    y_proba = None
                                    roc_auc = None
                                    if hasattr(pipe, "predict_proba"):
                                        try:
                                            y_proba = pipe.predict_proba(X_test)
                                            if is_binary_cls:
                                                roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
                                            else:
                                                roc_auc = float(
                                                    roc_auc_score(
                                                        y_test,
                                                        y_proba,
                                                        multi_class="ovr",
                                                        average="macro",
                                                    )
                                                )
                                        except ValueError:
                                            roc_auc = None

                                    cm = confusion_matrix(
                                        y_test,
                                        y_pred,
                                        labels=list(range(len(class_names))),
                                    )
                                    if is_binary_cls:
                                        prec = float(
                                            precision_score(y_test, y_pred, zero_division=0)
                                        )
                                        rec = float(
                                            recall_score(y_test, y_pred, zero_division=0)
                                        )
                                        metrics_rows.append({
                                            "Model": m_name,
                                            "Accuracy": round(acc, 4),
                                            "Precision": round(prec, 4),
                                            "Recall": round(rec, 4),
                                            "Macro-F1": round(f1_macro, 4),
                                            "Weighted-F1": round(f1_weighted, 4),
                                            "ROC-AUC": (
                                                round(roc_auc, 4) if roc_auc is not None else np.nan
                                            ),
                                            "TrainTime_sec": round(train_time_sec, 4),
                                        })
                                    else:
                                        prec = float(
                                            precision_score(
                                                y_test, y_pred, average="macro", zero_division=0
                                            )
                                        )
                                        rec = float(
                                            recall_score(
                                                y_test, y_pred, average="macro", zero_division=0
                                            )
                                        )
                                        metrics_rows.append({
                                            "Model": m_name,
                                            "Accuracy": round(acc, 4),
                                            "Precision (Macro)": round(prec, 4),
                                            "Recall (Macro)": round(rec, 4),
                                            "Macro-F1": round(f1_macro, 4),
                                            "Weighted-F1": round(f1_weighted, 4),
                                            "ROC-AUC (OvR)": (
                                                round(roc_auc, 4) if roc_auc is not None else np.nan
                                            ),
                                            "TrainTime_sec": round(train_time_sec, 4),
                                        })

                                    model_artifacts[m_name] = {
                                        "pipeline": pipe,
                                        "y_test": y_test.to_numpy(),
                                        "y_pred": np.asarray(y_pred),
                                        "y_proba": y_proba,
                                        "confusion_matrix": cm,
                                        "feature_importance": imp_df,
                                    }
                            except Exception:
                                failed_models.append(m_name)

                    if failed_models:
                        st.warning(
                            "Skipped model(s) due to training incompatibility or insufficient data: "
                            f"{', '.join(failed_models)}"
                        )

                    if used_corr_fallback:
                        st.warning(
                            "No numeric feature met the |r| threshold; kept the top correlated "
                            "feature to avoid an empty feature matrix."
                        )

                    if metrics_rows:
                        if task == "Regression":
                            sort_col = "RMSE"
                            sort_asc = True
                        else:
                            sort_col = "Macro-F1"
                            sort_asc = False

                        leaderboard = (
                            pd.DataFrame(metrics_rows)
                            .sort_values(sort_col, ascending=sort_asc)
                            .reset_index(drop=True)
                        )
                        next_run_id = int(st.session_state.get("mod_run_id", 0)) + 1
                        st.session_state["mod_run_id"] = next_run_id

                        st.session_state["mod_results"] = {
                            "run_id": next_run_id,
                            "source_id": mod_source_id,
                            "config_sig": (
                                mod_source_id,
                                target_col,
                                task,
                                tuple(sorted(selected_features)),
                            ),
                            "task": task,
                            "target_col": target_col,
                            "train_rows": len(X_train),
                            "test_rows": len(X_test),
                            "outliers_removed": train_outliers_removed,
                            "class_names": class_names,
                            "leaderboard": leaderboard,
                            "artifacts": model_artifacts,
                            "primary_metric": sort_col,
                            "trained_features": list(selected_features),
                            "active_raw_features": (
                                active_raw_features if active_raw_features else list(selected_features)
                            ),
                            "feature_schema": feature_schema,
                            "clipped": (task == "Regression" and clip_enabled),
                            "clip_min": float(clip_min),
                            "clip_max": float(clip_max),
                            "target_stats": target_stats,
                        }
                        for stale_key in (
                            "mod_inspect_model",
                            "mod_pred_model",
                            "mod_last_prediction",
                            "mod_show_all_pred_features",
                        ):
                            st.session_state.pop(stale_key, None)
                    else:
                        st.error("All selected models failed to train. Check feature selection and target types.")

            # ---------------------------------------------------------------
            # STEP 4 & STEP 5: Evaluation Results + Live Single-Record Test
            # ---------------------------------------------------------------
            results = st.session_state.get("mod_results")
            if results and results["source_id"] == mod_source_id:
                st.divider()
                current_config_sig = (
                    mod_source_id,
                    target_col,
                    task,
                    tuple(sorted(selected_features)),
                )
                if results.get("config_sig") != current_config_sig:
                    st.warning(
                        f"Settings changed since the last training run. Results and predictions "
                        f"below still reflect `{results['target_col']}` ({results['task']}). "
                        "Click **Train & Evaluate Models** to update."
                    )

                res_task = results["task"]
                res_target = results["target_col"]
                leaderboard = results["leaderboard"]
                primary_metric = results["primary_metric"]
                best_row = leaderboard.iloc[0]

                st.markdown(f"#### 4. Evaluation Results — Target: `{res_target}` ({res_task})")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Best Model", str(best_row["Model"]))
                m2.metric(primary_metric, f"{best_row[primary_metric]:.4f}")
                if res_task == "Regression":
                    m3.metric("R2", f"{best_row['R2']:.4f}")
                else:
                    m3.metric("Weighted-F1", f"{best_row['Weighted-F1']:.4f}")
                m4.metric("Train / Test", f"{results['train_rows']:,} / {results['test_rows']:,}")

                if results["outliers_removed"] > 0:
                    st.caption(
                        f"Removed {results['outliers_removed']} outlier row(s) from the training split only."
                    )
                if results.get("clipped"):
                    st.caption(
                        f"Regression predictions clipped to [{results['clip_min']}, {results['clip_max']}]."
                    )
                active_feats = results["active_raw_features"]
                if len(active_feats) < len(results["trained_features"]):
                    st.caption(
                        f"Selected train-only active features ({len(active_feats)}): {', '.join(active_feats)}"
                    )

                st.dataframe(leaderboard, use_container_width=True)
                st.download_button(
                    label="Download Leaderboard CSV",
                    data=leaderboard.to_csv(index=False).encode("utf-8"),
                    file_name=f"{res_task.lower()}_{res_target}_leaderboard.csv",
                    mime="text/csv",
                    key="mod_download_leaderboard",
                )

                model_options = list(leaderboard["Model"])
                if st.session_state.get("mod_inspect_model") not in model_options:
                    st.session_state["mod_inspect_model"] = model_options[0]

                inspect_model = st.selectbox(
                    "Inspect Evaluation Charts for Model:",
                    options=model_options,
                    key="mod_inspect_model",
                )
                art = results["artifacts"][inspect_model]

                if res_task == "Regression":
                    y_t = art["y_test"]
                    y_p = art["y_pred"]
                    if len(y_t) > MAX_PLOT_POINTS:
                        rng = np.random.default_rng(42)
                        idx = rng.choice(len(y_t), size=MAX_PLOT_POINTS, replace=False)
                        y_t_plot, y_p_plot = y_t[idx], y_p[idx]
                    else:
                        y_t_plot, y_p_plot = y_t, y_p

                    c1, c2 = st.columns(2)
                    with c1:
                        min_v = float(min(y_t_plot.min(), y_p_plot.min()))
                        max_v = float(max(y_t_plot.max(), y_p_plot.max()))
                        fig_avp = px.scatter(
                            x=y_t_plot,
                            y=y_p_plot,
                            labels={"x": "Actual", "y": "Predicted"},
                            title=f"Actual vs Predicted — {inspect_model}",
                        )
                        fig_avp.add_trace(
                            go.Scatter(
                                x=[min_v, max_v],
                                y=[min_v, max_v],
                                mode="lines",
                                name="Ideal (y = x)",
                                line={"dash": "dash"},
                            )
                        )
                        st.plotly_chart(fig_avp, use_container_width=True)

                    with c2:
                        residuals = y_t_plot - y_p_plot
                        fig_res = px.scatter(
                            x=y_p_plot,
                            y=residuals,
                            labels={"x": "Predicted", "y": "Residual (Actual - Predicted)"},
                            title=f"Residual Plot — {inspect_model}",
                        )
                        fig_res.add_hline(y=0, line_dash="dash")
                        st.plotly_chart(fig_res, use_container_width=True)

                else:
                    class_names = results["class_names"]
                    c1, c2 = st.columns(2)
                    with c1:
                        fig_cm = px.imshow(
                            art["confusion_matrix"],
                            x=class_names,
                            y=class_names,
                            text_auto=True,
                            labels={"x": "Predicted Label", "y": "Actual Label", "color": "Count"},
                            title=f"Confusion Matrix — {inspect_model}",
                        )
                        st.plotly_chart(fig_cm, use_container_width=True)

                    with c2:
                        y_proba = art.get("y_proba")
                        if y_proba is not None:
                            fig_roc = go.Figure()
                            y_t = art["y_test"]
                            if len(class_names) == 2 and len(np.unique(y_t)) == 2:
                                fpr, tpr, _ = roc_curve(y_t, y_proba[:, 1])
                                auc_val = roc_auc_score(y_t, y_proba[:, 1])
                                fig_roc.add_trace(
                                    go.Scatter(
                                        x=fpr,
                                        y=tpr,
                                        mode="lines",
                                        name=f"ROC (AUC = {auc_val:.3f})",
                                    )
                                )
                            elif len(class_names) > 2:
                                y_bin = label_binarize(y_t, classes=list(range(len(class_names))))
                                for cls_idx, cls_name in enumerate(class_names):
                                    col_y = y_bin[:, cls_idx]
                                    if col_y.sum() > 0 and (1 - col_y).sum() > 0:
                                        fpr, tpr, _ = roc_curve(col_y, y_proba[:, cls_idx])
                                        auc_val = roc_auc_score(col_y, y_proba[:, cls_idx])
                                        fig_roc.add_trace(
                                            go.Scatter(
                                                x=fpr,
                                                y=tpr,
                                                mode="lines",
                                                name=f"{cls_name} (AUC = {auc_val:.3f})",
                                            )
                                        )
                            fig_roc.add_trace(
                                go.Scatter(
                                    x=[0, 1],
                                    y=[0, 1],
                                    mode="lines",
                                    name="Random Baseline",
                                    line={"dash": "dash"},
                                )
                            )
                            fig_roc.update_layout(
                                title=f"ROC Curve — {inspect_model}",
                                xaxis_title="False Positive Rate",
                                yaxis_title="True Positive Rate",
                            )
                            st.plotly_chart(fig_roc, use_container_width=True)
                        else:
                            st.info("ROC curve is unavailable for this model or test split.")

                imp_df = art.get("feature_importance")
                if imp_df is not None and not imp_df.empty:
                    top_imp = imp_df.head(20)
                    fig_imp = px.bar(
                        top_imp,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        title=f"Top Feature Importances — {inspect_model}",
                    )
                    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Selected model does not expose native feature importances or coefficients.")

                # -----------------------------------------------------------
                # STEP 5: Interactive Live Target Prediction
                # -----------------------------------------------------------
                st.divider()
                st.markdown(f"#### 5. Predict `{res_target}` (Test With Your Own Feature Values)")

                if st.session_state.get("mod_pred_model") not in model_options:
                    st.session_state["mod_pred_model"] = model_options[0]

                pred_top_c1, pred_top_c2 = st.columns([2, 2])
                with pred_top_c1:
                    pred_model_name = st.selectbox(
                        "Model for Prediction:",
                        options=model_options,
                        key="mod_pred_model",
                    )

                trained_features = results["trained_features"]
                active_features = results["active_raw_features"]
                hidden_count = len(trained_features) - len(active_features)

                show_all_pred_features = False
                if hidden_count > 0:
                    with pred_top_c2:
                        st.write("")
                        st.write("")
                        show_all_pred_features = st.checkbox(
                            f"Show all {len(trained_features)} trained features "
                            f"(+{hidden_count} filtered-out)",
                            key="mod_show_all_pred_features",
                        )
                    st.caption(
                        f"Entering values for {len(active_features)} active feature(s). "
                        f"Any hidden filtered-out column(s) are auto-filled with training medians/modes."
                    )

                fields_to_render = trained_features if show_all_pred_features else active_features
                feature_schema = results["feature_schema"]
                run_id = results["run_id"]

                with st.form("mod_predict_form"):
                    user_inputs: dict = {}
                    n_cols = 3
                    grid_cols = st.columns(n_cols)

                    for i, feat in enumerate(fields_to_render):
                        meta = feature_schema[feat]
                        widget_key = f"pred_{run_id}_{feat}"
                        with grid_cols[i % n_cols]:
                            if meta["kind"] == "binary":
                                options = meta["options"]
                                user_inputs[feat] = st.selectbox(
                                    feat,
                                    options=options,
                                    index=options.index(meta["default"]),
                                    help="Binary feature (0 / 1)",
                                    key=widget_key,
                                )
                            elif meta["kind"] == "numeric":
                                if meta["is_int"]:
                                    user_inputs[feat] = st.number_input(
                                        feat,
                                        value=int(meta["default"]),
                                        step=1,
                                        help=f"Train range: {meta['min']} to {meta['max']}",
                                        key=widget_key,
                                    )
                                else:
                                    user_inputs[feat] = st.number_input(
                                        feat,
                                        value=float(meta["default"]),
                                        step=float(meta["step"]),
                                        format=meta["fmt"],
                                        help=f"Train range: {meta['min']} to {meta['max']}",
                                        key=widget_key,
                                    )
                            else:
                                options = meta["options"]
                                user_inputs[feat] = st.selectbox(
                                    feat,
                                    options=options,
                                    index=0,
                                    key=widget_key,
                                )

                    submitted = st.form_submit_button(
                        f"Predict {res_target}",
                        type="primary",
                        use_container_width=True,
                    )

                if submitted:
                    try:
                        pred_pipe = results["artifacts"][pred_model_name]["pipeline"]
                        input_df = build_prediction_dataframe(
                            trained_features=trained_features,
                            schema=feature_schema,
                            user_inputs=user_inputs,
                        )
                        raw_pred = pred_pipe.predict(input_df)[0]

                        if res_task == "Regression":
                            raw_val = float(raw_pred)
                            was_clipped = False
                            final_val = raw_val
                            if results.get("clipped"):
                                final_val = float(
                                    np.clip(raw_val, results["clip_min"], results["clip_max"])
                                )
                                was_clipped = not np.isclose(final_val, raw_val)
                            st.session_state["mod_last_prediction"] = {
                                "run_id": run_id,
                                "task": "Regression",
                                "target_col": res_target,
                                "model_name": pred_model_name,
                                "final_val": final_val,
                                "raw_val": raw_val,
                                "was_clipped": was_clipped,
                                "input_df": input_df[fields_to_render].copy(),
                            }
                        else:
                            pred_idx = int(raw_pred)
                            cls_names = results["class_names"]
                            pred_label = (
                                cls_names[pred_idx]
                                if 0 <= pred_idx < len(cls_names)
                                else str(pred_idx)
                            )
                            proba_dict = None
                            if hasattr(pred_pipe, "predict_proba"):
                                try:
                                    probs = pred_pipe.predict_proba(input_df)[0]
                                    if len(probs) == len(cls_names):
                                        proba_dict = {
                                            cls_names[j]: float(probs[j])
                                            for j in range(len(cls_names))
                                        }
                                except Exception:
                                    proba_dict = None
                            st.session_state["mod_last_prediction"] = {
                                "run_id": run_id,
                                "task": "Classification",
                                "target_col": res_target,
                                "model_name": pred_model_name,
                                "pred_label": pred_label,
                                "proba_dict": proba_dict,
                                "input_df": input_df[fields_to_render].copy(),
                            }
                    except Exception:
                        st.error(
                            "Prediction failed for the provided input values. "
                            "Verify feature entries and try again."
                        )

                last_pred = st.session_state.get("mod_last_prediction")
                if last_pred and last_pred.get("run_id") == run_id:
                    if last_pred["task"] == "Regression":
                        t_stats = results.get("target_stats", {})
                        t_mean = t_stats.get("mean")
                        pm1, pm2, pm3 = st.columns(3)
                        delta_str = (
                            f"{last_pred['final_val'] - t_mean:+.2f} vs train avg ({t_mean:.2f})"
                            if t_mean is not None
                            else None
                        )
                        pm1.metric(
                            f"Predicted {last_pred['target_col']}",
                            f"{last_pred['final_val']:.2f}",
                            delta=delta_str,
                        )
                        pm2.metric("Model Used", last_pred["model_name"])
                        if t_stats:
                            pm3.metric(
                                "Train Target Range",
                                f"{t_stats['min']:.2f} – {t_stats['max']:.2f}",
                            )
                        if last_pred["was_clipped"]:
                            st.caption(
                                f"Raw unclipped prediction was {last_pred['raw_val']:.2f}, "
                                f"clipped to [{results['clip_min']}, {results['clip_max']}]."
                            )
                    else:
                        pm1, pm2, pm3 = st.columns(3)
                        pm1.metric(
                            f"Predicted {last_pred['target_col']}",
                            str(last_pred["pred_label"]),
                        )
                        pm2.metric("Model Used", last_pred["model_name"])
                        proba_dict = last_pred.get("proba_dict")
                        if proba_dict:
                            top_prob = max(proba_dict.values()) * 100.0
                            pm3.metric("Confidence", f"{top_prob:.2f}%")
                            prob_df = pd.DataFrame({
                                "Class": list(proba_dict.keys()),
                                "Probability (%)": [v * 100.0 for v in proba_dict.values()],
                            }).sort_values("Probability (%)", ascending=True)
                            fig_prob = px.bar(
                                prob_df,
                                x="Probability (%)",
                                y="Class",
                                orientation="h",
                                text_auto=".2f",
                                title=f"Class Probabilities — {last_pred['target_col']}",
                                range_x=[0, 100],
                            )
                            st.plotly_chart(fig_prob, use_container_width=True)

                    with st.expander("View Submitted Feature Values", expanded=False):
                        st.dataframe(last_pred["input_df"], use_container_width=True)

else:
    st.info("Please upload a CSV file to begin preprocessing, visualization, modeling, and live prediction.")