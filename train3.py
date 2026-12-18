# src/mmm_pipeline/train.py
"""
Trainer step for the MMM framework.

Loads data, splits train/test, builds a multi-dimensional PyMC-Marketing MMM from config,
fits it, optionally calibrates the saturation beta ("entropy") priors against target ROI,
and saves / logs / uploads artifacts.

Every tunable value comes from the step config (configs/training.yaml). The DEFAULT_*
constants below are the only fallbacks, used for optional keys, and are kept in one place.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pymc_marketing.mmm import (
    DelayedAdstock,
    GeometricAdstock,
    LogisticSaturation,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm.additive_effect import LinearTrendEffect
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.multidimensional import MMM
from pymc_marketing.prior import Prior

from job_framework.mmm_pipeline.base import PipelineStep, StepResult, get_logger


# ----------------------------------------------------------------------------
# Fallbacks for optional config keys (override any of them in the YAML)
# ----------------------------------------------------------------------------
DEFAULT_FUNCTION_MAPPER: Dict[str, Dict[str, Any]] = {
    "saturation": {"logistic": LogisticSaturation},
    "adstock": {
        "geometric": GeometricAdstock,
        "delayed": DelayedAdstock,
        "weibullpdf": WeibullPDFAdstock,
        "weibullcdf": WeibullCDFAdstock,
    },
}

DEFAULT_ARTIFACT_NAMES: Dict[str, str] = {
    "model": "model.nc",
    "X_train": "X_train.parquet",
    "X_test": "X_test.parquet",
    "y_train": "y_train.parquet",
    "y_test": "y_test.parquet",
    "saturation_plot": "saturation_curves.png",
    "roi_history": "roi_calibration_history.csv",
    "calibrated_priors": "entropy_priors_calibrated.json",
    "contributions": "contributions_iter_{iteration}.csv",
}

DEFAULT_SCALING: Dict[str, Any] = {
    "channel": {"method": "max", "dims": []},
    "target": {"method": "max", "dims": []},
}

DEFAULT_CONTRIBUTION_VARS: List[str] = [
    "channel_contribution",
    "control_contribution",
    "intercept_contribution",
    "yearly_seasonality_contribution",
]

DEFAULT_TREND: Dict[str, Any] = {
    "enabled": False,
    "n_changepoints": 5,
    "include_intercept": False,
    "prefix": "trend",
    "priors": {},
}

DEFAULT_SATURATION_PLOT: Dict[str, Any] = {
    "enabled": True,
    "width_per_col": 8,
    "height_per_row": 4,
    "original_scale": True,
    "dpi": 300,
}

DEFAULT_SPEND_SHARE_PARAMS: Dict[str, Any] = {
    "alpha": 1.0,            # exponent on spend share
    "beta": 1.0,             # multiplier
    "min_sigma": 1e-3,       # floor
    "lookback_window": None,  # number of most recent dates to use; None = whole train period
}

DEFAULT_ROI_CALIBRATION: Dict[str, Any] = {
    "enabled": False,
    # target ROI file: long format, one row per channel
    "target_roi_path": None,
    "channel_col": "channel",
    "roi_col": "target_roi",
    # evaluation window (inclusive, on date_column); must lie inside the training period
    "period_start": None,
    "period_end": None,
    # acceptable band: target * (1 - lower_pct/100) .. target * (1 + upper_pct/100)
    "lower_tolerance_pct": 20.0,
    "upper_tolerance_pct": 30.0,
    # gap_pct = |model_roi - target| / |target| * 100. First tier whose max_gap_pct >= gap is used;
    # max_gap_pct null = everything larger.
    "decrease_tiers": [            # model ROI above band -> shrink entropy prior
        {"max_gap_pct": 60, "multiplier": 0.8},
        {"max_gap_pct": 100, "multiplier": 0.6},
        {"max_gap_pct": None, "multiplier": 0.4},
    ],
    "increase_tiers": [            # model ROI below band -> widen entropy prior
        {"max_gap_pct": 40, "multiplier": 1.2},
        {"max_gap_pct": 60, "multiplier": 1.4},
        {"max_gap_pct": None, "multiplier": 1.6},
    ],
    "max_iterations": 10,
    "min_sigma": 1e-4,
    "max_sigma": 1.0,
    "roi_statistic": "mean",        # "mean" or "median" over posterior draws
    "contribution_var": "channel_contribution_original_scale",
    # optional {dim_value_list} filters, e.g. cost_filter: {Property_Type: [Comparable]}
    "revenue_filter": {},
    "cost_filter": {},
    # per-iteration long export (date, dim, variable, incremental_revenue, cost, media_channel_ind)
    "export_contributions": True,
    "export_variables": [
        "channel_contribution_original_scale",
        "control_contribution_original_scale",
        "intercept_contribution_original_scale",
        "yearly_seasonality_contribution_original_scale",
    ],
    "calibrated_ref_suffix": "_roi_calibrated",
    "calibration_output_s3_prefix": None,
}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _merged(defaults: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(defaults)
    out.update(copy.deepcopy(override or {}))
    return out


def _as_dims(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def _is_s3(path: Any) -> bool:
    return isinstance(path, str) and path.startswith("s3://")


def _split_s3(uri: str) -> Tuple[str, str]:
    bucket, key = uri.replace("s3://", "", 1).split("/", 1)
    return bucket, key


def parse_prior(data: Any) -> Any:
    """Turn a {dist: ..., ...} dict (possibly nested) into a Prior. Never mutates the input."""
    if not isinstance(data, dict) or "dist" not in data:
        return data
    params = dict(data)
    dist = params.pop("dist")
    kwargs = {}
    for key, val in params.items():
        kwargs[key] = _as_dims(val) if key == "dims" else parse_prior(val)
    return Prior(dist, **kwargs)


def parse_prior_dict(priors: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {k: parse_prior(v) for k, v in (priors or {}).items()}


# ----------------------------------------------------------------------------
# Step
# ----------------------------------------------------------------------------
class TrainerStep(PipelineStep):
    """
    Config keys (see configs/training.yaml for a full example):

    Required: data_path (or injected data_df), date_column, train_test_split_date, sales_col,
              cost_columns, model_config.{adstock.type, saturation.type, lmax, yearly_seasonality}
    Optional: base_dir, dim_column, control_columns, target_col, fill_na_value,
              data_start_date, data_end_date, sampler_config, random_seed, pytensor_mode,
              model_config.{priors, scaling, trend, contribution_variables, time_varying_*},
              roi_calibration, plots, artifact_names, load_model, model_input_path,
              output_local_dir, output_model_s3, experiment
    """

    def __init__(
        self,
        config: Dict[str, Any],
        mmm_cls: Optional[Any] = None,
        experiment: Optional[Any] = None,
        function_mapper: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        super().__init__(config)
        self.logger = get_logger(self.__class__.__name__)
        self.logger.info(config)

        # paths
        self.base_dir: str = config.get("base_dir") or os.getcwd()
        self.data_path: Optional[str] = config.get("data_path")
        self.data_df: Optional[pd.DataFrame] = config.get("data_df")

        # columns
        self.date_column: str = self._require(config, "date_column")
        self.sales_col: str = self._require(config, "sales_col")
        self.target_col: str = config.get("target_col", "y")
        self.dim_column: Optional[str] = config.get("dim_column") or None
        self.cost_columns: List[str] = list(self._require(config, "cost_columns"))
        self.control_columns: List[str] = list(config.get("control_columns") or [])
        self.fill_na_value: Any = config.get("fill_na_value")  # None = leave NaNs alone

        # dates
        self.train_test_split_date = pd.to_datetime(self._require(config, "train_test_split_date"))
        self.data_start_date = self._optional_date(config.get("data_start_date"))
        self.data_end_date = self._optional_date(config.get("data_end_date"))

        # model / sampler
        self.model_config: Dict[str, Any] = copy.deepcopy(config.get("model_config") or {})
        self.sampler_config: Dict[str, Any] = dict(config.get("sampler_config") or {})
        self.random_seed: Optional[int] = config.get("random_seed")
        self.scaling = self._scaling_config()
        self.trend_cfg = _merged(DEFAULT_TREND, self.model_config.get("trend"))
        self.contribution_vars: List[str] = list(
            self.model_config.get("contribution_variables", DEFAULT_CONTRIBUTION_VARS)
        )

        if config.get("pytensor_mode"):
            import pytensor
            pytensor.config.mode = config["pytensor_mode"]

        # outputs
        self.load_model: bool = bool(config.get("load_model", False))
        self.model_input_path: Optional[str] = config.get("model_input_path") or None
        self.output_local_dir: str = self._resolve_path(self._require(config, "output_local_dir"))
        self.output_model_s3: Optional[str] = config.get("output_model_s3") or None
        self.artifact_names = _merged(DEFAULT_ARTIFACT_NAMES, config.get("artifact_names"))
        self.saturation_plot_cfg = _merged(
            DEFAULT_SATURATION_PLOT, (config.get("plots") or {}).get("saturation_curves")
        )

        # ROI calibration
        self.roi_cfg = _merged(DEFAULT_ROI_CALIBRATION, config.get("roi_calibration"))
        self._entropy_override: Optional[Dict[str, float]] = None
        # channel order of the model's "channel" coord, learned from the first build
        # (PyMC-Marketing sorts channels, so it can differ from cost_columns)
        self._channel_order: Optional[List[str]] = None
        self.calibration_history: Optional[pd.DataFrame] = None

        # injectables
        self.mmm_cls = mmm_cls or MMM
        self.experiment = experiment or config.get("experiment")
        self.function_mapper = function_mapper or DEFAULT_FUNCTION_MAPPER

        # runtime state
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.spend_shares: Optional[pd.Series] = None
        self.mmm: Optional[Any] = None
        self.idata: Optional[Any] = None
        self._s3_client = None

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(config)

    # ----------------------
    # Config / IO helpers
    # ----------------------
    @staticmethod
    def _require(config: Dict[str, Any], key: str) -> Any:
        val = config.get(key)
        if val is None or (isinstance(val, (str, list)) and len(val) == 0):
            raise ValueError(f"Config key '{key}' is required")
        return val

    @staticmethod
    def _optional_date(value: Any):
        return pd.to_datetime(value) if value not in (None, "") else None

    def _scaling_config(self) -> Dict[str, Any]:
        raw = _merged(DEFAULT_SCALING, self.model_config.get("scaling"))
        return {k: {**v, "dims": _as_dims(v.get("dims"))} for k, v in raw.items()}

    def _resolve_path(self, path: Optional[str]) -> Optional[str]:
        """Relative local paths are resolved against base_dir; S3 and absolute paths are untouched."""
        if not path or _is_s3(path) or os.path.isabs(path):
            return path
        return os.path.join(self.base_dir, path)

    def _get_s3_client(self):
        if self._s3_client is None:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError("boto3 is required for S3 access but is not installed.") from exc
            self._s3_client = boto3.client("s3")
        return self._s3_client

    def _upload_to_s3(self, local_path: str, s3_uri: str) -> None:
        bucket, key = _split_s3(s3_uri)
        self._get_s3_client().upload_file(local_path, bucket, key)
        self.logger.info("Uploaded %s to %s", local_path, s3_uri)

    def _read_table(self, path: str) -> pd.DataFrame:
        path = self._resolve_path(path)
        self.logger.info("Reading %s", path)
        if str(path).lower().endswith((".parquet", ".pq")):
            return pd.read_parquet(path)
        if str(path).lower().endswith(".csv"):
            return pd.read_csv(path)
        raise ValueError(f"Unsupported file type for {path} (use .parquet or .csv)")

    def _read_json(self, path: str) -> Dict[str, Any]:
        path = self._resolve_path(path)
        if _is_s3(path):
            bucket, key = _split_s3(path)
            body = self._get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
            return json.loads(body)
        with open(path, "r") as f:
            return json.load(f)

    def _ensure_output_dir(self) -> str:
        os.makedirs(self.output_local_dir, exist_ok=True)
        return self.output_local_dir

    def _artifact_path(self, name: str) -> str:
        return os.path.join(self._ensure_output_dir(), self.artifact_names[name])

    def _log_file(self, path: str, name: str) -> None:
        if not self.experiment:
            return
        try:
            self.experiment.log_file(path, name=name)
        except Exception:
            self.logger.exception("Failed to log %s (continuing)", name)

    def _log_metric(self, name: str, value: Any) -> None:
        if not self.experiment:
            return
        try:
            self.experiment.log_metric(name, value)
        except Exception:
            self.logger.exception("Failed to log metric %s (continuing)", name)

    # ----------------------
    # Data
    # ----------------------
    def load_and_split(self) -> None:
        """Load data (injected DataFrame or file), clean it, filter dates and split train/test."""
        self.logger.info("Loading data and splitting into train/test")
        if isinstance(self.data_df, pd.DataFrame):
            df = self.data_df.copy()
        elif self.data_path:
            df = self._read_table(self.data_path)
        else:
            raise ValueError("Provide data_path or inject data_df")

        # same cleaning for both input paths
        if self.sales_col not in df.columns:
            raise ValueError(f"sales_col '{self.sales_col}' not found in data columns")
        if self.sales_col != self.target_col:
            if self.target_col in df.columns:
                raise ValueError(f"target_col '{self.target_col}' already exists in data; pick another name")
            df = df.rename(columns={self.sales_col: self.target_col})
        if self.fill_na_value is not None:
            df = df.fillna(self.fill_na_value)

        required = [self.date_column, *self.cost_columns, *self.control_columns]
        if self.dim_column:
            required.append(self.dim_column)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Columns missing from data: {missing}")

        df[self.date_column] = pd.to_datetime(df[self.date_column])
        if self.data_start_date is not None:
            df = df[df[self.date_column] >= self.data_start_date]
        if self.data_end_date is not None:
            df = df[df[self.date_column] <= self.data_end_date]

        mask = df[self.date_column] <= self.train_test_split_date
        self.train_df = df.loc[mask].reset_index(drop=True)
        self.test_df = df.loc[~mask].reset_index(drop=True)
        if self.train_df.empty:
            raise ValueError("Training set is empty; check train_test_split_date / data_start_date")
        if self.test_df.empty:
            self.logger.warning(
                "Test set is empty: no rows after train_test_split_date=%s (data_end_date=%s)",
                self.train_test_split_date.date(),
                self.data_end_date.date() if self.data_end_date is not None else None,
            )

        self.X_train = self.train_df.drop(columns=[self.target_col])
        self.X_test = self.test_df.drop(columns=[self.target_col])
        self.y_train = self.train_df[self.target_col]
        self.y_test = self.test_df[self.target_col]

        # spend shares in the same order as cost_columns (= model channel order)
        spend = self.X_train[self.cost_columns].sum()
        self.spend_shares = spend / spend.sum() if spend.sum() > 0 else spend * 0.0

        self.logger.info("Loaded data: train rows=%d test rows=%d", len(self.train_df), len(self.test_df))

    def fix_dtypes(self) -> None:
        """Cast pandas nullable ints to numpy int64 (PyMC can't handle Int64/Int32). Run before build."""
        def cast(obj):
            if isinstance(obj, pd.DataFrame):
                for col in obj.select_dtypes(include=["Int64", "Int32"]).columns:
                    obj[col] = obj[col].astype("int64")
            elif isinstance(obj, pd.Series) and str(obj.dtype) in ("Int64", "Int32"):
                obj = obj.astype("int64")
            return obj

        for attr in ("X_train", "X_test", "y_train", "y_test", "train_df", "test_df"):
            setattr(self, attr, cast(getattr(self, attr)))

    # ----------------------
    # Entropy (beta) priors
    # ----------------------
    def load_entropy_priors(self, path: str) -> Dict[str, Any]:
        return self._read_json(path)

    def _spend_share_sigmas(self, params: Dict[str, Any]) -> Dict[str, float]:
        """sigma_c = max((share_c ** alpha) * beta, min_sigma). Higher spend share -> wider prior."""
        p = _merged(DEFAULT_SPEND_SHARE_PARAMS, params)
        df = self.X_train
        window = p.get("lookback_window")
        if window:
            recent = np.sort(df[self.date_column].unique())[-int(window):]
            df = df[df[self.date_column].isin(recent)]
        spend = df[self.cost_columns].sum(axis=0)
        if spend.sum() <= 0:
            raise ValueError("Total spend is zero in the spend-share window; cannot build spend_share priors")
        share = spend / spend.sum()
        values = np.clip((share ** float(p["alpha"])) * float(p["beta"]), float(p["min_sigma"]), None)
        return {ch: float(values[ch]) for ch in self.cost_columns}

    def get_entropy_values(self, prior_ref: str, json_store: Dict[str, Any]) -> Dict[str, float]:
        """Return {channel: sigma} for prior_ref ("manual" or "spend_share")."""
        priors = json_store.get("priors", {})
        if prior_ref not in priors:
            raise ValueError(f"entropy_prior_ref '{prior_ref}' not found in JSON (available: {list(priors)})")
        block = priors[prior_ref]
        prior_type = block.get("type", "manual")

        if prior_type == "manual":
            channels = block["channels"]
            missing = set(self.cost_columns) - set(channels)
            if missing:
                raise ValueError(f"Missing entropy priors for channels: {sorted(missing)}")
            return {ch: float(channels[ch]) for ch in self.cost_columns}

        if prior_type == "spend_share":
            # JSON params, overridable from YAML saturation.spend_share_config
            yaml_override = (self.model_config.get("saturation") or {}).get("spend_share_config")
            return self._spend_share_sigmas(_merged(block.get("params", {}), yaml_override))

        raise ValueError(f"Unknown entropy prior type: {prior_type}")

    def _beta_sigma(self, values: Dict[str, float]) -> np.ndarray:
        """Sigma array for beta. Columns follow the model's channel coord order (learned on first build).
        Rows are identical across dim levels, so the dim coord order does not matter."""
        row = np.array([values[ch] for ch in self._sigma_channel_order()], dtype=float)
        if not self.dim_column:
            return row
        return np.tile(row, (self.X_train[self.dim_column].nunique(), 1))

    def resolve_entropy_priors(self, prior_ref: str, json_store: Dict[str, Any]) -> np.ndarray:
        values = self._entropy_override if self._entropy_override is not None else \
            self.get_entropy_values(prior_ref, json_store)
        return self._beta_sigma(values)

    # ----------------------
    # Model
    # ----------------------
    def _lookup(self, kind: str, name: str):
        cls = self.function_mapper.get(kind, {}).get(name)
        if cls is None:
            raise ValueError(f"Unknown {kind} type '{name}'. Options: {list(self.function_mapper.get(kind, {}))}")
        return cls

    def _model_dims(self) -> Tuple[str, ...]:
        return (self.dim_column,) if self.dim_column else ()

    def _sigma_channel_order(self) -> List[str]:
        return self._channel_order or list(self.cost_columns)

    def _model_channel_order(self) -> Optional[List[str]]:
        coords = getattr(getattr(self.mmm, "model", None), "coords", {}) or {}
        if "channel" not in coords:
            return None
        return [str(c) for c in coords["channel"]]

    def build_model(self) -> None:
        """Build the MMM. If the model orders channels differently from the beta sigma columns,
        remember the model's order and rebuild once so every sigma sits on its own channel."""
        self._build_once()
        model_order = self._model_channel_order()
        if model_order is None:
            self.logger.warning("Could not read model channel coords; assuming cost_columns order for beta sigmas")
            return
        if model_order == self._sigma_channel_order():
            return
        if sorted(model_order) != sorted(str(c) for c in self.cost_columns):
            raise RuntimeError(f"Model channels {model_order} do not match cost_columns {self.cost_columns}")
        self.logger.info("Model orders channels as %s; rebuilding with beta sigmas in that order", model_order)
        self._channel_order = model_order
        self._build_once()
        if self._model_channel_order() != self._sigma_channel_order():
            raise RuntimeError("Model channel order changed between builds; beta sigmas would be misaligned")

    def _build_once(self) -> None:
        """Build the MMM from model_config."""
        self.logger.info("Building MMM model")
        mc = self.model_config
        dims = self._model_dims()

        lmax = int(self._require(mc, "lmax"))
        yearly_seasonality = int(self._require(mc, "yearly_seasonality"))

        ads_cfg = self._require(mc, "adstock")
        adstock_obj = self._lookup("adstock", self._require(ads_cfg, "type"))(
            l_max=lmax, priors=parse_prior_dict(ads_cfg.get("priors"))
        )

        sat_cfg = self._require(mc, "saturation")
        sat_priors = parse_prior_dict(sat_cfg.get("priors"))
        json_path = sat_cfg.get("entropy_prior_source")
        prior_ref = sat_cfg.get("entropy_prior_ref")
        if json_path and prior_ref:
            sigma = self.resolve_entropy_priors(prior_ref, self.load_entropy_priors(json_path))
            sat_priors["beta"] = Prior("HalfNormal", sigma=sigma, dims=(*dims, "channel"))
        else:
            self.logger.warning("No entropy priors configured; using the library default beta prior")
        saturation_obj = self._lookup("saturation", self._require(sat_cfg, "type"))(priors=sat_priors)

        self.mmm = self.mmm_cls(
            model_config=parse_prior_dict(mc.get("priors")),
            sampler_config={"progressbar": self.sampler_config.get("progressbar", True)},
            date_column=self.date_column,
            saturation=saturation_obj,
            adstock=adstock_obj,
            channel_columns=self.cost_columns,
            control_columns=self.control_columns or None,
            yearly_seasonality=yearly_seasonality,
            target_column=self.target_col,
            time_varying_media=bool(mc.get("time_varying_media", False)),
            time_varying_intercept=bool(mc.get("time_varying_intercept", False)),
            dims=dims,
            scaling=self.scaling,
        )

        if self.trend_cfg.get("enabled"):
            trend = LinearTrend(
                priors=parse_prior_dict(self.trend_cfg.get("priors")),
                n_changepoints=int(self.trend_cfg["n_changepoints"]),
                include_intercept=bool(self.trend_cfg["include_intercept"]),
                dims=dims,
            )
            self.mmm.mu_effects.append(LinearTrendEffect(trend, prefix=self.trend_cfg["prefix"]))

        self.mmm.build_model(X=self.X_train, y=self.y_train)
        self._add_contribution_vars()

    def _add_contribution_vars(self) -> None:
        if not hasattr(self.mmm, "add_original_scale_contribution_variable"):
            return
        named = set(getattr(self.mmm.model, "named_vars", {}) or {})
        present = [v for v in self.contribution_vars if v in named]
        absent = [v for v in self.contribution_vars if v not in named]
        if absent:
            self.logger.warning("Contribution variables not in model, skipped: %s (model vars include: %s)",
                                absent, sorted(v for v in named if v.endswith("contribution")))
        if present:
            self.mmm.add_original_scale_contribution_variable(var=present)

    def _sampler_kwargs(self) -> Dict[str, Any]:
        kw = dict(self.sampler_config)
        kw.pop("random_seed", None)  # passed explicitly
        if not kw.get("nuts_sampler"):
            try:
                import nutpie  # noqa: F401
                kw["nuts_sampler"] = "nutpie"
            except ImportError:
                kw["nuts_sampler"] = "pymc"
        return kw

    def _fit_model(self):
        self.idata = self.mmm.fit(X=self.X_train, y=self.y_train, random_seed=self.random_seed,
                                  **self._sampler_kwargs())
        return self.idata

    # ----------------------
    # Train / save
    # ----------------------
    def train(self, skip_fit: bool = False) -> Dict[str, Any]:
        """Fit (unless skip_fit or load_model), save artifacts, log, plot and upload."""
        model_path = self._artifact_path("model")

        if self.load_model:
            input_path = self._resolve_path(self.model_input_path) or model_path
            self.logger.info("Loading model from %s", input_path)
            self.mmm = self.mmm_cls.load(input_path)
            self.idata = getattr(self.mmm, "idata", None)
        else:
            if not skip_fit:
                self.logger.info("Fitting model")
                self._fit_model()
            self.mmm.save(model_path)
            self.X_train.to_parquet(self._artifact_path("X_train"))
            self.X_test.to_parquet(self._artifact_path("X_test"))
            self.y_train.to_frame(name=self.target_col).to_parquet(self._artifact_path("y_train"))
            self.y_test.to_frame(name=self.target_col).to_parquet(self._artifact_path("y_test"))

        try:
            divergences = int(self.mmm.idata.sample_stats.diverging.sum().item())
        except Exception:
            divergences = None
        if os.path.exists(model_path):
            self._log_file(model_path, "model")
        if divergences is not None:
            self._log_metric("diverging", divergences)

        self._save_saturation_plot()

        if self.output_model_s3 and os.path.exists(model_path):
            try:
                self._upload_to_s3(model_path, self.output_model_s3)
            except Exception:
                self.logger.exception("Failed to upload model to S3 (continuing)")

        return {"model_local_path": model_path, "model_s3_path": self.output_model_s3, "diverging": divergences}

    def _save_saturation_plot(self) -> None:
        cfg = self.saturation_plot_cfg
        if not cfg.get("enabled"):
            return
        try:
            fig, _ = self.mmm.plot.saturation_curves_scatter(
                width_per_col=cfg["width_per_col"],
                height_per_row=cfg["height_per_row"],
                original_scale=cfg["original_scale"],
            )
            path = self._artifact_path("saturation_plot")
            fig.savefig(path, dpi=cfg["dpi"], bbox_inches="tight")
            plt.close(fig)
            self._log_file(path, "saturation_curves")
        except Exception:
            self.logger.exception("Failed to render saturation curves (continuing)")

    # ----------------------
    # ROI calibration
    # ----------------------
    def _load_target_roi(self) -> pd.Series:
        path = self.roi_cfg.get("target_roi_path")
        if not path:
            raise ValueError("roi_calibration.target_roi_path must be provided")
        ch_col, roi_col = self.roi_cfg["channel_col"], self.roi_cfg["roi_col"]
        tdf = self._read_table(path)
        for c in (ch_col, roi_col):
            if c not in tdf.columns:
                raise ValueError(f"Column '{c}' not in target ROI file (columns: {list(tdf.columns)})")

        tdf = tdf[[ch_col, roi_col]].dropna()
        tdf[ch_col] = tdf[ch_col].astype(str).str.strip()
        target = tdf.drop_duplicates(subset=ch_col, keep="last").set_index(ch_col)[roi_col].astype(float)

        absent = [c for c in self.cost_columns if c not in target.index]
        if absent:
            self.logger.warning("No target ROI for channels %s; they will not be calibrated", absent)
        non_pos = [c for c in self.cost_columns if c in target.index and target[c] <= 0]
        if non_pos:
            self.logger.warning("Target ROI <= 0 for %s; they will not be calibrated", non_pos)
        used = [c for c in self.cost_columns if c in target.index and target[c] > 0]
        if not used:
            raise ValueError("No cost_columns with a positive target ROI in the target ROI file")
        return target.loc[used]

    def _roi_period(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        start, end = self.roi_cfg.get("period_start"), self.roi_cfg.get("period_end")
        if not start or not end:
            raise ValueError("roi_calibration.period_start and period_end are required")
        start, end = pd.to_datetime(start), pd.to_datetime(end)
        if start > end:
            raise ValueError(f"roi_calibration.period_start {start.date()} is after period_end {end.date()}")
        dates = self.X_train[self.date_column]
        if not ((dates >= start) & (dates <= end)).any():
            raise ValueError(
                f"No training rows between {start.date()} and {end.date()} "
                f"(train covers {dates.min().date()} to {dates.max().date()}). "
                "Contributions only exist for the training period: move train_test_split_date "
                "after the ROI period or change the period."
            )
        if end > dates.max():
            self.logger.warning("ROI period ends after the last training date %s; only training weeks are used",
                                dates.max().date())
        return start, end

    def _date_dim(self, da) -> str:
        for name in (self.date_column, "date"):
            if name in da.dims:
                return name
        raise RuntimeError(f"No date dimension in {da.name} (dims: {da.dims})")

    def _filter_posterior(self, da, filters: Dict[str, Any]):
        for dim, vals in (filters or {}).items():
            if dim in da.dims:
                da = da.sel({dim: list(vals) if isinstance(vals, (list, tuple)) else [vals]})
            else:
                self.logger.warning("Filter dim '%s' not in %s; ignored", dim, da.name)
        return da

    def _compute_model_roi(self, period: Tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
        """Per channel: incremental revenue and spend inside the ROI period, and ROI = revenue / spend."""
        var = self.roi_cfg["contribution_var"]
        post = self.mmm.idata.posterior
        if var not in post:
            raise RuntimeError(f"'{var}' not in posterior; add it via model_config.contribution_variables")
        contrib = post[var]
        ddim = self._date_dim(contrib)
        dvals = pd.to_datetime(contrib[ddim].values)
        contrib = contrib.isel({ddim: np.where((dvals >= period[0]) & (dvals <= period[1]))[0]})
        contrib = self._filter_posterior(contrib, self.roi_cfg.get("revenue_filter"))

        total = contrib.sum(dim=[d for d in contrib.dims if d not in ("chain", "draw", "channel")])
        stat = self.roi_cfg["roi_statistic"]
        if stat not in ("mean", "median"):
            raise ValueError(f"roi_statistic must be 'mean' or 'median', got '{stat}'")
        total = getattr(total, stat)(dim=("chain", "draw"))
        revenue = pd.Series(np.asarray(total.values, dtype=float),
                            index=np.asarray(total["channel"].values).astype(str))

        x = self.X_train
        x = x[(x[self.date_column] >= period[0]) & (x[self.date_column] <= period[1])]
        for col, vals in (self.roi_cfg.get("cost_filter") or {}).items():
            if col not in x.columns:
                raise ValueError(f"cost_filter column '{col}' not in data")
            x = x[x[col].isin(vals if isinstance(vals, (list, tuple)) else [vals])]
        spend = x[self.cost_columns].sum()
        spend.index = spend.index.astype(str)
        spend = spend.reindex(revenue.index)

        return pd.DataFrame({"revenue": revenue, "spend": spend,
                             "model_roi": revenue / spend.replace(0, np.nan)})

    @staticmethod
    def _pick_multiplier(tiers: List[Dict[str, Any]], gap_pct: float) -> float:
        for tier in tiers:
            limit = tier.get("max_gap_pct")
            if limit is None or gap_pct <= float(limit):
                return float(tier["multiplier"])
        return float(tiers[-1]["multiplier"])

    def _validate_tiers(self) -> None:
        for key, ok in (("decrease_tiers", lambda m: 0 < m < 1), ("increase_tiers", lambda m: m > 1)):
            tiers = self.roi_cfg.get(key) or []
            if not tiers:
                raise ValueError(f"roi_calibration.{key} must have at least one tier")
            bad = [t for t in tiers if not ok(float(t["multiplier"]))]
            if bad:
                raise ValueError(f"roi_calibration.{key} has invalid multipliers: {bad}")
            limits = [t.get("max_gap_pct") for t in tiers]
            if None in limits[:-1] or limits[:-1] != sorted(limits[:-1]):
                raise ValueError(f"roi_calibration.{key}: max_gap_pct must ascend; only the last may be null")

    def _evaluate_and_adjust(self, target: pd.Series, roi_df: pd.DataFrame,
                             values: Dict[str, float]) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Compare ROI with the band and pick the multiplier tier for each off-band channel."""
        c = self.roi_cfg
        lo_pct, hi_pct = float(c["lower_tolerance_pct"]), float(c["upper_tolerance_pct"])
        min_s, max_s = float(c["min_sigma"]), float(c["max_sigma"])

        new_values = dict(values)
        rows = []
        for ch, tgt in target.items():
            roi = roi_df["model_roi"].get(ch, np.nan)
            lower, upper = tgt * (1 - lo_pct / 100.0), tgt * (1 + hi_pct / 100.0)
            gap_pct = abs(roi - tgt) / abs(tgt) * 100.0 if not pd.isna(roi) else np.nan
            mult = 1.0
            if pd.isna(roi):
                status = "no_roi"          # no spend in the period
            elif roi > upper and not np.isclose(roi, upper):
                status = "above"
                mult = self._pick_multiplier(c["decrease_tiers"], gap_pct)
            elif roi < lower and not np.isclose(roi, lower):
                status = "below"
                mult = self._pick_multiplier(c["increase_tiers"], gap_pct)
            else:
                status = "within"

            before = values[ch]
            after = float(np.clip(before * mult, min_s, max_s)) if mult != 1.0 else before
            if status in ("above", "below") and after == before:
                status += "_at_bound"      # prior already at min/max sigma, can't move further
            new_values[ch] = after
            rows.append({
                "channel": ch, "target_roi": tgt, "model_roi": roi, "lower": lower, "upper": upper,
                "gap_pct": gap_pct, "status": status, "multiplier": mult,
                "entropy_prior_before": before, "entropy_prior_after": after,
                "revenue": roi_df["revenue"].get(ch, np.nan), "spend": roi_df["spend"].get(ch, np.nan),
            })
            if status in ("above", "below"):
                self.logger.info("  %-22s ROI %.2f vs target %.2f [%.2f, %.2f] (%s, gap %.0f%%) -> prior %.6f x%.2f = %.6f",
                                 ch, roi, tgt, lower, upper, status, gap_pct, before, mult, after)
        return pd.DataFrame(rows), new_values

    def _export_contributions(self, iteration: int) -> Optional[str]:
        """Long table like the manual export: date, dim, variable, incremental_revenue, cost, media_channel_ind."""
        post = self.mmm.idata.posterior
        stat = self.roi_cfg["roi_statistic"]
        frames = []
        train_dates = np.sort(self.X_train[self.date_column].unique())
        for var in self.roi_cfg.get("export_variables") or []:
            if var not in post:
                continue
            da = getattr(post[var], stat)(dim=("chain", "draw"))
            ddim = next((n for n in (self.date_column, "date") if n in da.dims), None)
            if ddim is None:
                # time-invariant term (e.g. a non time-varying intercept): same value every week
                da = da.expand_dims({self.date_column: train_dates})
                ddim = self.date_column
            label = next((d for d in ("channel", "control") if d in da.dims), None)
            keep = [ddim] + ([self.dim_column] if self.dim_column in da.dims else []) + ([label] if label else [])
            extra = [d for d in da.dims if d not in keep]
            if extra:
                da = da.sum(dim=extra)
            df = da.to_dataframe(name="incremental_revenue").reset_index()
            df = df.rename(columns={ddim: self.date_column, **({label: "variable"} if label else {})})
            if not label:
                df["variable"] = var.replace("_contribution_original_scale", "")
            frames.append(df[[c for c in [self.date_column, self.dim_column, "variable", "incremental_revenue"]
                              if c and c in df.columns]])
        if not frames:
            self.logger.warning("No export_variables found in posterior; contribution export skipped")
            return None

        out = pd.concat(frames, ignore_index=True)
        out[self.date_column] = pd.to_datetime(out[self.date_column])
        id_cols = [self.date_column] + ([self.dim_column] if self.dim_column else [])
        cost = self.X_train.melt(id_vars=id_cols, value_vars=self.cost_columns,
                                 var_name="variable", value_name="cost")
        cost = cost.groupby(id_cols + ["variable"], as_index=False)["cost"].sum()
        out = out.merge(cost, on=id_cols + ["variable"], how="left")
        out["media_channel_ind"] = out["variable"].isin(self.cost_columns).astype(int)

        path = os.path.join(self._ensure_output_dir(),
                            self.artifact_names["contributions"].format(iteration=iteration))
        out.to_csv(path, index=False)
        return path

    def run_roi_calibration(self) -> Dict[str, Any]:
        """Fit -> ROI for the period vs target band -> scale entropy priors of off-band channels by tier -> refit.
        Stops when every channel is within the band, nothing can move any more, or max_iterations is hit.
        The best iteration (fewest off-band channels, then lowest mean gap %) is kept."""
        self._validate_tiers()
        max_iter = int(self.roi_cfg["max_iterations"])
        target = self._load_target_roi()
        period = self._roi_period()

        sat_cfg = self.model_config.get("saturation") or {}
        json_path, prior_ref = sat_cfg.get("entropy_prior_source"), sat_cfg.get("entropy_prior_ref")
        if not (json_path and prior_ref):
            raise ValueError("ROI calibration needs saturation.entropy_prior_source and entropy_prior_ref")
        json_store = self.load_entropy_priors(json_path)
        values = self.get_entropy_values(prior_ref, json_store)

        history: List[pd.DataFrame] = []
        exports: List[str] = []
        best: Optional[Dict[str, Any]] = None
        converged, stop_reason = False, "max_iterations"

        for it in range(1, max_iter + 1):
            self.logger.info("=== ROI calibration iteration %d/%d (period %s to %s) ===",
                             it, max_iter, period[0].date(), period[1].date())
            self._entropy_override = dict(values)
            self.build_model()
            self._fit_model()

            if self.roi_cfg.get("export_contributions"):
                try:
                    p = self._export_contributions(it)
                    if p:
                        exports.append(p)
                except Exception:
                    self.logger.exception("Contribution export failed for iteration %d (continuing)", it)

            report, next_values = self._evaluate_and_adjust(target, self._compute_model_roi(period), values)
            report.insert(0, "iteration", it)
            history.append(report)

            n_off = int(report["status"].str.startswith(("above", "below")).sum())
            mean_gap = float(report["gap_pct"].mean(skipna=True))
            self.logger.info("Iteration %d: %d/%d channels outside band, mean gap %.1f%%",
                             it, n_off, len(report), mean_gap)
            self._log_metric("roi_channels_off_target", n_off)

            score = (n_off, mean_gap)
            if best is None or score < best["score"]:
                best = {"score": score, "iteration": it, "mmm": self.mmm, "idata": self.idata,
                        "values": dict(values), "n_off": n_off}

            if n_off == 0:
                converged, stop_reason = True, "all_within_band"
                self.logger.info("All channels within band at iteration %d", it)
                break
            if next_values == values:
                stop_reason = "priors_at_bounds"
                self.logger.warning("Off-band channels are all at min/max sigma; stopping")
                break
            if it == max_iter:
                self.logger.warning("Max iterations reached; keeping best iteration %d (%d channels off band)",
                                    best["iteration"], best["n_off"])
                break
            values = next_values

        self.mmm, self.idata = best["mmm"], best["idata"]
        self._entropy_override = best["values"]
        self.calibration_history = pd.concat(history, ignore_index=True)

        history_path = self._artifact_path("roi_history")
        self.calibration_history.to_csv(history_path, index=False)

        # calibrated priors go in as a NEW ref in a copy of the JSON store; the original file is untouched
        calibrated_ref = f"{prior_ref}{self.roi_cfg['calibrated_ref_suffix']}"
        json_store.setdefault("priors", {})[calibrated_ref] = {
            "type": "manual",
            "channels": {ch: best["values"][ch] for ch in self.cost_columns},
            "calibration": {
                "source_ref": prior_ref, "best_iteration": best["iteration"],
                "iterations_run": len(history), "converged": converged, "stop_reason": stop_reason,
                "period_start": str(period[0].date()), "period_end": str(period[1].date()),
            },
        }
        priors_path = self._artifact_path("calibrated_priors")
        with open(priors_path, "w") as f:
            json.dump(json_store, f, indent=2)

        outputs = [history_path, priors_path, *exports]
        s3_prefix = self.roi_cfg.get("calibration_output_s3_prefix")
        if s3_prefix:
            prefix = s3_prefix.rstrip("/") + "/"
            for p in outputs:
                try:
                    self._upload_to_s3(p, prefix + os.path.basename(p))
                except Exception:
                    self.logger.exception("Failed to upload %s to S3 (continuing)", p)
        for p in outputs:
            self._log_file(p, os.path.splitext(os.path.basename(p))[0])

        artifacts = self.train(skip_fit=True)
        artifacts.update({
            "roi_converged": converged,
            "roi_stop_reason": stop_reason,
            "roi_iterations_run": len(history),
            "roi_best_iteration": best["iteration"],
            "roi_channels_off_target": best["n_off"],
            "calibrated_priors_path": priors_path,
            "calibrated_prior_ref": calibrated_ref,
            "calibration_history_path": history_path,
            "contribution_exports": exports,
        })
        return artifacts

    # ----------------------
    # PipelineStep.run
    # ----------------------
    def run(self) -> StepResult:
        try:
            if isinstance(self.config.get("data_df"), pd.DataFrame):
                self.data_df = self.config["data_df"]

            self.load_and_split()
            self.fix_dtypes()  # before the model sees the data

            roi_on = bool(self.roi_cfg.get("enabled"))
            if roi_on and not self.load_model:
                artifacts = self.run_roi_calibration()
            else:
                if roi_on:
                    self.logger.warning("ROI calibration skipped because load_model is True")
                if not self.load_model:
                    self.build_model()
                artifacts = self.train()

            return StepResult(success=True, artifacts=artifacts)
        except Exception as exc:
            self.logger.exception("TrainerStep failed: %s", exc)
            raise
