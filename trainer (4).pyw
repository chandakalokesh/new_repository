# src/mmm_pipeline/train.py
"""
Trainer step adapted to the MMM framework (train.py).

This implements the logic you supplied (load_and_split, build_model, fix_dtypes, train, run)
but wrapped as a PipelineStep that reads options from a config dictionary and supports
injection of dependencies for testing (mmm class, function mappers, experiment logger).

Place this file at: src/mmm_pipeline/train.py
"""
from __future__ import annotations

import os
import tempfile
import logging
from typing import Any, Dict, List, Optional

import pandas as pd
import matplotlib.pyplot as plt
import json
import copy

# optional dependencies
try:
    import arviz as az
except Exception:
    az = None

from job_framework.mmm_pipeline.base import PipelineStep, StepResult, get_logger

import yaml

import warnings

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder

from pymc_marketing.mmm.additive_effect import LinearTrendEffect
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.multidimensional import (
    MMM,
    MultiDimensionalBudgetOptimizerWrapper,
)

from pymc_marketing.metrics import crps
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, DelayedAdstock, WeibullCDFAdstock, WeibullPDFAdstock
from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation
from pymc_marketing.mmm.utils import apply_sklearn_transformer_across_dim
from pymc_marketing.prior import Prior
from pymc_marketing.mmm.evaluation import compute_summary_metrics
import scipy.stats as stats
from typing import Dict, Any
from pymc_marketing.prior import Prior

import sagemaker
# from sagemaker.experiments import Experiment, Run
import boto3
import pytensor
pytensor.config.mode = "NUMBA"
import time
import pandas as pd



class TrainerStep(PipelineStep):
    """
    Trainer step implementing the provided notebook logic.

    Expected config keys (examples):
      - data_path: path to parquet file (optional if data_df provided)
      - date_column: name of date column (string)
      - train_test_split_date: split date (string or pd.Timestamp)
      - cost_columns: list of media cost column names
      - control_columns: list of control column names (optional)
      - sales_col: target column name (default 'y')
      - model_config: dict of model priors and options
      - sampler_config: dict (passed to mmm.fit)
      - function_mapper: dict mapping 'saturation' and 'adstock' names -> callables/classes
      - random_seed: int
      - load_model: bool (if True, load existing model)
      - model_input_path: path to load model when load_model True
      - output_local_dir: directory to save artifacts (default ./temp)
      - output_model_s3: optional s3 path to upload saved model (requires boto3)
      - experiment: optional experiment object with log_file and log_metric methods
    """

    def __init__(self, config: Dict[str, Any], mmm_cls: Optional[Any] = None, experiment: Optional[Any] = None):
        super().__init__(config)
        self.logger = get_logger(self.__class__.__name__)

        self.logger.info(config)

        # config-backed attributes (with defaults)
        self.data_path: Optional[str] = config.get("data_path")
        self.data_df: Optional[pd.DataFrame] = config.get("data_df")
        self.control_columns: List[str] = config.get("control_columns", [])
        self.date_column: str = config.get("date_column", "date")
        self.dim_column: str = config.get("dim_column", "dim_column")
        split_date = config.get("train_test_split_date")
        self.train_test_split_date = pd.to_datetime(split_date) if split_date is not None else None
        self.cost_columns: List[str] = config.get("cost_columns", [])
        self.experiment_name: Optional[str] = config.get("experiment_name")
        self.trial_name: Optional[str] = config.get("trial_name")
        self.model_config: Dict[str, Any] = dict(config.get("model_config", {}) or {})
        self.sampler_config: Dict[str, Any] = dict(config.get("sampler_config", {}) or {})
        self.hdi_prob: float = float(config.get("hdi_prob", 0.94))
        self.random_seed: Optional[int] = config.get("random_seed", 42)
        self.sales_col: str = config.get("sales_col", "y")
        self.target_col = 'y'
        self.S3_BUCKET: str = config.get("S3_BUCKET", "cde-pci-train")
        self.S3_BASE_PATH: str = config.get("S3_BASE_PATH", "citizen_data/transient/advanced_analytics/lokesh/MMM_US/Modelling_Tracker/")
        self.load_model: bool = bool(config.get("load_model", False))
        self.model_input_path: Optional[str] = config.get("model_input_path")
        self.output_local_dir: str = config.get("output_local_dir", "./temp")
        self.output_model_s3: Optional[str] = config.get("output_model_s3")

        # ROI calibration (validate model ROI vs targeted ROI and re-tune entropy priors)
        self.roi_cfg: Dict[str, Any] = dict(config.get("roi_calibration", {}) or {})
        # When set, build_model() uses these {channel: sigma} values instead of the JSON file values
        self._entropy_override: Optional[Dict[str, float]] = None
        self.calibration_history: Optional[pd.DataFrame] = None

        # allow injection of MMM class + experiment (for tests / CI)
        self.mmm_cls = mmm_cls or MMM
        self.experiment = experiment or config.get("experiment")

        # default function mapper: allow override via config
        self.function_mapper = {'saturation':{'logistic':LogisticSaturation},
             'adstock':{'delayed':DelayedAdstock,
                         'geometric':GeometricAdstock,
                        'weibullpdf':WeibullPDFAdstock,
                        'weibullcdf':WeibullCDFAdstock}
            }

        # runtime variables
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.spend_shares: Optional[Any] = None
        self.metrics: Dict[str, Any] = {}
        self.mmm: Optional[Any] = None
        self.idata: Optional[Any] = None

        # boto3 client created lazily if needed
        self._s3_client = None

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(config)

    # ----------------------
    # Utility helpers
    # ----------------------
    def _ensure_output_dir(self) -> str:
        os.makedirs(self.output_local_dir, exist_ok=True)
        return self.output_local_dir

    def _get_s3_client(self):
        if self._s3_client is None:
            try:
                import boto3
            except Exception:
                raise RuntimeError("boto3 is required for S3 uploads but is not installed.")
            self._s3_client = boto3.client("s3")
        return self._s3_client

    # ----------------------
    # Core methods (from notebook)
    # ----------------------
    def load_and_split(self):
        """Load data from DataFrame or parquet and split to train/test based on date."""
        self.logger.info("Loading data and splitting into train/test")
        if isinstance(self.data_df, pd.DataFrame):
            df = self.data_df.copy()
        else:
            if not self.data_path:
                raise ValueError("data_path must be provided when data_df is not injected.")
            self.logger.info("Reading parquet from %s", self.data_path)
            df = pd.read_parquet(self.data_path)
            # df = pd.read_csv(self.data_path)
            if self.sales_col not in df.columns:
                raise ValueError(f"sales_col '{self.sales_col}' not found in data columns")
            df.rename(columns={self.sales_col:'y'},inplace=True)
            df.fillna(0,inplace=True)

        # Ensure date column exists and is datetime
        if self.date_column not in df.columns:
            self.logger.warning("date_column %s not found in data; attempting to coerce", self.date_column)
        df[self.date_column] = pd.to_datetime(df[self.date_column])
        df = df[df[self.date_column]<='2025-05-25']

        if self.train_test_split_date is None:
            raise ValueError("train_test_split_date must be provided in config")

        mask = df[self.date_column] <= self.train_test_split_date
        self.train_df = df.loc[mask].reset_index(drop=True)
        self.test_df = df.loc[~mask].reset_index(drop=True)

        # prepare X/y
        self.X_train = self.train_df.drop(columns=[self.target_col])
        self.X_test = self.test_df.drop(columns=[self.target_col])
        self.y_train = self.train_df[self.target_col]
        self.y_test = self.test_df[self.target_col]

        

        # le = LabelEncoder()
        # self.X_train['Property_Type'] = le.fit_transform(self.X_train['Property_Type'])
        # self.X_test['Property_Type'] = le.transform(self.X_test['Property_Type'])

        # compute spend shares
        if not self.cost_columns:
            self.logger.warning("cost_columns is empty; spend_shares will be an empty array.")
            self.spend_shares = []
        else:
            melt = (
                self.X_train.melt(value_vars=self.cost_columns, var_name="channel", value_name="spend")
                .groupby("channel", as_index=False)
                .agg({"spend": "sum"})
                .sort_values(by="channel")
            )
            shares = melt["spend"] / melt["spend"].sum()
            self.spend_shares = shares.to_numpy()

        self.logger.info(
            "Loaded data: train rows=%d test rows=%d",
            len(self.train_df) if self.train_df is not None else 0,
            len(self.test_df) if self.test_df is not None else 0,
        )

    # def _convert_dict_to_prior(self) -> Dict[str, Any]:
    #     """
    #     Convert `self.model_config` to the prior dict expected by MMM library.
    #     This is a placeholder — replace with your actual conversion logic.
    #     """
    #     # Defensive copy to avoid mutating original config
    #     return dict(self.model_config or {})

    def _convert_dict_to_prior(self) -> Dict[str, Any]:
        """
        Parses the 'priors' section of model_config from YAML into Prior objects.
        """
        # 1. Safely get the priors dict from your YAML config
        # deepcopy: recursive_parse pops "dist", which would corrupt model_config on repeat builds
        raw_priors = copy.deepcopy(self.model_config.get("priors", {}))

        def recursive_parse(data: Any) -> Any:
            # If it's not a dict or doesn't have 'dist', it's a leaf value (int, float, str)
            if not isinstance(data, dict) or "dist" not in data:
                return data
            # Extract the distribution name
            dist_name = data.pop("dist")
            # Recursively process all other arguments (e.g., mu, sigma, b)
            # This handles the nested HalfNormals and Laplace distributions
            processed_args = {k: recursive_parse(v) for k, v in data.items()}
            return Prior(dist_name, **processed_args)
        # 2. Convert the entire dictionary
        return {key: recursive_parse(val) for key, val in raw_priors.items()}

    def _parse_prior_recursive(self, data: Any) -> Any:
        """Helper to turn dicts with 'dist' keys into Prior objects."""
        if not isinstance(data, dict) or "dist" not in data:
            return data
        data_copy = dict(data)  # Avoid mutating original config
        dist_name = data_copy.pop("dist")
        params = {k: self._parse_prior_recursive(v) for k, v in data_copy.items()}
        return Prior(dist_name, **params)
    # def _build_entropy_from_spend(self, spend_df, channels, config):
    #     """
    #     Convert spend shares into entropy priors.
    #     Higher spend -> tighter prior (lower sigma)
    #     """
    
    #     window = config.get("lookback_window", 8)
    #     smoothing = config.get("smoothing", 0.3)
    #     min_val = config.get("min_value", 1e-3)
    
    #     recent = spend_df.sort_values(self.date_column).tail(window)
    
    #     spend_totals = recent[channels].sum()
    
    #     # convert to shares
    #     shares = spend_totals / spend_totals.sum()
    
    #     # invert logic: high spend → low uncertainty (low sigma)
    #     raw_sigma = 1 / (shares + min_val)
    
    #     # normalize for stability
    #     raw_sigma = raw_sigma / raw_sigma.mean()
    
    #     # optional smoothing toward uniform
    #     uniform = np.ones_like(raw_sigma)
    #     raw_sigma = (1 - smoothing) * raw_sigma + smoothing * uniform
    
    #     return raw_sigma
    def _build_entropy_from_spend(self, spend_df, channels, config):
        alpha = config.get("alpha", 1.0)
        beta = config.get("beta", 1.0)
        min_sigma = config.get("min_sigma", 0.001)
    
        spend = spend_df[channels].sum(axis=0)
        share = spend / spend.sum()
    
        # Example transformation
        values = (share ** alpha) * beta
    
        # Floor to avoid zero variance
        values = np.clip(values, min_sigma, None)
    
        return values.values
    # def resolve_entropy_priors(self, prior_ref, json_store):
    #     cfg = json_store[prior_ref]
    #     mode = cfg["type"]
    
    #     if mode == "manual":
    #         values = cfg["values"]
    #         sorted_vals = [v for k, v in sorted(values.items())]
    #         sigma = np.array([sorted_vals] * 2)
    #         return sigma, values
    
    #     elif mode == "spend_share":
    #         config = cfg.get("config", {})
    
    #         sigma_vec = self._build_entropy_from_spend(
    #             spend_df=self.X_train,
    #             channels=self.cost_columns,
    #             config=config
    #         )
    
    #         sigma = np.array([sigma_vec] * 2)
    #         return sigma, None
    
    #     else:
    #         raise ValueError(f"Unknown entropy prior type: {mode}")
    def get_entropy_values(self, prior_ref, json_store) -> Dict[str, float]:
        """Return {channel: sigma} for the given prior_ref (manual or spend_share)."""
        prior_block = json_store["priors"][prior_ref]
        prior_type = prior_block.get("type", "manual")

        if prior_type == "manual":
            channel_dict = prior_block["channels"]
            missing = set(self.cost_columns) - set(channel_dict.keys())
            if missing:
                raise ValueError(f"Missing priors for channels: {missing}")
            return {ch: float(channel_dict[ch]) for ch in self.cost_columns}

        elif prior_type == "spend_share":
            params = prior_block.get("params", {})
            vec = self._build_entropy_from_spend(
                spend_df=self.X_train,
                channels=self.cost_columns,
                config=params,
            )
            return {ch: float(v) for ch, v in zip(self.cost_columns, vec)}

        raise ValueError(f"Unknown entropy prior type: {prior_type}")

    def _sigma_matrix(self, values: Dict[str, float]) -> np.ndarray:
        """Build the (n_dims, n_channels) sigma matrix. Channels are ordered alphabetically,
        exactly as before, so existing behaviour is unchanged."""
        n_dims = len(self.X_train[self.dim_column].unique())
        row = [v for _, v in sorted(values.items(), key=lambda x: x[0])]
        return np.array([row] * n_dims)

    def resolve_entropy_priors(self, prior_ref, json_store):
        if self._entropy_override is not None:
            values = self._entropy_override
        else:
            values = self.get_entropy_values(prior_ref, json_store)
        return self._sigma_matrix(values)

    def load_entropy_priors(self, path):
        with open(path, "r") as f:
            return json.load(f)

    def build_model(self):
        """Build the MMM model instance and prepare it for training."""
        self.logger.info("Building MMM model")

        if self.mmm_cls is None:
            raise RuntimeError("MMM class not provided. Pass mmm_cls or install your MMM package.")

        # Work on a copy so we don't mutate the original config passed in
        model_cfg = dict(self.model_config or {})
        sampler_cfg = dict(self.sampler_config or {})

        # Choose saturation/adstock functions from function_mapper without popping the caller config.
        # The original notebook used pop() — we avoid destructive ops and read defaults instead.
        # sat_name = model_cfg.get("saturation", "logistic")
        # ads_name = model_cfg.get("adstock", "geometric")
        lmax = int(model_cfg.get("lmax", 10))
        yearly_seasonality = int(model_cfg.get("yearly_seasonality", 4))
        self.time_varying_intercept = bool(model_cfg.get("time_varying_intercept", False))
        self.time_varying_media = bool(model_cfg.get("time_varying_media", False))

        ads_cfg = model_cfg.get("adstock", {})
        ads_type = ads_cfg.get("type", "geometric")
        ads_priors_raw = ads_cfg.get("priors", {})
        
        # Convert nested dicts to Prior objects
        ads_priors = {k: self._parse_prior_recursive(v) for k, v in ads_priors_raw.items()}
        
        adstock_class = self.function_mapper['adstock'].get(ads_type)
        adstock_obj = adstock_class(l_max=lmax, priors=ads_priors)

        sat_cfg = model_cfg.get("saturation", {})
        sat_type = sat_cfg.get("type", "logistic")
        sat_priors_raw = sat_cfg.get("priors", {})
        
        # Process standard priors (like 'lam')
        sat_priors = {k: self._parse_prior_recursive(v) for k, v in sat_priors_raw.items()}
        
        # Handle the special 'beta' prior with the sigma matrix calculation

        json_path = sat_cfg.get("entropy_prior_source")
        prior_ref = sat_cfg.get("entropy_prior_ref")
        
        # if json_path and prior_ref:
        
        #     json_store = load_entropy_priors(json_path)
        
        #     prior_sigma, manual_values = self.resolve_entropy_priors(
        #         prior_ref,
        #         json_store
        #     )
        
        #     if manual_values:
        #         sat_priors["beta"] = Prior(
        #             "HalfNormal",
        #             sigma=prior_sigma,
        #             dims=(self.dim_column, "channel")
        #         )
        #     else:
        #         sat_priors["beta"] = Prior(
        #             "HalfNormal",
        #             sigma=prior_sigma,
        #             dims=(self.dim_column, "channel")
        #         )

        if json_path and prior_ref:
            json_store = self.load_entropy_priors(json_path)
        
            prior_sigma = self.resolve_entropy_priors(
                prior_ref,
                json_store
            )
        
            sat_priors["beta"] = Prior(
                "HalfNormal",
                sigma=prior_sigma,
                dims=(self.dim_column, "channel")
            )
        else:
            self.logger.warning("No entropy priors provided, skipping beta prior")


        # entrp_cfg = sat_cfg.get("entropy_priors", {})
        # mode = sat_cfg.get("entropy_prior_mode", "manual")
        
        # if mode == "manual" and entrp_cfg:
        
        #     sorted_vals = [v for k, v in sorted(entrp_cfg.items())]
        #     prior_sigma = np.array([sorted_vals] * 2)
        
        # elif mode == "spend_share":
        
        #     prior_sigma_vec = self._build_entropy_from_spend(
        #         spend_df=self.X_train,
        #         channels=self.cost_columns,
        #         config=sat_cfg.get("spend_share_config", {})
        #     )
        
        #     prior_sigma = np.array([prior_sigma_vec] * 2)
        
        # else:
        #     prior_sigma = None

        # if prior_sigma is not None:
        #     sat_priors["beta"] = Prior(
        #         "HalfNormal",
        #         sigma=prior_sigma,
        #         dims=(self.dim_column, "channel")
        #     )
        # entrp_pri = sat_cfg.get("entropy_priors", {})
        # if entrp_pri:
        #     # Build the sigma matrix (Assuming 2 rows as per your snippet)
        #     sorted_vals = [v for k, v in sorted(entrp_pri.items())]
        #     prior_sigma = np.array([sorted_vals] * 2) 
            
        #     sat_priors["beta"] = Prior(
        #         "HalfNormal", 
        #         sigma=prior_sigma, 
        #         dims=(self.dim_column, "channel")
        #     )
    
        saturation_class = self.function_mapper['saturation'].get(sat_type)
        saturation_obj = saturation_class(priors=sat_priors)

        # saturation_mapper = self.function_mapper.get("saturation", {})
        # adstock_mapper = self.function_mapper.get("adstock", {})

        # saturation_func = saturation_mapper.get(sat_name, saturation_mapper.get("default", None))
        # adstock_func = adstock_mapper.get(ads_name, adstock_mapper.get("default", None))

        # Transform model config into the MMM priors format
        transformed_model_config = self._convert_dict_to_prior()
        self.logger.debug("Transformed model_config keys: %s", list(transformed_model_config.keys()))

        # # Instantiate adstock/saturation objects (call if callable)
        # try:
        #     adstock_obj = adstock_func(l_max=lmax) if callable(adstock_func) else adstock_func
        # except Exception:
        #     adstock_obj = adstock_func
        #     self.logger.debug("Could not call adstock_func; using raw object")

        # try:
        #     saturation_obj = saturation_func() if callable(saturation_func) else saturation_func
        # except Exception:
        #     saturation_obj = saturation_func
        #     self.logger.debug("Could not call saturation_func; using raw object")
        # print(transformed_model_config.keys())
        # transformed_model_config.pop('saturation')
        # transformed_model_config.pop('adstock')
        # transformed_model_config.pop('lmax')
        # transformed_model_config.pop('time_varying_intercept')
        # transformed_model_config.pop('yearly_seasonality')
        # transformed_model_config.pop('time_varying_media')

        # instantiate MMM
        self.mmm = MMM(
            model_config=transformed_model_config,
            sampler_config={"progressbar": sampler_cfg.pop("progressbar", True)},
            date_column=self.date_column,
            saturation=saturation_obj,
            adstock=adstock_obj,
            channel_columns=self.cost_columns,
            control_columns=self.control_columns,
            yearly_seasonality=yearly_seasonality,
            target_column=self.target_col,
            time_varying_media=self.time_varying_media,
            time_varying_intercept=self.time_varying_intercept,
            dims = (self.dim_column, ),
            scaling={
                "channel": {"method": "max", "dims": ()},
                "target": {"method": "max", "dims": ()},
                },
            # random_seed=self.random_seed,
        )

        linear_trend = LinearTrend(
            priors={
                "delta": Prior(
                    "Laplace",
                    mu=0,
                    b=Prior("HalfNormal", sigma=0.2),
                    dims=("changepoint", self.dim_column),
                ),
            },
            n_changepoints=5,
            include_intercept=False,
            dims=(self.dim_column),
        )

        linear_trend_effect = LinearTrendEffect(linear_trend, prefix="trend")

        self.mmm.mu_effects.append(linear_trend_effect)

        # Drop raw categorical column
        # self.X_train = self.X_train.drop(columns=["Week_End"])
        # self.X_test = self.X_test.drop(columns=["Week_End"])

        # Build model structure (if API exposes build_model)
        if hasattr(self.mmm, "build_model"):
            self.mmm.build_model(X=self.X_train, y=self.y_train)

        # Add contribution variables if available
        if hasattr(self.mmm, "add_original_scale_contribution_variable"):
            try:
                self.mmm.add_original_scale_contribution_variable(
                    var=["channel_contribution", "control_contribution", "intercept_contribution", "yearly_seasonality_contribution"]
                )
            except Exception:
                self.logger.exception("add_original_scale_contribution_variable failed (continuing)")

    def fix_dtypes(self):
        """Fix nullable integer dtypes"""
        self.logger.info("Fixing dtypes and dropping unwanted columns")
        def cast_nullable_int(df: pd.DataFrame) -> pd.DataFrame:
            for col in df.select_dtypes(include=["Int64", "Int32"]).columns:
                df[col] = df[col].astype("int64")
            return df

        if isinstance(self.X_train, pd.DataFrame):
            self.X_train = cast_nullable_int(self.X_train)
        if isinstance(self.X_test, pd.DataFrame):
            self.X_test = cast_nullable_int(self.X_test)
        if isinstance(self.test_df, pd.DataFrame):
            self.test_df = cast_nullable_int(self.test_df)

        if hasattr(self.y_train, "dtype") and str(getattr(self.y_train, "dtype")) in ["Int64", "Int32"]:
            self.y_train = self.y_train.astype("int64")
        if hasattr(self.y_test, "dtype") and str(getattr(self.y_test, "dtype")) in ["Int64", "Int32"]:
            self.y_test = self.y_test.astype("int64")

        # # drop week_start if present
        # for attr in ("X_train", "X_test", "test_df"):
        #     df = getattr(self, attr, None)
        #     if isinstance(df, pd.DataFrame) and "week_start" in df.columns:
        #         df.drop(columns=["week_start"], inplace=True, errors="ignore")
        #         setattr(self, attr, df)

    def _select_sampler_backend(self):
        """Use nutpie if installed, otherwise the default pymc sampler."""
        try:
            import nutpie  # type: ignore
            self.sampler_config["nuts_sampler"] = "nutpie"
        except Exception:
            self.sampler_config["nuts_sampler"] = "pymc"

    def _fit_model(self):
        """Fit self.mmm on the training data (no saving / logging / upload)."""
        self._select_sampler_backend()
        if not hasattr(self.mmm, "fit"):
            raise RuntimeError("MMM instance does not provide fit(X, y)")
        self.idata = self.mmm.fit(X=self.X_train, y=self.y_train, random_seed=self.random_seed, **(self.sampler_config or {}))
        return self.idata

    def train(self, skip_fit: bool = False) -> Dict[str, Any]:
        """Fit the MMM model, save artifacts, and optionally upload to S3.

        skip_fit=True reuses the already-fitted self.mmm (used after ROI calibration)
        and only runs the save / log / plot / upload part.
        """
        self.logger.info("Starting model training/fitting")
        self._select_sampler_backend()

        temp_dir = self._ensure_output_dir()
        model_local_path = os.path.join(temp_dir, "model.nc")

        # Fit model if not loading
        if not self.load_model:
            if not skip_fit:
                self._fit_model()
            # Save model to local path
            if hasattr(self.mmm, "save"):
                self.mmm.save(model_local_path)
                self.X_train.to_parquet(os.path.join(temp_dir, "X_train.parquet"))
                self.X_test.to_parquet(os.path.join(temp_dir, "X_test.parquet"))
                self.y_test.to_frame(name=self.target_col).to_parquet(os.path.join(temp_dir, "y_test.parquet"))
                self.y_train.to_frame(name=self.target_col).to_parquet(os.path.join(temp_dir, "y_train.parquet"))
            else:
                # fallback: try pickle
                import pickle
                with open(model_local_path, "wb") as f:
                    pickle.dump(self.mmm, f)
        else:
            # load existing model
            input_path = self.model_input_path or model_local_path
            if hasattr(self.mmm_cls, "load"):
                self.mmm = self.mmm_cls.load(input_path)
            else:
                import pickle
                with open(input_path, "rb") as f:
                    self.mmm = pickle.load(f)
            self.idata = getattr(self.mmm, "idata", None)

        # Log artifacts via experiment if provided
        divergences = None
        try:
            divergences = int(self.mmm.idata.sample_stats.diverging.sum().item())
        except Exception:
            divergences = None

        if self.experiment:
            try:
                if os.path.exists(model_local_path):
                    self.experiment.log_file(model_local_path, name="model")
                if divergences is not None:
                    self.experiment.log_metric("diverging", divergences)
            except Exception:
                self.logger.exception("Failed to log artifacts to experiment (continuing)")

        # create saturation plot if available
        try:
            if hasattr(self.mmm, "plot") and hasattr(self.mmm.plot, "saturation_curves_scatter"):
                fig, _ = self.mmm.plot.saturation_curves_scatter(width_per_col=8, height_per_row=4, original_scale=True)
                sat_path = os.path.join(temp_dir, "saturation_curves.png")
                fig.savefig(sat_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                if self.experiment:
                    try:
                        self.experiment.log_file(sat_path, name="saturation_curves")
                    except Exception:
                        self.logger.exception("Failed to log saturation plot")
        except Exception:
            self.logger.exception("Failed to render saturation curves (continuing)")

        # arviz trace plot if available
        # try:
        #     if az is not None and hasattr(self, "idata") and self.idata is not None:
        #         az.plot_trace(data=self.idata, compact=True, backend_kwargs={"figsize": (15, 15), "layout": "constrained"})
        #         fig = plt.gcf()
        #         fig.suptitle("Model Trace", fontsize=16, fontweight="bold", y=1.03)
        #         trace_path = os.path.join(temp_dir, "model_trace.png")
        #         fig.savefig(trace_path, dpi=300, bbox_inches="tight")
        #         plt.close(fig)
        #         if self.experiment:
        #             try:
        #                 self.experiment.log_file(trace_path, name="model_trace")
        #             except Exception:
        #                 self.logger.exception("Failed to log trace plot")
        # except Exception:
        #     self.logger.exception("Failed to create arviz trace (continuing)")

        # optional upload to s3
        if self.output_model_s3:
            try:
                client = self._get_s3_client()
                s3_no_prefix = self.output_model_s3.replace("s3://", "")
                bucket, key = s3_no_prefix.split("/", 1)
                client.upload_file(model_local_path, bucket, key)
                self.logger.info("Uploaded model to %s", self.output_model_s3)
            except Exception:
                self.logger.exception("Failed to upload model to S3 (continuing)")

        artifacts = {"model_local_path": model_local_path, "model_s3_path": self.output_model_s3, "diverging": divergences}
        return artifacts

    # ----------------------
    # ROI calibration
    # ----------------------
    def _upload_to_s3(self, local_path: str, s3_uri: str) -> None:
        bucket, key = s3_uri.replace("s3://", "").split("/", 1)
        self._get_s3_client().upload_file(local_path, bucket, key)
        self.logger.info("Uploaded %s to %s", local_path, s3_uri)

    def _load_target_roi(self) -> pd.Series:
        """Load targeted ROI per channel (long format: one row per channel) from csv/parquet (local or S3)."""
        path = self.roi_cfg.get("target_roi_path")
        if not path:
            raise ValueError("roi_calibration.target_roi_path must be provided")
        ch_col = self.roi_cfg.get("channel_col", "channel")
        roi_col = self.roi_cfg.get("roi_col", "target_roi")

        self.logger.info("Reading target ROI from %s", path)
        if str(path).lower().endswith((".parquet", ".pq")):
            tdf = pd.read_parquet(path)
        else:
            tdf = pd.read_csv(path)

        for c in (ch_col, roi_col):
            if c not in tdf.columns:
                raise ValueError(f"Column '{c}' not found in target ROI file (columns: {list(tdf.columns)})")

        tdf = tdf[[ch_col, roi_col]].dropna()
        tdf[ch_col] = tdf[ch_col].astype(str).str.strip()
        target = tdf.drop_duplicates(subset=ch_col, keep="last").set_index(ch_col)[roi_col].astype(float)

        absent = [c for c in self.cost_columns if c not in target.index]
        if absent:
            self.logger.warning("No target ROI for channels %s; they will not be calibrated", absent)
        used = [c for c in self.cost_columns if c in target.index]
        if not used:
            raise ValueError("None of the cost_columns were found in the target ROI file")
        return target.loc[used]

    def _compute_model_roi(self) -> pd.Series:
        """ROI per channel = total original-scale channel contribution (train period) / total train spend."""
        stat = self.roi_cfg.get("roi_statistic", "mean")
        post = self.mmm.idata.posterior
        var = "channel_contribution_original_scale"
        if var not in post:
            raise RuntimeError(
                f"'{var}' not in posterior; add_original_scale_contribution_variable must succeed for ROI calibration"
            )
        contrib = post[var]
        sum_dims = [d for d in contrib.dims if d not in ("chain", "draw", "channel")]
        total = contrib.sum(dim=sum_dims)
        total = total.mean(dim=("chain", "draw")) if stat == "mean" else total.median(dim=("chain", "draw"))
        contrib_s = pd.Series(np.asarray(total.values, dtype=float), index=np.asarray(total["channel"].values).astype(str))

        spend = self.X_train[self.cost_columns].sum()
        spend.index = spend.index.astype(str)
        spend = spend.reindex(contrib_s.index).replace(0, np.nan)
        return contrib_s / spend

    def _evaluate_roi(self, target: pd.Series, model_roi: pd.Series, values: Dict[str, float]) -> pd.DataFrame:
        """Compare model ROI with target using the tolerance band. status: within | above | below | no_roi."""
        tol = float(self.roi_cfg.get("tolerance", 5))
        tol_type = self.roi_cfg.get("tolerance_type", "absolute")  # "absolute" (+/- tol ROI units) or "percent"
        rows = []
        for ch, tgt in target.items():
            roi = model_roi.get(ch, np.nan)
            half = tol if tol_type == "absolute" else abs(tgt) * tol / 100.0
            lower, upper = tgt - half, tgt + half
            if pd.isna(roi):
                status = "no_roi"
            elif roi > upper:
                status = "above"
            elif roi < lower:
                status = "below"
            else:
                status = "within"
            rows.append({
                "channel": ch,
                "target_roi": tgt,
                "model_roi": roi,
                "lower": lower,
                "upper": upper,
                "abs_error": abs(roi - tgt) if not pd.isna(roi) else np.nan,
                "status": status,
                "entropy_prior": values.get(ch),
            })
        return pd.DataFrame(rows)

    def _update_entropy_values(self, values: Dict[str, float], report: pd.DataFrame) -> Dict[str, float]:
        """Scale sigma of out-of-range channels toward the target.
        ROI above target -> sigma down; ROI below target -> sigma up.
        Update = old * clip((target / model_roi) ** step_size, min_factor, max_factor), then clipped to [min_sigma, max_sigma].
        """
        step = float(self.roi_cfg.get("step_size", 0.7))
        min_f = float(self.roi_cfg.get("min_adjust_factor", 0.5))
        max_f = float(self.roi_cfg.get("max_adjust_factor", 2.0))
        min_s = float(self.roi_cfg.get("min_sigma", 1e-4))
        max_s = float(self.roi_cfg.get("max_sigma", 1.0))

        new_values = dict(values)
        for r in report.itertuples():
            if r.status not in ("above", "below"):
                continue
            ratio = max_f if r.model_roi <= 0 else r.target_roi / r.model_roi
            factor = float(np.clip(ratio ** step, min_f, max_f))
            new_values[r.channel] = float(np.clip(values[r.channel] * factor, min_s, max_s))
            self.logger.info(
                "  %-22s ROI %.3f vs target %.3f (%s) -> entropy prior %.6f -> %.6f (x%.3f)",
                r.channel, r.model_roi, r.target_roi, r.status, values[r.channel], new_values[r.channel], factor,
            )
        return new_values

    def run_roi_calibration(self) -> Dict[str, Any]:
        """Train -> compare ROI with target -> adjust entropy priors of off-target channels -> retrain.
        Stops when every channel is inside the tolerance band or after max_iterations (default 15);
        the best iteration (fewest off-target channels, then lowest mean % error) is kept."""
        max_iter = int(self.roi_cfg.get("max_iterations", 15))
        target = self._load_target_roi()

        sat_cfg = self.model_config.get("saturation", {}) or {}
        json_path = sat_cfg.get("entropy_prior_source")
        prior_ref = sat_cfg.get("entropy_prior_ref")
        if not (json_path and prior_ref):
            raise ValueError("ROI calibration needs saturation.entropy_prior_source and entropy_prior_ref")
        json_store = self.load_entropy_priors(json_path)
        values = self.get_entropy_values(prior_ref, json_store)

        history: List[pd.DataFrame] = []
        best: Optional[Dict[str, Any]] = None
        converged = False

        for it in range(1, max_iter + 1):
            self.logger.info("=== ROI calibration iteration %d/%d ===", it, max_iter)
            self._entropy_override = dict(values)

            self.build_model()
            self.fix_dtypes()
            self._fit_model()

            report = self._evaluate_roi(target, self._compute_model_roi(), values)
            report.insert(0, "iteration", it)
            history.append(report)

            n_off = int(report["status"].isin(["above", "below"]).sum())
            mape = float((report["abs_error"] / report["target_roi"].abs().replace(0, np.nan)).mean(skipna=True))
            self.logger.info("Iteration %d: %d/%d channels outside tolerance, mean abs %% error %.3f",
                             it, n_off, len(report), mape)
            if self.experiment:
                try:
                    self.experiment.log_metric("roi_channels_off_target", n_off)
                except Exception:
                    self.logger.exception("Failed to log calibration metric (continuing)")

            score = (n_off, mape)
            if best is None or score < best["score"]:
                best = {"score": score, "iteration": it, "mmm": self.mmm, "idata": self.idata,
                        "values": dict(values), "n_off": n_off}

            if n_off == 0:
                converged = True
                self.logger.info("All channels within tolerance at iteration %d", it)
                break
            if it == max_iter:
                self.logger.warning("Max iterations reached; keeping best iteration %d (%d channels off target)",
                                    best["iteration"], best["n_off"])
                break
            values = self._update_entropy_values(values, report)

        # keep the best iteration's model and priors
        self.mmm, self.idata = best["mmm"], best["idata"]
        self._entropy_override = best["values"]
        self.calibration_history = pd.concat(history, ignore_index=True)

        out_dir = self._ensure_output_dir()
        history_path = os.path.join(out_dir, "roi_calibration_history.csv")
        self.calibration_history.to_csv(history_path, index=False)

        # write calibrated priors as a NEW ref in a copy of the JSON store (original file is untouched)
        calibrated_ref = f"{prior_ref}_roi_calibrated"
        json_store["priors"][calibrated_ref] = {
            "type": "manual",
            "channels": {ch: best["values"][ch] for ch in sorted(best["values"])},
            "calibration": {"source_ref": prior_ref, "best_iteration": best["iteration"],
                            "iterations_run": len(history), "converged": converged},
        }
        priors_path = os.path.join(out_dir, "entropy_priors_calibrated.json")
        with open(priors_path, "w") as f:
            json.dump(json_store, f, indent=2)

        s3_prefix = self.roi_cfg.get("calibration_output_s3_prefix")
        if s3_prefix:
            try:
                prefix = s3_prefix.rstrip("/") + "/"
                self._upload_to_s3(history_path, prefix + "roi_calibration_history.csv")
                self._upload_to_s3(priors_path, prefix + "entropy_priors_calibrated.json")
            except Exception:
                self.logger.exception("Failed to upload calibration outputs to S3 (continuing)")

        if self.experiment:
            for p, n in ((history_path, "roi_calibration_history"), (priors_path, "entropy_priors_calibrated")):
                try:
                    self.experiment.log_file(p, name=n)
                except Exception:
                    self.logger.exception("Failed to log %s (continuing)", n)

        # save / plot / upload the best model using the existing train() tail
        artifacts = self.train(skip_fit=True)
        artifacts.update({
            "roi_converged": converged,
            "roi_iterations_run": len(history),
            "roi_best_iteration": best["iteration"],
            "roi_channels_off_target": best["n_off"],
            "calibrated_priors_path": priors_path,
            "calibrated_prior_ref": calibrated_ref,
            "calibration_history_path": history_path,
        })
        return artifacts

    # ----------------------
    # PipelineStep.run
    # ----------------------
    def run(self) -> StepResult:
        try:
            # If config supplies an in-memory df, accept it
            if isinstance(self.config.get("data_df"), pd.DataFrame):
                self.data_df = self.config.get("data_df")

            # Run the pipeline sequence
            self.load_and_split()
            if self.roi_cfg.get("enabled", False) and not self.load_model:
                artifacts = self.run_roi_calibration()
            else:
                if self.roi_cfg.get("enabled", False):
                    self.logger.warning("ROI calibration skipped because load_model is True")
                self.build_model()
                self.fix_dtypes()
                artifacts = self.train()

            return StepResult(success=True, artifacts=artifacts)
        except Exception as exc:
            self.logger.exception("TrainerStep failed: %s", exc)
            raise
