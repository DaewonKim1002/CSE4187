"""Source-conditioned shopping, persistent carts, and immutable KIT raw records."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import heapq
import importlib
import json
import logging
import math
import numbers
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

from ..configuration import DEFAULT_CONFIG, load_config
from .raw_store import RAW_COLUMNS, discount_minor, save_raw_dataset
from .outcomes import experiment_window_days, redefine_outcomes, shift_return_probability
from .receipt_visits import return_sessions
from .coupon_receipt import MUST_VISIT_TYPES, receipt_at, receipt_hour_probabilities
from .lifecycle import build_observed_lifecycle
from .item_choice import item_probabilities
from .decision_trace import record_first_planned_action
from .coupon_response import automatic_coupon_response, sample_coupon_response, validate_response_model
from .coupon_assignment import resolve_coupon_assignment, assign_coupons
from .customer_ids import validate_customer_id_prefix, internal_customer_id, relabel_customer_ids
from .population_profiles import CHECKOUT_QUANTITY_POLICY, CHECKOUT_SELECTION_POLICY, align_checkout_basket
from .cart_expiry import cart_expiry_period, expire_cart
from ..time_spec import WEEKLY_TIME_SPEC, weekly_calendar, weekly_metadata

LOGGER = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    tables: dict[str, pd.DataFrame]
    elapsed_seconds: float = 0.0
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        from ..session_observations import completion_digest, completion_exclusions, session_availability
        metadata = dict(self.metadata or {})
        completion_exclusions(metadata, self.tables["sessions"].session_id)
        if "session_diagnostics" not in self.tables:
            return
        sessions = session_availability({"sessions": self.tables["sessions"],
            "session_diagnostics": self.tables["session_diagnostics"]})
        contract = {"clock": "ended_at_plus_30min_v1",
            "censored_session_ids": sorted(sessions.loc[sessions.completion_available_at.isna(), "session_id"].tolist())}
        if "session_completion" in metadata:
            if metadata["session_completion"] != contract:
                raise ValueError("public session completion disagrees with recorded availability")
            return
        previous_id = metadata.get("dataset_id")
        if not isinstance(previous_id, str) or not previous_id:
            raise ValueError("metadata.dataset_id must be explicit")
        metadata.update(session_completion=contract, dataset_id=previous_id + "-completion-" + completion_digest(contract))
        tables = dict(self.tables)
        for name, frame in tables.items():
            if "dataset_id" in frame:
                if not frame.dataset_id.eq(previous_id).all():
                    raise ValueError(f"{name} sidecar dataset identity differs")
                tables[name] = frame.assign(dataset_id=metadata["dataset_id"])
        self.metadata, self.tables = metadata, tables

    def save(self, directory: str | Path) -> None:
        """Publish a complete dataset without replacing a previous run."""
        output = Path(directory)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"dataset output must be new or empty: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        try:
            metadata = dict(self.metadata or {})
            save_raw_dataset(temporary / "raw.sqlite", {key: self.tables[key] for key in RAW_COLUMNS}, metadata)
            for name, frame in self.tables.items():
                frame.to_parquet(temporary / f"{name}.parquet", index=False)
            manifest = dict(metadata)
            manifest["sidecar_sha256"] = {name: hashlib.sha256((temporary / f"{name}.parquet").read_bytes()).hexdigest()
                                          for name in self.tables if name not in RAW_COLUMNS}
            (temporary / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
            os.rename(temporary, output)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise


def _logit(probability):
    probability = np.clip(probability, 1e-5, 1 - 1e-5)
    return np.log(probability / (1 - probability))


def _sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -40, 40)))


def _calibration(logits, target):
    low, high = -30.0, 30.0
    for _ in range(60):
        middle = (low + high) / 2
        if np.mean(1 - _sigmoid(logits + middle)) > target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


class EcommerceSimulator:
    """Generate observed records; latent profiles and life-cycle remain diagnostics."""

    def __init__(self, config: str | Path | dict | None = None):
        if config is None:
            config = DEFAULT_CONFIG
        self.config = load_config(config) if isinstance(config, (str, Path)) else config
        settings = self.config.get("source_simulation", {})
        self.model_path = Path(settings.get("model_path", "data/models/shopping_profiles.json"))
        self.settings = settings
        if settings.get("cart_expiry_days") is not None:
            raise ValueError("new simulations require cart_expiry_weeks; cart_expiry_days is legacy dataset metadata only")
        self.cart_expiry_weeks = settings.get("cart_expiry_weeks")
        self.cart_expiry_period = cart_expiry_period(settings)
        resolve_coupon_assignment(settings.get("coupon_assignment"))
        mode = settings.get("retention_mode", "target")
        if mode not in {"source", "target"}:
            raise ValueError("retention_mode must be source or target")
        if settings.get("signup_mode", "legacy_bounded_uniform") not in {"full_history_uniform", "legacy_bounded_uniform"}:
            raise ValueError("signup_mode must be full_history_uniform or legacy_bounded_uniform")
        history_days = settings.get("min_customer_history_days", 0)
        if isinstance(history_days, bool) or not isinstance(history_days, numbers.Integral) or history_days < 0:
            raise ValueError("min_customer_history_days must be a nonnegative integer")
        target = self.config["churn"].get("target_rate")
        if mode == "target" and not (isinstance(target, (int, float)) and not isinstance(target, bool) and .15 <= target <= .25):
            raise ValueError("source simulation target_rate must be between 0.15 and 0.25")

    @staticmethod
    def _frame(value):
        if value is None or isinstance(value, pd.DataFrame):
            return value
        value = Path(value)
        if value.suffix == ".parquet":
            return pd.read_parquet(value)
        if value.suffix == ".csv":
            return pd.read_csv(value, dtype={"customer_id": str, "product_id": str})
        raise ValueError("input must be a DataFrame, CSV or Parquet")

    def generate(self, n_customers=None, months=None, seed=None, mode="full", customers=None,
                 products=None, distribution=None, coupon_assignment=None, weeks=None,
                 _initial_bank_callback=None, _first_checkout_trace=False, _initial_bank=None, *,
                 customer_id_prefix=None) -> SimulationResult:
        from simulate.v4.irl.fit_shopping import choice_probabilities

        validate_customer_id_prefix(customer_id_prefix, customers)
        if type(_first_checkout_trace) is not bool:
            raise ValueError("private checkout tracing must be boolean")
        if _initial_bank_callback is not None and not callable(_initial_bank_callback):
            raise ValueError("private initial-bank callback must be callable")
        if mode not in {"small", "full"} or distribution not in {None, "source"}:
            raise ValueError("use small/full with the source distribution; historical toy is in legacy_engine")
        assignment_spec = resolve_coupon_assignment(self.settings.get("coupon_assignment")
            if coupon_assignment is None else coupon_assignment)
        if customer_id_prefix is not None and "customer_ids" in assignment_spec:
            assignment_spec["customer_ids"] = [internal_customer_id(uid, customer_id_prefix)
                                               for uid in assignment_spec["customer_ids"]]
        weekly = months is None or weeks is not None
        if weeks is not None and (type(weeks) is not int or weeks != 104 or months is not None):
            raise ValueError("weekly generation requires weeks=104 and no calendar months")
        if not self.model_path.exists():
            raise FileNotFoundError(f"fit observed shopping profiles first: python -m simulate.v4.irl.fit_shopping --output {self.model_path}")
        started = time.perf_counter()
        simulator_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        runtime_paths = {"engine": Path(__file__),
                         "session_observations": Path(__file__).parents[1] / "session_observations.py",
                         **{name: Path(__file__).with_name(f"{name}.py")
                             for name in ("lifecycle", "item_choice", "outcomes", "raw_store", "coupon_response", "coupon_assignment", "customer_ids", "population_profiles", "cart_expiry", "decision_trace")},
                         **{name: Path(__file__).parents[1] / "irl" / f"{name}.py"
                            for name in ("fit_shopping", "fit_return")}}
        runtime_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in runtime_paths.items()}
        model_bytes = self.model_path.read_bytes()
        model = json.loads(model_bytes)
        population = model.get("population")
        if model.get("schema_version") != 1 or (population is None and (not model.get("profiles") or not model.get("catalog"))):
            raise ValueError("incompatible or empty shopping profiles artifact")
        causal_block = model.get("causal_shopping")
        latent_block = model.get("latent_shopping")
        return_model_path = self.settings.get("return_model_path")
        return_model_bytes = Path(return_model_path).read_bytes() if return_model_path else None
        return_model = json.loads(return_model_bytes) if return_model_bytes else None
        activity_days = return_model.get("horizon_days", 30) if return_model else 30
        if type(activity_days) is not int or activity_days not in (28, 30):
            raise ValueError("activity model requires a fitted 28-day or historical 30-day window")
        native_four_week = activity_days == 28
        activity_window = pd.Timedelta(days=activity_days)
        if population is not None and (not latent_block or not latent_block.get("return_activity")
                                      or not self.settings.get("visit_timing_model_path")):
            raise ValueError("population synthesis requires the joint latent policy and population visit calibration")
        if population is not None and (model.get("profiles") or model.get("catalog") or latent_block.get("profile_posteriors")):
            raise ValueError("population calibration cannot contain source profiles, catalogs or individual posteriors")
        if causal_block is not None and latent_block is not None:
            raise ValueError("shopping artifact must select one learned planning policy")
        causal_policy = None
        latent_sampler = None
        if latent_block is not None:
            from simulate.v4.irl.fit_latent_shopping import policy, sample_component, validate_model
            from simulate.v4.irl.shopping_history import ShoppingHistory
            validate_model(model)
            inventory_contract = latent_block.get("cart_inventory_contract")
            if inventory_contract is not None:
                from simulate.v4.irl.fit_latent_shopping import validate_cart_inventory_contract
                if validate_cart_inventory_contract(inventory_contract) != self.cart_expiry_weeks:
                    raise ValueError("shopping IRL inventory contract must match the configured cart expiry weeks")
            causal_policy, latent_sampler = policy, sample_component
            for name in ("fit_latent_shopping", "shopping_history", "fit_causal_shopping"):
                path = Path(__file__).parents[1] / "irl" / f"{name}.py"
                runtime_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        elif causal_block is not None:
            from simulate.v4.irl.fit_causal_shopping import policy, validate_model
            validate_model(model)
            causal_policy = policy
            causal_path = Path(__file__).parents[1] / "irl" / "fit_causal_shopping.py"
            runtime_hashes["fit_causal_shopping"] = hashlib.sha256(causal_path.read_bytes()).hexdigest()
        checkout_episodes = model.get("choice_unit") == "source_checkout_episode"
        if causal_policy is not None and not checkout_episodes:
            raise ValueError("causal shopping requires checkout-decision units")
        item_kernel = model.get("item_choice")
        if item_kernel is not None and (not checkout_episodes or not isinstance(item_kernel, dict) or
                                        item_kernel.get("schema_version") != 1):
            raise ValueError("item-choice generation requires a compatible checkout-episode artifact")
        sim = self.config["simulation"]
        seed = int(sim["seed"] if seed is None else seed)
        rng = np.random.default_rng(seed)
        months = None if weekly else int(months)
        n_customers = int(n_customers if n_customers is not None else (5000 if mode == "small" else 20000))
        if n_customers < 1 or (assignment_spec["mode"] == "auto" and (n_customers < 2 or n_customers % 2)):
            raise ValueError("auto requires an even customer count >=2; none/assign require a positive customer count")
        if months is not None and months < 3:
            raise ValueError("legacy generation requires at least three calendar months")
        start = pd.Timestamp(sim["start_at"])
        if weekly:
            # Legacy config files used a naive clock. The weekly clock declares
            # that value in Seoul; explicit offsets must already match Monday.
            if start.tzinfo is None:start = start.tz_localize("Asia/Seoul")
            start,t0,end = weekly_calendar(start)
        elif start.tzinfo is None:
            # This is the explicit simulation clock, not a conversion of source timestamps.
            start = start.tz_localize("UTC")
        else:
            start = start.tz_convert("UTC")
        if not weekly:
            end = start + pd.DateOffset(months=months)
            t0 = start + pd.DateOffset(months=12 if months >= 24 else max(1, months // 2))
            local = t0.tz_convert("Asia/Seoul")
            decision = local.normalize() + pd.Timedelta(days=(-local.weekday()) % 7)
            if decision < local:
                decision += pd.Timedelta(days=7)
            t0 = decision.tz_convert("UTC")
        history_days = self.settings.get("min_customer_history_days", 0)
        if weekly:history_days = max(history_days, WEEKLY_TIME_SPEC["min_history_days"])
        if history_days > (t0 - start).total_seconds() / 86400:
            raise ValueError("min_customer_history_days exceeds the available pre-coupon observation period")
        history_cutoff = t0 - pd.Timedelta(days=int(history_days))
        eligibility_days = experiment_window_days(self.settings, "eligibility_window_days")
        coupon_validity_days = experiment_window_days(self.settings, "coupon_validity_days")
        if weekly and (eligibility_days != 28 or coupon_validity_days != 28 or self.settings.get("outcome_days",28) != 28):
            raise ValueError("weekly generation requires four-week eligibility, coupon validity and outcome")
        eligibility_start = t0 - pd.Timedelta(days=eligibility_days)
        coupon_expires_at = t0 + pd.Timedelta(days=coupon_validity_days)
        experiment_policy = f"coupon_once_highest_unit_{coupon_validity_days}d"
        coupon_policy = f"one_coupon_10pct_highest_unit_{coupon_validity_days}d"
        generation_definition = f"future_no_session_{activity_days}d_active{eligibility_days}d"
        if months is not None and months >= 24:
            # Explicit legacy containers retain their raw calendar history;
            # their CLV label below still ends at exactly52weeks.
            end = max(end, t0 + pd.DateOffset(months=12))
        outcome_end = t0 + activity_window
        if outcome_end >= end:
            raise ValueError(f"simulation must observe the full {activity_days}-day outcome")
        product_input = self._frame(products)
        if population is not None:
            from . import population_profiles, population_timing

            population_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
            for module in (population_profiles, population_timing):
                runtime_hashes[module.__name__.rsplit(".", 1)[-1]] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if product_input is not None:
            catalog = product_input.to_dict("records")
        elif population is not None:
            catalog = population_profiles.make_catalog(population, population_rng)
        else:
            catalog = model["catalog"]
        required = {"product_id", "category_id", "unit_price_minor"}
        if not catalog or any(not required <= set(row) for row in catalog):
            raise ValueError("product input requires product_id/category_id/unit_price_minor in the model's declared currency")
        products_by_id = {str(row["product_id"]): row for row in catalog}
        if len(products_by_id) != len(catalog):
            raise ValueError("duplicate product_id")
        catalog_ids = np.array(list(products_by_id), dtype=object)
        product_rows = [{key: (str(row[key]) if key != "unit_price_minor" and row[key] is not None else row[key])
                         for key in RAW_COLUMNS["products"]} for row in catalog]
        for row in product_rows:
            if isinstance(row["unit_price_minor"], bool) or not isinstance(row["unit_price_minor"], (int, np.integer)) or row["unit_price_minor"] <= 0:
                raise ValueError("catalog prices must be positive integer minor amounts")
        products_by_id = {row["product_id"]: row for row in product_rows}
        population_item_kernel = population.get("item_choice") if population is not None else None
        population_item_index = None
        if population_item_kernel is not None:
            from .item_choice import compile_population_items, sample_population_item, validate_population_item_choice
            validate_population_item_choice(population_item_kernel)
            if population_item_kernel["fit"]["cart_expiry_weeks"] != self.cart_expiry_weeks:
                raise ValueError("population item model must match the configured cart expiry weeks")
            population_item_index = compile_population_items(products_by_id,
                price_order=population_item_kernel['schema_version'] >= 2)
            runtime_hashes["item_choice"] = hashlib.sha256(Path(__file__).with_name("item_choice.py").read_bytes()).hexdigest()
        uses_item_model = item_kernel is not None or population_item_kernel is not None
        profiles = model.get("profiles", [])
        if population is not None:
            if any(len(group["component_probabilities"]) != len(latent_block["mixture_weights"])
                   for group in population["home_groups"].values()):
                raise ValueError("population group probabilities must match the fitted reward components")
            model["home_groups"], draw_profile = population_profiles.prepare_population(population, product_rows, population_rng)
        checkout_kernel = model.get("checkout_kernel")
        checkout_spending = population.get("checkout_spending") if population is not None else None
        if checkout_spending is not None:
            from ..irl import fit_checkout_spending
            fit_checkout_spending.validate_spending_model(checkout_spending)
            fulfillment = checkout_spending.get("cart_fulfillment") or {}
            if ("cart_expiry_weeks" in fulfillment
                    and fulfillment["cart_expiry_weeks"] != self.cart_expiry_weeks):
                raise ValueError("checkout cart fulfillment must match the configured cart expiry weeks")
            runtime_hashes["fit_checkout_spending"] = hashlib.sha256(Path(fit_checkout_spending.__file__).read_bytes()).hexdigest()
        if checkout_kernel is not None:
            if not checkout_episodes:
                raise ValueError("checkout transition kernels require checkout episodes")
            from simulate.v4.irl.fit_checkout_transition import checkout_pool_weights, validate_checkout_kernel
            validate_checkout_kernel(checkout_kernel)
            kernel_path = Path(__file__).parents[1] / "irl" / "fit_checkout_transition.py"
            runtime_hashes["fit_checkout_transition"] = hashlib.sha256(kernel_path.read_bytes()).hexdigest()
        donor_prior = model.get("donor_prior")
        donor_weights = {}
        donor_purchase_timing = None
        if donor_prior is not None and causal_policy is None:
            if not checkout_episodes:
                raise ValueError("learned donor priors require checkout-decision count units")
            from simulate.v4.irl.fit_donor_prior import donor_action_weights, validate_donor_prior
            validate_donor_prior(donor_prior)
            calibration = donor_prior.get("policy_calibration") or {}
            if calibration.get("purchase_timing") is not None:
                from simulate.v4.irl.fit_donor_prior import donor_purchase_time_multiplier
                donor_purchase_timing = donor_purchase_time_multiplier
            for profile in profiles:
                if profile["profile_id"] in donor_weights:
                    raise ValueError("donor profile identities must be unique")
                donor_weights[profile["profile_id"]] = donor_action_weights(
                    donor_prior, profile.get("decision_action_counts"), profile.get("observed_sessions"))
            prior_path = Path(__file__).parents[1] / "irl" / "fit_donor_prior.py"
            runtime_hashes["fit_donor_prior"] = hashlib.sha256(prior_path.read_bytes()).hexdigest()
        logits = _logit(np.array([profile["visit_probability_30d"] for profile in profiles]))
        latent_return_offset = None
        if return_model_path:
            from simulate.v4.irl.fit_return import return_context, return_probability
        if latent_block is not None and latent_block.get("return_activity") is not None:
            from simulate.v4.irl.fit_joint_latent_shopping import return_logit_offset, validate_model
            if return_model_bytes is None:
                raise ValueError("joint latent activity requires its fitted base return model")
            validate_model(model, return_model_sha256=hashlib.sha256(return_model_bytes).hexdigest())
            if latent_block['return_activity']['horizon_days'] != activity_days:
                raise ValueError("joint latent and base return activity horizons differ")
            latent_return_offset = return_logit_offset
            path = Path(__file__).parents[1] / "irl" / "fit_joint_latent_shopping.py"
            runtime_hashes["fit_joint_latent_shopping"] = hashlib.sha256(path.read_bytes()).hexdigest()
        gaussian_path = self.settings.get("gaussian_reward_model_path")
        choice_gmm_path = self.settings.get("choice_gmm_model_path")
        reward_gmm_path = self.settings.get("reward_gmm_model_path")
        if sum(bool(path) for path in (gaussian_path, choice_gmm_path, reward_gmm_path)) > 1:
            raise ValueError("configure one continuous reward or choice model at a time")
        gmm_path = choice_gmm_path or reward_gmm_path
        gmm_return_only = self.settings.get("reward_gmm_return_only", False)
        if choice_gmm_path and gmm_return_only:
            raise ValueError("choice-logit GMM requires its full joint choice/return path")
        if type(gmm_return_only) is not bool or (gmm_return_only and not gmm_path):
            raise ValueError("reward_gmm_return_only requires a fitted GMM")
        if gaussian_path and gmm_path:
            raise ValueError("configure one continuous reward model at a time")
        gaussian_block = gaussian_bytes = gaussian_matrices = None
        if reward_path := gmm_path or gaussian_path:
            if latent_block is None or latent_return_offset is None or return_model_bytes is None:
                raise ValueError("continuous reward synthesis requires a joint latent shopping and return model")
            from simulate.v4.irl.fit_latent_shopping import unpack_matrices
            gaussian_bytes = Path(reward_path).read_bytes()
            gaussian_block = json.loads(gaussian_bytes)
            bindings = (hashlib.sha256(model_bytes).hexdigest(), hashlib.sha256(return_model_bytes).hexdigest())
            if gmm_path:
                if choice_gmm_path:
                    from simulate.v4.irl.choice_gmm import prepare_choice_policy as prepare_bellman, sample_choice as sample_gmm_reward, validate_choice_gmm as validate_gmm
                else:
                    from simulate.v4.irl.reward_gmm import prepare_bellman, sample_reward as sample_gmm_reward, validate_gmm
                if population is not None and gaussian_block.get("profile_posteriors"):
                    raise ValueError("population GMM calibration cannot contain individual posteriors")
                factors = validate_gmm(gaussian_block, *bindings,
                                       available_actions=latent_block["encoder"].get("available_actions"))
                if gaussian_block.get("component_model_indices") is not None and gmm_return_only:
                    raise ValueError("persona-specific Gaussian rewards require the full joint sampling path")
                if gaussian_block.get("condition_on_profile_components") and (
                        gaussian_block["component_count"] != len(latent_block["mixture_weights"])):
                    raise ValueError("profile-conditioned Gaussian and actor groups must match")
                module = "choice_gmm" if choice_gmm_path else "reward_gmm"
            else:
                from simulate.v4.irl.fit_gaussian_rewards import sample_reward_policy, validate_gaussian
                validate_gaussian(gaussian_block, *bindings,
                                  available_actions=latent_block["encoder"].get("available_actions"))
                if (gaussian_block["component_count"] != len(latent_block["mixture_weights"]) or
                        gaussian_block["mixture_weights"] != latent_block["mixture_weights"]):
                    raise ValueError("Gaussian reward components differ from the frozen donor mixture")
                module = "fit_gaussian_rewards"
            if gmm_return_only:
                from simulate.v4.irl import conditional_return

                draw_return_offset = conditional_return.prepare_conditional_return(
                    gaussian_block, latent_block["component_offsets"], latent_block["return_activity"]["component_logit_offsets"],
                    available_actions=latent_block["encoder"].get("available_actions"))
                runtime_hashes["conditional_return"] = hashlib.sha256(Path(conditional_return.__file__).read_bytes()).hexdigest()
            else:
                gaussian_matrices = unpack_matrices(latent_block)
                if gmm_path:
                    gmm_policy = (prepare_bellman(latent_block) if choice_gmm_path
                                  else prepare_bellman(latent_block, gaussian_matrices))
            path = Path(__file__).parents[1] / "irl" / f"{module}.py"
            runtime_hashes[module] = hashlib.sha256(path.read_bytes()).hexdigest()
        continuous_shopping = gaussian_block is not None and not gmm_return_only
        return_state_path = self.settings.get("return_state_model_path")
        return_state_model = return_state_bytes = None
        if return_state_path:
            from simulate.v4.irl import return_state as private_state_model
            from .private_return import PrivateReturnState
            if return_model is None or model.get("source_contract", {}).get("clock_resolution", "second") != "second":
                raise ValueError("private retail return state requires a second-clock base return GLM")
            return_state_bytes = Path(return_state_path).read_bytes()
            return_state_model = json.loads(return_state_bytes)
            private_state_model.validate_model(return_state_model)
            if return_state_model.get("fit", {}).get("static_return_prior") is not None and not gmm_path:
                raise ValueError("action-only static-prior return state requires its persistent reward GMM")
            prior_fit = return_state_model.get("fit", {}).get("static_return_prior") or {}
            binding = return_state_model.get("runtime_gmm_fingerprint", prior_fit.get("population_model_fingerprint"))
            if binding is not None and binding != hashlib.sha256(json.dumps(
                    gaussian_block, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest():
                raise ValueError("private return state requires its exact frozen static reward GMM")
            for name, path in (("return_state", Path(private_state_model.__file__)),
                               ("private_return", Path(__file__).with_name("private_return.py"))):
                runtime_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        retention_mode = self.settings.get("retention_mode", "target")
        signup_mode = self.settings.get("signup_mode", "legacy_bounded_uniform")
        target = float(self.config["churn"]["target_rate"]) if retention_mode == "target" else None
        history_reference = _logit(np.asarray(return_model["calibration_reference_probabilities"])) if return_model else logits
        history_shift = _calibration(history_reference, target) if target is not None else 0.
        source_reference_activity = float(np.mean(_sigmoid(history_reference)))
        settings = self.settings
        source_observation_mode = settings.get("source_observation_mode", "synthetic_signup")
        if source_observation_mode not in {"synthetic_signup", "first_observed_entry_conditioned"}:
            raise ValueError("unknown source_observation_mode")
        max_events = int(settings.get("max_events_per_session", 64))
        if max_events < 2:
            raise ValueError("max_events_per_session must be at least two")
        fail_on_session_cap = settings.get("fail_on_session_cap", False)
        if type(fail_on_session_cap) is not bool:
            raise ValueError("fail_on_session_cap must be boolean")
        termination_mode = settings.get("session_termination_mode", "policy_end" if causal_policy is not None else "source_length")
        if termination_mode not in {"policy_end", "source_length"} or (termination_mode == "policy_end" and causal_policy is None):
            raise ValueError("session termination requires source_length or a learned policy_end actor")
        visit_timing_model = None
        visit_timing_path = settings.get("visit_timing_model_path")
        visit_timing_bytes = None
        timing_scopes = Counter()
        if visit_timing_path:
            from simulate.v4.irl.fit_visit_timing import sample_session_offsets, validate_model
            visit_timing_bytes = Path(visit_timing_path).read_bytes()
            visit_timing_model = json.loads(visit_timing_bytes)
            if population is not None:
                if visit_timing_model.get("source_sample_sha256") != model["source"]["sample_sha256"]:
                    raise ValueError("population shopping and visit timing must share the same source sample")
                visit_timing_model = population_timing.materialize_visit_timing(visit_timing_model, model["source"])
            validate_model(visit_timing_model)
            if visit_timing_model['horizon_days'] != activity_days:
                raise ValueError("visit timing and return model activity horizons differ")
            if any(visit_timing_model["source"].get(k) != model["source"].get(k) for k in ("files", "sample_modulus")):
                raise ValueError("visit timing must use the shopping model's exact native source sample")
            path = Path(__file__).parents[1] / "irl" / "fit_visit_timing.py"
            runtime_hashes["fit_visit_timing"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if source_observation_mode == "first_observed_entry_conditioned" and visit_timing_model is None:
            raise ValueError("conditioned first-observed entry requires its fitted source visit timing")
        count_conditioned_timing = (visit_timing_model is not None and visit_timing_model.get("schema_version") in (3, 4))
        memory_timing = visit_timing_model is not None and visit_timing_model.get("schema_version") == 4
        if memory_timing:
            path = Path(__file__).parents[1] / "irl" / "visit_count_memory.py"
            runtime_hashes["visit_count_memory"] = hashlib.sha256(path.read_bytes()).hexdigest()
        message_path = Path(self.config["toy"]["message_model_path"])
        message = json.loads(message_path.read_text())
        response_path = settings.get("coupon_response_model_path")
        purchase_response = None
        response_bytes = None
        if response_path:
            response_bytes = Path(response_path).read_bytes()
            purchase_response = json.loads(response_bytes)
            validate_response_model(purchase_response)
            fitter_path = Path(__file__).parents[1] / "irl" / "fit_tianchi_coupon.py"
            runtime_hashes["fit_tianchi_coupon"] = hashlib.sha256(fitter_path.read_bytes()).hexdigest()
        coupon_path = Path(self.config["toy"]["coupon_model_path"]) if purchase_response is None else None
        coupon_model = json.loads(coupon_path.read_text()) if coupon_path else None
        event_models, event_modules, event_provenance = {}, {}, {}
        for name in ("review",):
            path = settings.get(f"{name}_model_path")
            if not path:
                continue
            content = Path(path).read_bytes()
            artifact = json.loads(content)
            if population is not None:
                artifact = population_timing.materialize_review_model(artifact)
            module = importlib.import_module(f"simulate.v4.simulator.{name}_events")
            getattr(module, f"validate_{name}_model")(artifact)
            event_models[name], event_modules[name] = artifact, module
            event_provenance[name] = {"model_path": str(path), "model_sha256": hashlib.sha256(content).hexdigest(),
                                      "type": artifact.get("type")}
            for relative, root in ((f"{name}_events", Path(__file__).parent),
                                   (f"fit_{name}_events", Path(__file__).parents[1] / "irl")):
                runtime_hashes[relative] = hashlib.sha256((root / f"{relative}.py").read_bytes()).hexdigest()
        # A documented external email proxy supplies the mean, not identified coupon CATE.
        support = np.array([message["response_lift"][key] for key in ("positive", "neutral", "negative")])
        support *= float(message["visit_lift_scale"])
        proxy_mean = float(message["observed"]["pooled"]["visit_logit_shift"])
        low, high = -100.0, 100.0
        for _ in range(60):
            coefficient = (low + high) / 2
            weights = np.exp(coefficient * support - max(coefficient * support))
            weights /= weights.sum()
            if weights @ support < proxy_mean:
                low = coefficient
            else:
                high = coefficient
        response_weights = weights
        coupon_effects = settings.get("coupon_effect_calibration")
        canonical_path = settings.get("canonical_type_model_path")
        if coupon_effects is not None:
            from . import coupon_calibration
            from simulate.v4.irl.fit_visit_timing import first_session_share

            if purchase_response is None or visit_timing_model is None:
                raise ValueError("coupon effect calibration requires coupon redemption and visit timing models")
            if canonical_path:
                odds = coupon_effects.get("redemption_odds_multiplier")
                if type(odds) not in (int, float) or not math.isfinite(odds) or odds < 0:
                    raise ValueError("canonical redemption odds must be finite and nonnegative")
            else:
                coupon_calibration.validate_effect_calibration(coupon_effects, coupon_validity_days)
            runtime_hashes["coupon_calibration"] = hashlib.sha256(Path(coupon_calibration.__file__).read_bytes()).hexdigest()
            if not canonical_path:
                contact_until = t0 + pd.Timedelta(days=coupon_effects["contact_days"])
                price_until = t0 + pd.Timedelta(days=coupon_effects["price_days"])
                induced_purchase_weight = math.exp(np.clip(coupon_effects["induced_purchase_log_odds"], -40, 40))
                price_purchase_weight = math.exp(np.clip(coupon_effects["price_purchase_log_odds"], -40, 40))
        canonical_model = effect_model = None
        effect_path = settings.get("coupon_effect_model_path")
        if effect_path and not canonical_path:
            raise ValueError("learned coupon effects require configured canonical types")
        if canonical_path:
            from . import population_response
            from .canonical_response import response_offsets, shift_purchase_probabilities
            from .outcomes import paper_return_probability
            if population is None or not gmm_return_only or coupon_effects is None:
                raise ValueError("IRL canonical types require population profiles, conditional-return GMM and coupon effects")
            canonical_model = population_response.load_response(canonical_path, model, gaussian_block)
            if effect_path:
                from .population_effect import load_effect
                effect_model = load_effect(effect_path, canonical_model, model, gaussian_block)
                runtime_hashes["population_effect"] = hashlib.sha256(Path(__file__).with_name("population_effect.py").read_bytes()).hexdigest()
            runtime_hashes["population_response"] = hashlib.sha256(Path(population_response.__file__).read_bytes()).hexdigest()
            runtime_hashes["canonical_response"] = hashlib.sha256(Path(__file__).with_name("canonical_response.py").read_bytes()).hexdigest()
        coupon_use = float(coupon_model["groups"]["baseline"]["coupon_use_probability"]) if coupon_model else 0.0
        send_cost = int(settings.get("coupon_send_cost_minor", 100))
        if send_cost < 0:
            raise ValueError("coupon_send_cost_minor must be nonnegative")
        discount = float(settings.get("coupon_discount", 0.10))
        if discount != 0.10:
            raise ValueError("the declared experiment fixes the coupon discount at 10%")
        discount_minor(100, discount)
        frames = {name: [] for name in RAW_COLUMNS}
        frames["products"] = product_rows
        session_diagnostic_rows, diagnostic_rows, treatment_rows, coupon_response_rows = [], [], [], []
        review_diagnostic_rows = []
        max_candidates = max(100, n_customers * (100 if retention_mode == "source" else 10))
        supplied = self._frame(customers)
        history_schedule_path = settings.get("source_history_schedule_path")
        history_bank = None
        if history_schedule_path:
            from .source_history import load_history_schedule, draw_history_schedule, history_provenance
            if supplied is not None:
                raise ValueError("source history conditioning cannot also supply customer signup clocks")
            history_bank = load_history_schedule(history_schedule_path, model,
                history_days=history_days, eligibility_days=eligibility_days)
            runtime_hashes["source_history"] = hashlib.sha256(Path(__file__).with_name("source_history.py").read_bytes()).hexdigest()
            history_profile_indices = {row["profile_id"]: index for index, row in enumerate(profiles)}
        if supplied is not None:
            if (not {"customer_id", "signed_up_at"} <= set(supplied) or supplied.customer_id.isna().any()
                    or supplied.customer_id.astype(str).duplicated().any()):
                raise ValueError("customers require unique customer_id and signed_up_at; persona is not a fixed customer field")
            n_customers = len(supplied)
            if n_customers < 1 or (assignment_spec["mode"] == "auto" and (n_customers < 2 or n_customers % 2)):
                raise ValueError("supplied customer count must be even and at least two")
            max_candidates = n_customers
        if assignment_spec["mode"] != "auto":
            assignment_ids = (supplied.customer_id.astype(str).tolist() if supplied is not None
                else [f"U{i+1:07d}" for i in range(n_customers)])
            assign_coupons(assignment_ids, assignment_spec, seed=seed)

        def sample(profile, key, fallback, positive=False):
            group = model["home_groups"][profile["home_group"]]
            values = profile.get(key) or group.get(key) or model.get("distributions", {}).get(key) or fallback
            if positive:
                values = [value for value in values if value > 0] or fallback
            return values[int(rng.integers(len(values)))]

        def offered(profile):
            weights = {str(key): value for key, value in profile.get("product_weights", {}).items() if str(key) in products_by_id}
            if not weights:
                return str(rng.choice(catalog_ids))
            keys = list(weights)
            p = np.asarray(list(weights.values()), dtype=float)
            return keys[int(rng.choice(len(keys), p=p / p.sum()))]

        available_products = set(products_by_id)
        item_choice_scopes, item_choice_fallbacks = Counter(), Counter()

        def selected_item(profile, action, previous_action, previous_product, held=None, exposures=None):
            if population_item_kernel is not None:
                product, detail = sample_population_item(population_item_kernel, profile, action,
                    previous_action, previous_product, products_by_id, rng,
                    held=held, exposures=exposures, catalog_index=population_item_index)
                if product is None:
                    raise ValueError(f"no fitted population item support for {action}")
                item_choice_scopes[f"{action}:{detail.get('scope', 'population')}"] += 1
                if detail.get("fallback_reason"):
                    item_choice_fallbacks[f"{action}:{detail['fallback_reason']}"] += 1
                return product
            probabilities, detail = item_probabilities(
                item_kernel, profile["profile_id"], profile["home_group"], action,
                previous_action, previous_product, available_products, held)
            if not probabilities:
                raise ValueError(f"no source-supported {action} product in the available catalog")
            item_choice_scopes[f"{action}:{detail['preference_scope']}"] += 1
            if detail["fallback_reason"]:
                item_choice_fallbacks[f"{action}:{detail['fallback_reason']}"] += 1
            products = list(probabilities)
            p = np.asarray(list(probabilities.values()), dtype=float)
            return products[int(rng.choice(len(products), p=p / p.sum()))]

        checkout_banks, checkout_scopes, checkout_support = {}, Counter(), {}
        if _first_checkout_trace:
            if checkout_spending is None:
                raise ValueError("private checkout trace requires the materialized persistent-spending pool")
            from .checkout_diagnostics import record_intent, finish_checkout_trace, check_persistent_preference
            runtime_hashes["checkout_diagnostics"] = hashlib.sha256(Path(__file__).with_name("checkout_diagnostics.py").read_bytes()).hexdigest()

        def checkout_basket(profile, state, trace=None):
            if _first_checkout_trace:
                check_persistent_preference(state, profile["checkout_spending_preference"])
            group = model["home_groups"][profile["home_group"]]
            target_units = None
            for scope, key, templates in (
                ("profile", profile["profile_id"], profile.get("checkout_templates", [])),
                ("home_group", profile["home_group"], group.get("checkout_templates", [])),
                ("source_pool", "all", model.get("distributions", {}).get("checkout_templates", [])),
            ):
                cache_key = (scope, str(key))
                if cache_key not in checkout_banks:
                    baskets, weights = [], []
                    for template in templates:
                        basket = {}
                        for item in template["items"]:
                            quantity = item["quantity"]
                            if isinstance(quantity, bool) or not isinstance(quantity, (int, np.integer)) or quantity < 1:
                                raise ValueError("checkout template quantities must be positive integer unit proxies")
                            pid = str(item["product_id"])
                            basket[pid] = basket.get(pid, 0) + int(quantity)
                        count = template["observed_count"]
                        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
                            raise ValueError("checkout template frequencies must be observed positive integers")
                        if basket and set(basket) <= products_by_id.keys():
                            baskets.append(basket)
                            weights.append(count)
                    probabilities = np.asarray(weights, dtype=float)
                    if len(probabilities):
                        probabilities /= probabilities.sum()
                    checkout_banks[cache_key] = (baskets, probabilities)
                    if checkout_kernel is not None or checkout_spending is not None:
                        units = np.asarray([sum(basket.values()) for basket in baskets], dtype=int)
                        means = np.asarray([sum(products_by_id[pid]["unit_price_minor"] * quantity
                                                for pid, quantity in basket.items()) / sum(basket.values())
                                            for basket in baskets], dtype=float)
                        checkout_support[cache_key] = (np.asarray(weights, dtype=int), units, means)
                baskets, probabilities = checkout_banks[cache_key]
                if baskets:
                    if checkout_spending is not None:
                        _, units, means = checkout_support[cache_key]
                        personal_weights = state.setdefault("checkout_spending_weights", {})
                        if cache_key not in personal_weights:
                            personal_weights[cache_key] = fit_checkout_spending.spending_pool_weights(checkout_spending,
                                probabilities, units, means, profile["checkout_spending_preference"])
                        weighted = personal_weights[cache_key]
                        checkout_scopes[f"{scope}_persistent_spending_pool"] += 1
                        before = deepcopy(rng.bit_generator.state) if trace is not None else None
                        chosen = int(rng.choice(len(baskets), p=weighted))
                        if trace is not None:
                            record_intent(trace, units, means, probabilities, weighted, chosen,
                                profile["checkout_spending_preference"], before, rng.bit_generator.state)
                        return baskets[chosen].copy()
                    if checkout_kernel is not None:
                        frequencies, units, means = checkout_support[cache_key]
                        if scope == "profile":
                            remaining = state.setdefault("checkout_remaining", {}).setdefault(cache_key, frequencies.copy())
                            if remaining.sum():
                                index = int(rng.choice(len(baskets), p=remaining / remaining.sum()))
                                remaining[index] -= 1
                                checkout_scopes["profile_finite_observed_bank"] += 1
                                return baskets[index].copy()
                            target_units = int(units[int(rng.choice(len(baskets), p=probabilities))])
                            continue
                        if target_units is None and state.get("last_checkout_unit_mean") is not None:
                            target_units = int(units[int(rng.choice(len(baskets), p=probabilities))])
                        indices = np.flatnonzero(units == target_units) if target_units is not None else np.arange(len(baskets))
                        if not len(indices):
                            continue
                        weighted = checkout_pool_weights(checkout_kernel, probabilities[indices], means[indices],
                                                         state.get("last_checkout_unit_mean"))
                        index = int(indices[int(rng.choice(len(indices), p=weighted))])
                        checkout_scopes[f"{scope}_source_size_price_pool"] += 1
                        return baskets[index].copy()
                    checkout_scopes[scope] += 1
                    return baskets[int(rng.choice(len(baskets), p=probabilities))].copy()
            raise ValueError("catalog has no supported observed checkout template")

        def source_return_logit(local, profile_index, as_of, state):
            if return_model is None:
                return float(logits[profile_index])
            item_units = Counter()
            for item in local["order_items"]:
                item_units[item["order_id"]] += int(item["quantity"])
            quantities = {order["purchase_event_id"]: item_units[order["order_id"]] for order in local["orders"]}
            context = return_context([session["started_at"] for session in local["sessions"]], local["events"], as_of,
                                     purchase_item_units=quantities if checkout_episodes else None, model=return_model)
            value = float(_logit(return_probability(return_model, context)))
            if gmm_return_only:
                value += state["conditional_return_offset"]
            elif continuous_shopping:
                value += state["gaussian_reward"]["return_offset"]
            elif latent_return_offset is not None:
                value += latent_return_offset(model, state["latent_reward_component"])
            if return_state_model is not None:
                value += state["return_dynamics"].value_at(as_of)
            return value

        def auxiliary_rng(uid, kind):
            key = json.dumps(["source-event-stream-v1", seed, uid, kind]).encode()
            return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))

        def canonical_offsets(state, at):
            sent = state.get("coupon_sent_at")
            ages = [(at - sent).total_seconds() / 86400] if sent is not None and sent <= at else []
            return response_offsets(state["canonical_type_response"], ages)

        def flush_reviews(uid, state, local, until):
            if "review" not in event_models:
                return
            module, artifact = event_modules["review"], event_models["review"]
            while state["review_queue"] and state["review_queue"][0][0] < until:
                at, _, detail = heapq.heappop(state["review_queue"])
                if at >= end:
                    continue
                context = module.review_context(state["reviews"], at)
                rating = module.sample_rating(artifact, context, state["review_rng"])
                token = f"{uid}:E{len(local['events']) + 1}"
                row = {key: None for key in RAW_COLUMNS["events"]}
                row.update(event_id=token, customer_id=uid, event_at=at, event_type="review",
                           related_purchase_event_id=detail["purchase_event_id"], product_id=detail["product_id"],
                           order_line_no=detail["order_line_no"], rating=rating,
                           rating_kind="product_star_scenario")
                local["events"].append(row)
                state["reviews"].append({"event_at": at, "rating": rating, "product_id": detail["product_id"],
                                         "purchase_event_id": detail["purchase_event_id"]})
                detail.update(emitted=True, review_event_id=token, rating=rating, status="observed")

        def schedule_review(uid, state, purchased_at, purchase_token, order_id, basket):
            if "review" not in event_models:
                return
            module = event_modules["review"]
            # Olist counts responded orders; Amazon counts individual product reviews.
            responded_orders = list({row["purchase_event_id"]: row for row in state["reviews"]}.values())
            context = module.order_review_context(state["prior_orders"], responded_orders, purchased_at)
            selected = module.sample_review_schedule(event_models["review"], context, state["review_rng"])
            at = purchased_at + pd.Timedelta(seconds=selected["delay_seconds"]) if selected["scheduled"] else pd.NaT
            for line, product_id in enumerate(basket, 1):
                detail = {"customer_id": uid, "order_id": order_id, "purchase_event_id": purchase_token,
                          "product_id": product_id, "order_line_no": line,
                          "purchased_at": purchased_at, "scheduled_at": at, **selected,
                          "emitted": False, "review_event_id": None, "rating": None,
                          "status": "censored" if pd.notna(at) and at >= end else "scheduled" if selected["scheduled"] else "not_scheduled"}
                state["review_diagnostics"].append(detail)
                if selected["scheduled"]:
                    heapq.heappush(state["review_queue"], (at, len(state["review_diagnostics"]), detail))
            state["prior_orders"].append(purchased_at)

        def timing_context_at(local, at):
            if not count_conditioned_timing:
                return {}
            clocks = [row["started_at"] for row in local["sessions"]]
            context = {"prior_session_count": sum(at - activity_window <= when < at for when in clocks)}
            if memory_timing:
                # Missing pre-observation history uses the declared four-week fallback, never invented zeros.
                context["older_session_count"] = (sum(at - 2 * activity_window <= when < at - activity_window for when in clocks)
                                                   if at - 2 * activity_window >= start else None)
            return context

        def run_session(uid, profile, state, local, when, upper, treatment=False,
                        *, next_start=None, induced_visit=False, session_origin=None):
            """One shopping session; natural and receipt visits share all draws/state updates."""
            sid = f"{uid}:S{state['sessions'] + 1}"
            session_start = when
            processed_at = when
            expire_cart(state["cart"], state["cart_last_added"], when, self.cart_expiry_period)
            cart_quantity_after = sum(state["cart"].values())
            state["sessions"] += 1
            if state.get("coupon_pending") and treatment and t0 <= when < coupon_expires_at:
                # Receipt = visit: the sent coupon is claimed on the first visit after sending.
                state.update(coupon_pending=False, coupon_received_at=when, received_session_id=sid)
            if return_state_model is not None:
                return_eta_at_start = state["return_dynamics"].begin_session(when)
                return_eta_updates_at_start = state["return_dynamics"].updates
            previous, in_session, prior_gap = "start", 0, 0.0
            previous_run_length = 0
            shopping_history = state.get("shopping_history")
            if shopping_history is not None:
                shopping_history.begin_session(sid, when)
            offer_seen = None
            previous_category = None
            previous_product = None
            product = None if uses_item_model else offered(profile)
            if product is None:
                price = None
            else:
                price = products_by_id[product]["unit_price_minor"]
            def event(kind, pid=None, quantity=None, offer=None):
                token = f"{uid}:E{len(local['events']) + 1}"
                local["events"].append({"event_id": token, "customer_id": uid, "session_id": sid,
                    "event_at": when, "event_type": kind, "product_id": pid,
                    "quantity": quantity, "unit_price_minor": products_by_id[pid]["unit_price_minor"] if pid is not None else None,
                    "offer_product_id": offer, "offer_unit_price_minor": products_by_id[offer]["unit_price_minor"] if offer is not None else None,
                    "related_purchase_event_id": None, "coupon_id": None, "order_line_no": None, "discount_minor": None,
                    "rating": None, "rating_kind": None, "contact_id": None})
                if kind == "coupon_usage":
                    return token
                if pid is not None and kind in {"view", "cart", "remove_from_cart"}:
                    state["item_exposures"][pid] += quantity or 1
                if state["first_event_at"] is None:
                    state["first_event_at"] = when
                state["reference_price"] = (state["price_sum"] / state["price_count"] if state["price_count"]
                                            else model.get("reference_price_minor", profile["preferred_price_minor"]))
                observed_product = pid if pid is not None else offer
                if observed_product is not None and kind != "purchase":
                    state["price_sum"] += products_by_id[observed_product]["unit_price_minor"]
                    state["price_count"] += 1
                return token
            length_key = "session_choice_lengths" if checkout_episodes else "session_lengths"
            if causal_policy is not None and termination_mode == "policy_end":
                decision_limit, limited, termination_reason = max_events, True, "max_events"
            else:
                observed_length = int(sample(profile, length_key, [1], positive=True))
                limited = observed_length > max_events
                termination_reason = "max_events" if limited else "donor_length"
                decision_limit = min(observed_length, max_events)
            for decision in range(decision_limit):
                expire_cart(state["cart"], state["cart_last_added"], when, self.cart_expiry_period)
                flush_reviews(uid, state, local, when)
                category = previous_category or (products_by_id[product]["category_id"] if product is not None else None)
                context = {"previous_action": previous, "unit_price_minor": price if offer_seen is not None else None,
                    "reference_price_minor": state["reference_price"], "cart_quantity": state["cart"][product] if offer_seen is not None else 0,
                    "cart_total_quantity": sum(state["cart"].values()),
                    "days_since_first_observed": (when - state["first_event_at"]).total_seconds() / 86400 if state["first_event_at"] is not None else 0.0,
                    "days_since_purchase": (when - state["last_purchase"]).total_seconds() / 86400 if state["last_purchase"] is not None else None,
                    "purchase_count": state["purchased_units"], "product_purchase_count": state["purchased_products"][product] if offer_seen is not None else 0,
                    "purchase_in_current_session": state.get("last_purchase_session") == sid,
                    "category_purchase_share": state["purchased_categories"][category] / max(1, state["purchased_units"]),
                    "session_event_count": in_session, "session_decision_count": decision,
                    "observed_session_number": state["sessions"],
                    "prior_gap_seconds": prior_gap}
                if shopping_history is not None:
                    context.update(shopping_history.snapshot(when))
                    context["previous_action_run_length"] = previous_run_length
                if latent_block is not None:
                    probabilities = (causal_policy(model, context, None if gmm_path else state["latent_reward_component"],
                                     state["gaussian_reward"]["policy"]) if continuous_shopping else
                                     causal_policy(model, context, state["latent_reward_component"]))
                elif causal_policy is not None:
                    probabilities = causal_policy(model, context)
                elif decision == 0:
                    first_counts = profile.get("session_first_action_counts", {"view": profile["observed_sessions"]})
                    probabilities = {key: float(first_counts.get(key, 0)) for key in ("view", "cart", "remove", "purchase", "end")}
                else:
                    probabilities = choice_probabilities(model, context)
                    baseline = model["validation"]["frequency_baseline_probabilities"]
                    counts = profile["decision_action_counts"] if checkout_episodes else profile["action_counts"]
                    total = sum(counts.values()) + profile["observed_sessions"]
                    for action in probabilities:
                        if donor_prior is not None:
                            probabilities[action] *= donor_weights[profile["profile_id"]][action]
                        else:
                            count_a = profile["observed_sessions"] if action == "end" else counts.get(action, 0)
                            probabilities[action] *= ((count_a + 0.5) / (total + 2.5)) / max(1e-6, baseline[action])
                    if donor_purchase_timing is not None:
                        probabilities["purchase"] *= donor_purchase_timing(donor_prior, context)
                if not any(state["cart"].values()):
                    probabilities["remove"] = 0.0
                if causal_policy is None or termination_mode == "source_length":
                    probabilities["end"] = 0.0
                actions = list(probabilities)
                p = np.array(list(probabilities.values()), dtype=float)
                if not p.sum():
                    # An observed remove-only start with unknown initial cart cannot be fabricated in a complete empty-cart history.
                    limited = True
                    termination_reason = "infeasible_initial_action" if decision == 0 else "no_nonterminal_support"
                    break
                gap_key = "choice_gap_seconds" if checkout_episodes else "event_gap_seconds"
                next_time, gap_rng_state = None, None
                paper_effect = canonical_model is not None and treatment and t0 <= when < t0 + pd.Timedelta(weeks=5)
                legacy_effect = (canonical_model is None and coupon_effects is not None and treatment and t0 <= when < coupon_expires_at
                        and (when < price_until or (induced_visit and when < contact_until))
                        and (state["last_purchase"] is None or state["last_purchase"] < t0))
                if paper_effect:
                    # The action decision precedes latency and later receipts.
                    p = shift_purchase_probabilities(p, canonical_offsets(state, when)["purchase"],
                        purchase_index=actions.index("purchase"))
                if legacy_effect:
                    # Keep the seeded action draw before the gap while gating the odds at the emitted time.
                    action_draw = rng.random()
                    gap_rng_state = rng.bit_generator.state if decision and probabilities.get("end", 0.) else None
                    gap = float(sample(profile, gap_key, [0.0])) if decision else 0.0
                    next_time = when + pd.Timedelta(seconds=gap)
                    purchase_index = actions.index("purchase")
                    if induced_visit and next_time < contact_until:
                        p[purchase_index] *= induced_purchase_weight
                    if next_time < price_until:
                        p[purchase_index] *= price_purchase_weight
                    cdf = (p / p.sum()).cumsum()
                    cdf /= cdf[-1]
                    action = actions[cdf.searchsorted(action_draw, side="right")]
                else:
                    action = actions[int(rng.choice(len(actions), p=p / p.sum()))]
                if action == "end":
                    record_first_planned_action(state, t0, when, when, dict(zip(actions, p)), action, context)
                    if gap_rng_state is not None:
                        rng.bit_generator.state = gap_rng_state
                    limited, termination_reason = False, "causal_policy_end"
                    break
                if next_time is None:
                    gap = float(sample(profile, gap_key, [0.0])) if decision else 0.0
                    next_time = when + pd.Timedelta(seconds=gap)
                record_first_planned_action(state, t0, when, next_time, dict(zip(actions, p)), action, context)
                if next_time >= upper or (next_start is not None and next_time > next_start):
                    limited, termination_reason = True, "scheduled_next_start" if next_start is not None and next_start < upper else "window_end"
                    break
                flush_reviews(uid, state, local, next_time)
                expire_cart(state["cart"], state["cart_last_added"], next_time, self.cart_expiry_period)
                if action == "remove" and not any(state["cart"].values()):
                    processed_at = next_time
                    limited, termination_reason = True, "cart_expired_before_remove"
                    break
                when, prior_gap = next_time, gap
                decision_offer = offer_seen
                interaction_units = 1
                if action == "view":
                    if uses_item_model:
                        product = selected_item(profile, "view", previous, previous_product,
                                                state["cart"], state["item_exposures"])
                    elif decision:
                        product = offered(profile)
                    price = products_by_id[product]["unit_price_minor"]
                    event("view", product, offer=decision_offer)
                    offer_seen = product
                    previous_product = product
                    previous_category = products_by_id[product]["category_id"]
                elif action == "cart":
                    added = (selected_item(profile, "cart", previous, previous_product,
                                           state["cart"], state["item_exposures"])
                             if uses_item_model else product)
                    state["cart"][added] += 1
                    state["cart_last_added"][added] = when
                    event("cart", added, 1, decision_offer)
                    previous_product = added
                    previous_category = products_by_id[added]["category_id"]
                elif action == "remove":
                    held = [pid for pid, quantity in state["cart"].items() if quantity > 0]
                    removed = (selected_item(profile, "remove", previous, previous_product,
                                             state["cart"], state["item_exposures"])
                               if uses_item_model else str(rng.choice(held)))
                    state["cart"][removed] -= 1
                    event("remove_from_cart", removed, 1, decision_offer)
                    previous_product = removed
                    previous_category = products_by_id[removed]["category_id"]
                elif action == "purchase":
                    if checkout_episodes:
                        trace = ({} if _first_checkout_trace and t0 <= when < t0+pd.Timedelta(weeks=4)
                            and "first_checkout_trace" not in state else None)
                        basket = checkout_basket(profile, state, trace=trace)
                        basket = align_checkout_basket(basket, profile, products_by_id, rng, cart=state["cart"],
                            cart_fulfillment=checkout_spending.get("cart_fulfillment") if checkout_spending else None,
                            item_choice=population_item_kernel, item_exposures=state["item_exposures"],
                            **({"trace": trace} if trace is not None else {}))
                        held_units = sum(min(state["cart"][pid], quantity) for pid, quantity in basket.items())
                        interaction_units = sum(basket.values())
                        source = "cart" if held_units == interaction_units else "mixed" if held_units else "buy_now"
                    else:
                        basket = {pid: quantity for pid, quantity in state["cart"].items() if quantity > 0}
                        source = "cart" if basket else "buy_now"
                        basket = basket or {product: 1}
                    token = event("purchase", offer=decision_offer)
                    order_id = f"{uid}:O{state['purchases'] + 1}"
                    gross = sum(quantity * products_by_id[pid]["unit_price_minor"] for pid, quantity in basket.items())
                    response_record = state.get("coupon_response")
                    use_coupon = (treatment and not state["coupon_used"]
                                  and state["coupon_received_at"] is not None
                                  and state["coupon_received_at"] <= when < coupon_expires_at)
                    target_line, target_product = max(enumerate(basket, 1),
                        key=lambda item: (products_by_id[item[1]]["unit_price_minor"], -item[0]))
                    reduction = discount_minor(products_by_id[target_product]["unit_price_minor"], discount) if use_coupon else 0
                    local["orders"].append({"order_id": order_id, "purchase_event_id": token, "checkout_source": source,
                        "coupon_id": f"{uid}:C1" if use_coupon else None,
                        "gross_minor": gross, "discount_minor": reduction, "paid_minor": gross - reduction})
                    for line, (pid, quantity) in enumerate(basket.items(), 1):
                        local["order_items"].append({"order_id": order_id, "line_no": line, "product_id": pid,
                            "quantity": quantity, "unit_price_minor": products_by_id[pid]["unit_price_minor"]})
                        state["purchased_products"][pid] += quantity
                        state["item_exposures"][pid] += quantity
                        state["purchased_categories"][products_by_id[pid]["category_id"]] += quantity
                        state["purchased_units"] += quantity
                        # Source uses the last item interaction; aggregate checkout retains that item-level proxy.
                        previous_category = products_by_id[pid]["category_id"]
                        previous_product = pid
                        unit = products_by_id[pid]["unit_price_minor"]
                        prior_count = state["price_count"] + quantity - 1
                        state["reference_price"] = ((state["price_sum"] + (quantity - 1) * unit) / prior_count
                                                    if prior_count else model.get("reference_price_minor", profile["preferred_price_minor"]))
                        state["price_sum"] += quantity * unit
                        state["price_count"] += quantity
                        if source in {"cart", "mixed"}:
                            state["cart"][pid] -= min(state["cart"][pid], quantity)
                    if checkout_episodes and trace is not None:
                        finish_checkout_trace(trace, cart_after=state["cart"], order_id=order_id, gross_minor=gross)
                        trace["purchased_at"] = when.isoformat()
                        state["first_checkout_trace"] = trace
                    if use_coupon:
                        event("coupon_usage", target_product, 1)
                        local["events"][-1].update(related_purchase_event_id=token, coupon_id=f"{uid}:C1",
                                                   order_line_no=target_line, discount_minor=reduction)
                    if checkout_episodes and interaction_units > 1:
                        prior_gap = 0.0
                    state["purchases"] += 1
                    state["last_purchase"] = when
                    state["last_purchase_session"] = sid
                    if checkout_kernel is not None:
                        state["last_checkout_unit_mean"] = gross / interaction_units
                    state["coupon_used"] |= use_coupon
                    schedule_review(uid, state, when, token, order_id, basket)
                    if use_coupon and purchase_response is not None:
                        response_record.update(opportunity_at=when, baseline_action="purchase",
                                               coupon_used=True, purchase_event_id=token)
                if shopping_history is not None:
                    shopping_history.record_action(sid, when, action, quantity=interaction_units,
                        view_price_minor=price if action == "view" else None)
                previous_run_length = previous_run_length + 1 if action == previous else 1
                previous = action
                in_session += interaction_units
                cart_quantity_after = sum(state["cart"].values())
            if shopping_history is not None:
                shopping_history.end_session(sid, when, completed=termination_reason in {"causal_policy_end", "donor_length"})
            local["sessions"].append({"session_id": sid, "customer_id": uid, "started_at": session_start, "ended_at": when})
            session_diagnostic_rows.append({"customer_id": uid, "session_id": sid, "as_of_at": when,
                "session_started_at": session_start, "cart_quantity_after": cart_quantity_after,
                "truncated_session": limited, "termination_reason": termination_reason})
            if session_origin is not None:
                session_diagnostic_rows[-1]["session_origin"] = session_origin
            if fail_on_session_cap and termination_reason == "max_events":
                raise ValueError(f"Main session cap reached ({max_events}); customer={uid}, session={sid}; candidate is unscorable")
            if return_state_model is not None:
                dynamics = state["return_dynamics"]
                dynamics.complete_session(when, termination_reason, bool(limited))
                session_diagnostic_rows[-1].update(return_eta_at_session_start=float(return_eta_at_start),
                    return_eta_known_updates_at_start=return_eta_updates_at_start,
                    return_eta_pending_completions=len(dynamics.pending))
            # Cancellation may process expiry after the last observed action.
            # Preserve that raw end clock, but never schedule back into an
            # earlier cart state after processing the future cancellation.
            state["last_end"] = max(when, processed_at)
            return sid

        receipt_hours = None
        def coupon_visit(uid, profile, state, local, upper):
            """ST/P always visit to use a sent coupon; the visit claims it (receipt = visit)."""
            nonlocal receipt_hours
            response = state.get("canonical_type_response") or {}
            if response.get("canonical_type") not in MUST_VISIT_TYPES:
                return
            if receipt_hours is None:
                receipt_hours = receipt_hour_probabilities(visit_timing_model, model)
            at = receipt_at(seed, uid, t0, receipt_hours)
            if state["last_end"] is not None:
                at = max(at, state["last_end"] + pd.Timedelta(seconds=1))
            flush_reviews(uid, state, local, at)
            run_session(uid, profile, state, local, at, upper, True, session_origin="coupon_visit")
            state["receipt_session_end"] = state["last_end"]

        def user_segment(uid, profile, signed, lower, upper, probability, state, local, treatment=False,
                         baseline_probability=None, history_starts=None):
            """Fitted activity-window probability, conditional timing and shopping choice."""
            flush_reviews(uid, state, local, lower)
            if history_starts is not None and (upper > t0 or treatment or baseline_probability is not None):
                raise ValueError("conditioned source history clocks are strictly pre-intervention only")
            activity_draw = rng.random()
            active = bool(history_starts) if history_starts is not None else activity_draw < probability
            induced_visit = baseline_probability is not None and activity_draw >= baseline_probability
            if lower <= signed < upper:
                active = True
            baseline_active = baseline_probability is not None and activity_draw < baseline_probability
            if not (active or baseline_active):
                expire_cart(state["cart"], state["cart_last_added"], upper, self.cart_expiry_period)
                flush_reviews(uid, state, local, upper)
                return
            scheduled = None
            if history_starts is not None:
                scheduled = list(history_starts)
                if not scheduled or any(not max(lower, signed) <= at < upper for at in scheduled):
                    raise ValueError("conditioned source history START lies outside its strict past window")
                count, when = len(scheduled), scheduled[0]
            elif visit_timing_model is not None:
                entry = lower <= signed < upper
                prior_count = sum(lower - activity_window <= row["started_at"] < lower for row in local["sessions"])
                prior_active = prior_count > 0
                timing_key = profile["home_group"] if population is not None else profile["profile_id"]
                timing_context = timing_context_at(local, lower)
                offsets, scope = sample_session_offsets(visit_timing_model, timing_key, entry, prior_active, rng, **timing_context)
                timing_scopes[scope] += 1
                if entry and source_observation_mode == "first_observed_entry_conditioned":
                    if not offsets:
                        raise ValueError("conditioned first-observed entry requires a nonempty source schedule")
                    offsets = [value - min(offsets) for value in offsets]
                    anchor = signed
                else:
                    anchor = signed.normalize() if entry else lower
                scheduled = [anchor + pd.Timedelta(seconds=value) for value in offsets]
                scheduled = [at for at in scheduled if max(lower, signed) <= at < upper]
                if state.get("receipt_session_end") is not None:
                    earliest = state["receipt_session_end"] + pd.Timedelta(seconds=1)
                    scheduled = [max(at, earliest) for at in scheduled if max(at, earliest) < upper]
                count = len(scheduled)
                if not count or (canonical_model is None and baseline_probability is not None and
                                 not (active if scheduled[0] < contact_until else baseline_active)):
                    expire_cart(state["cart"], state["cart_last_added"], upper, self.cart_expiry_period)
                    flush_reviews(uid, state, local, upper)
                    return
                when = scheduled[0]
            else:
                count = int(sample(profile, "session_counts_active_30d", [1], positive=True))
                # shortcut: independent bounded timing can clip planned visits; native joint templates are used when configured.
                available = (upper - max(lower, signed)).total_seconds()
                if state.get("receipt_session_end") is not None:
                    available = (upper - max(lower, signed, state["receipt_session_end"] + pd.Timedelta(seconds=1))).total_seconds()
                if available <= 1:
                    expire_cart(state["cart"], state["cart_last_added"], upper, self.cart_expiry_period)
                    return
                first_gap = float(sample(profile, "idle_gap_seconds", [1.0], positive=True))
                when = max(lower, signed) + pd.Timedelta(seconds=min(first_gap, available * rng.random()))
                if state.get("receipt_session_end") is not None:
                    # Same draw, shifted to start after the coupon visit.
                    when += max(lower, signed, state["receipt_session_end"] + pd.Timedelta(seconds=1)) - max(lower, signed)
                if state["last_end"] is not None:
                    when = max(when, state["last_end"] + pd.Timedelta(seconds=1))
            for session_index in range(count):
                session_upper = upper
                if scheduled is not None:
                    when = scheduled[session_index]
                    if canonical_model is not None and baseline_probability is not None:
                        shift = canonical_offsets(state, when)["return"]
                        visit_probability = shift_return_probability(baseline_probability, shift)
                        if activity_draw >= visit_probability:
                            continue
                    if session_index + 1 < count:
                        session_upper = scheduled[session_index + 1]
                    if state["last_end"] is not None and when < state["last_end"]:
                        raise ValueError("scheduled source sessions must not overlap a generated session")
                if when >= (upper if scheduled is not None else upper - pd.Timedelta(seconds=1)):
                    break
                run_session(uid, profile, state, local, when, upper, treatment,
                    next_start=session_upper if scheduled is not None else None, induced_visit=induced_visit)
                if scheduled is None:
                    idle = float(sample(profile, "idle_gap_seconds", [1.0], positive=True))
                    when = state["last_end"] + pd.Timedelta(seconds=max(1.0, idle))
            expire_cart(state["cart"], state["cart_last_added"], upper, self.cart_expiry_period)
            flush_reviews(uid, state, local, upper)

        donors = []
        candidates = 0
        initial_bank_reuse = None
        if _initial_bank is not None:
            if (canonical_model is None or population is None or not gmm_return_only or target is not None
                    or customers is not None or products is not None):
                raise ValueError("private prefix reuse requires the original native canonical population")
            from .initial_bank import load_initial_bank
            donors, prefix_diagnostics, candidates, outer_state, initial_bank_reuse = load_initial_bank(
                _initial_bank, self.config, seed=seed, customers=n_customers, mode=mode, start=start, t0=t0,
                model=model, products=products_by_id, canonical=canonical_model, engine_path=__file__,
                tracing=_first_checkout_trace)
            session_diagnostic_rows.extend(prefix_diagnostics)
            rng.bit_generator.state = outer_state
            for _, _, _, _, state, _ in donors:
                private = state["canonical_type_response"]
                private.update(population_response.effect_response(canonical_model,
                    private["canonical_type"], state["latent_reward_component"],
                    **({"effect_model": effect_model, "coefficients": private["latent_coefficients"]} if effect_model is not None else {})))
        while len(donors) < n_customers and candidates < max_candidates:
            history_starts = None
            if history_bank is not None:
                profile_id, history_starts = draw_history_schedule(history_bank, rng, t0, earliest=start)
                index = history_profile_indices[profile_id]
                profile = profiles[index]
            elif population is not None:
                index, profile = None, draw_profile(candidates)
            else:
                index = int(rng.integers(len(profiles)))
                profile = profiles[index]
            uid = str(supplied.iloc[candidates].customer_id) if supplied is not None else f"U{len(donors) + 1:07d}"
            if history_starts is not None:
                signed = history_starts[0]
            elif supplied is not None:
                signed = pd.Timestamp(supplied.iloc[candidates].signed_up_at)
                if signed.tzinfo is None:
                    raise ValueError("signed_up_at must include timezone")
                signed = signed.tz_convert("UTC")
            else:
                span = (max(1, int((t0 - start).days)) if signup_mode == "full_history_uniform"
                        else max(1, min(150, int((t0 - start).days) - 31)))
                signed = start + pd.Timedelta(days=int(rng.integers(span)))
            if not start <= signed < t0:
                raise ValueError("signup must precede the experimental snapshot within observation")
            state = {"sessions": 0, "purchases": 0, "purchased_units": 0, "cart": Counter(), "cart_last_added": {},
                     "item_exposures": Counter(),
                     "purchased_products": Counter(), "purchased_categories": Counter(), "last_purchase": None,
                     "last_end": None, "coupon_used": False,
                     "price_sum": 0, "price_count": 0, "reference_price": None, "first_event_at": None,
                     "will_use_coupon": rng.random() < coupon_use}
            if latent_sampler is not None:
                if gmm_path and continuous_shopping:
                    component, scope, state["gaussian_reward"] = sample_gmm_reward(
                        gaussian_block, factors, gmm_policy, profile["profile_id"], rng,
                        **({"profile_components": profile.get("component_probabilities",
                            latent_block.get("profile_posteriors", {}).get(profile["profile_id"], latent_block["mixture_weights"]))}
                           if gaussian_block.get("condition_on_profile_components") else {}))
                else:
                    if population is not None:
                        probabilities = profile["component_probabilities"]
                        component = int(rng.choice(len(probabilities), p=probabilities))
                        scope = "synthetic_population_group"
                    else:
                        component, scope = latent_sampler(model, profile["profile_id"], rng)
                    if gmm_return_only:
                        state["conditional_return_offset"] = draw_return_offset(
                            component, auxiliary_rng(f"{uid}:{candidates}", "conditional_return"))
                    elif continuous_shopping:
                        state["gaussian_reward"] = sample_reward_policy(model, gaussian_block, component, rng,
                                                                        matrices=gaussian_matrices)
                state.update(latent_reward_component=component, latent_assignment_scope=scope,
                             shopping_history=ShoppingHistory(start))
            if canonical_model is not None:
                coefficients = [*latent_block["component_offsets"][component], state["conditional_return_offset"]]
                state["canonical_type_response"] = population_response.sample_response(
                    canonical_model, coefficients, profile["home_group"],
                    auxiliary_rng(f"{uid}:{candidates}", "canonical_type"))
                state["canonical_type_response"].update(population_response.effect_response(
                    canonical_model, state["canonical_type_response"]["canonical_type"], component,
                    **({"effect_model": effect_model, "coefficients": coefficients} if effect_model is not None else {})))
            state.update(review_rng=auxiliary_rng(uid, "review"),
                         reviews=[], prior_orders=[], review_queue=[], review_diagnostics=[])
            if return_state_model is not None:
                state["return_dynamics"] = PrivateReturnState(
                    return_state_model, auxiliary_rng(f"{uid}:{candidates}", "return_state"))
            local = {key: [] for key in ("sessions", "events", "orders", "order_items")}
            old_diagnostics_size = len(session_diagnostic_rows)
            if history_starts is not None:
                user_segment(uid, profile, signed, signed, t0, 1., state, local, history_starts=history_starts)
            else:
                window = t0
                windows = []
                while window > signed:
                    windows.append((max(window - activity_window, signed), window))
                    window -= activity_window
                for lower, upper in reversed(windows):
                    probability = float(_sigmoid(source_return_logit(local, index, lower, state) + history_shift))
                    user_segment(uid, profile, signed, lower, upper, probability, state, local)
            eligible = any(eligibility_start <= row["started_at"] < t0 for row in local["sessions"])
            if history_days:
                eligible = eligible and state["first_event_at"] is not None and state["first_event_at"] <= history_cutoff
            candidates += 1
            if not eligible:
                del session_diagnostic_rows[old_diagnostics_size:]
                if supplied is not None:
                    raise ValueError("supplied customers must be eligible for the declared active-customer experiment and meet min_customer_history_days")
                continue
            donors.append((uid, index, profile, signed, state, local))
            if len(donors) % 1000 == 0:
                LOGGER.info("Eligible history: %s/%s customers (%s candidates)", len(donors), n_customers, candidates)
        if len(donors) != n_customers:
            raise ValueError("unable to populate the eligible active-customer panel; check min_customer_history_days and observation period")
        preference_check_start = t0 if initial_bank_reuse is not None else start
        if count_conditioned_timing:
            for _, _, _, _, state, local in donors:
                state["snapshot_timing_context"] = timing_context_at(local, t0)
        snapshot_logits = np.array([source_return_logit(local, index, t0, state) for _, index, _, _, state, local in donors])
        if return_state_model is not None:
            for _, _, _, _, state, _ in donors:
                state["return_eta_at_snapshot"] = state["return_dynamics"].value_at(t0)
        outcome_shift = _calibration(snapshot_logits, target) if target is not None else 0.
        if coupon_effects is not None and canonical_model is None:
            if count_conditioned_timing:
                contact_keys = [uid for uid, *_ in donors]
                contact_shares = {uid: first_session_share(visit_timing_model,
                    profile["home_group"] if population is not None else profile["profile_id"],
                    True, coupon_effects["contact_days"], **state["snapshot_timing_context"])
                    for uid, _, profile, _, state, _ in donors}
            else:
                contact_keys = [profile["home_group"] if population is not None else profile["profile_id"]
                                for _, _, profile, _, _, _ in donors]
                contact_shares = {key: first_session_share(visit_timing_model, key, True, coupon_effects["contact_days"])
                                  for key in sorted(set(contact_keys))}
            support = coupon_calibration.calibrate_contact_support(
                snapshot_logits + outcome_shift, np.array([contact_shares[key] for key in contact_keys]),
                support, response_weights, coupon_effects["contact_visit_lift"])
        legacy_assignments = None
        if assignment_spec["mode"] == "auto":
            legacy_assignments = np.array([1] * (n_customers // 2) + [0] * (n_customers - n_customers // 2))
            rng.shuffle(legacy_assignments)
        if _initial_bank_callback is not None:
            if canonical_model is None or population is None or not gmm_return_only or target is not None:
                raise ValueError("private validation bank requires the native source-retention canonical population")
            from . import population_calibration
            bank = []
            for position, ((uid, index, profile, signed, state, local), snapshot_logit) in enumerate(zip(donors, snapshot_logits)):
                events = local["events"]
                flags = {"active_past4w": any(t0-pd.Timedelta(weeks=4) <= s["started_at"] < t0 for s in local["sessions"]),
                    "observed_history_13w": state["first_event_at"] is not None and state["first_event_at"] <= t0-pd.Timedelta(weeks=13),
                    "no_purchase_past4w": not any(e["event_type"] == "purchase" and t0-pd.Timedelta(weeks=4) <= e["event_at"] < t0 for e in events),
                    "quiet_past2w": not any(e["event_type"] in {"view", "purchase"} and t0-pd.Timedelta(weeks=2) <= e["event_at"] < t0 for e in events),
                    "observed_prior30d_before_quiet": any(e["event_type"] in {"view", "purchase"}
                        and t0-pd.Timedelta(days=44) <= e["event_at"] < t0-pd.Timedelta(weeks=2) for e in events)}
                # Potential timing exists independently of the activity gate. Use
                # private noise, not the live stream; inactive customers retain a
                # complete first-window bank for analytical gate integration.
                noise = auxiliary_rng(uid, "coupon-calibrated-outcome")
                draw = float(noise.random())
                timing_context = timing_context_at(local, t0)
                offsets, scope = sample_session_offsets(visit_timing_model, profile["home_group"], False,
                    timing_context["prior_session_count"] > 0, noise, **timing_context)
                potential = [t0 + pd.Timedelta(seconds=float(value)) for value in offsets]
                potential = [at for at in potential if t0 <= at < t0 + activity_window]
                private = state["canonical_type_response"]
                bank.append({"index": position, "customer_id": uid, "actor": state["latent_reward_component"],
                    "canonical_type": private["canonical_type"], "canonical_probabilities": list(private["canonical_probabilities"]),
                    "signed_up_at": signed, "as_of_at": t0, "profile_index": index, "profile": profile,
                    "state": state, "local": local, "baseline_return_logit": float(snapshot_logit), "cohort_flags": flags,
                    "first_window": {"baseline_probability": float(_sigmoid(snapshot_logit + outcome_shift)),
                        "activity_draw": draw, "potential_start_times": potential, "timing_context": timing_context, "scope": scope}})

            def continue_snapshot(entry, parameters, treatment, days=42):
                nonlocal rng
                if type(treatment) in (int, bool) and treatment in (0, 1):
                    arm = "receipt" if treatment else "control"
                elif isinstance(treatment, str) and treatment in {"control", "visit_only", "receipt", "zero_effect_receipt"}:
                    arm = treatment
                else:
                    raise ValueError("private continuation requires control, visit_only, receipt or zero_effect_receipt")
                if type(days) is not int or not 1 <= days <= 42:
                    raise ValueError("private continuation requires at most six weeks")
                treatment = arm in {"receipt", "zero_effect_receipt"}
                parameters = (None if parameters is None else population_calibration.effect_parameters(parameters))
                if parameters is not None and any(parameters[key] not in (0., 1.)
                        for key in ("purchase_strength", "return_strength")):
                    raise ValueError("private validation only permits zero or unit effect multipliers")
                uid, profile, signed = entry["customer_id"], entry["profile"], entry["signed_up_at"]
                state, local = deepcopy((entry["state"], entry["local"]))
                private = state["canonical_type_response"]
                private.update(population_response.effect_response(canonical_model, private["canonical_type"],
                    state["latent_reward_component"],
                    **({"effect_model": effect_model, "coefficients": private["latent_coefficients"]} if effect_model is not None else {})))
                if parameters is not None:
                    private["purchase_offset"] *= parameters["purchase_strength"]
                    private["return_offset"] *= parameters["return_strength"]
                if arm == "zero_effect_receipt":
                    private["purchase_offset"] = private["return_offset"] = 0.
                if treatment:
                    state.update(coupon_pending=True, coupon_received_at=None, received_session_id=None)
                    state["coupon_response"] = automatic_coupon_response(purchase_response, uid, t0,
                        state["last_purchase"], t0)
                else:
                    state["coupon_response"] = sample_coupon_response(purchase_response, seed, uid, t0, state["last_purchase"],
                        odds_multiplier=(coupon_effects["redemption_odds_multiplier"] if parameters is None
                                         else parameters["redemption_odds_multiplier"]))
                state["coupon_sent_at"] = t0 if treatment else None
                state["coupon_used"] = False
                old_rng, diagnostic_length = rng, len(session_diagnostic_rows)
                counters = (timing_scopes, item_choice_scopes, item_choice_fallbacks, checkout_scopes)
                saved_counters = [counter.copy() for counter in counters]
                rng = auxiliary_rng(uid, "coupon-calibrated-outcome")
                try:
                    window, stop = t0, t0 + pd.Timedelta(days=days)
                    forced_rng = forced_review_rng = None
                    coupons = []
                    if treatment:
                        coupon_visit(uid, profile, state, local, min(t0 + activity_window, stop))
                        if state.get("receipt_session_end") is not None:
                            forced_rng = deepcopy(rng.bit_generator.state)
                            forced_review_rng = deepcopy(state["review_rng"].bit_generator.state)
                    while window < stop:
                        upper = min(window + activity_window, stop)
                        baseline_logit = (entry["baseline_return_logit"] if window == t0 else
                            source_return_logit(local, entry["profile_index"], window, state))
                        shift = canonical_offsets(state, window)["return"]
                        baseline = float(_sigmoid(baseline_logit + outcome_shift))
                        probability = shift_return_probability(baseline, shift)
                        user_segment(uid, profile, signed, window, upper, probability, state, local, bool(treatment),
                            baseline_probability=baseline if treatment else None)
                        window = upper
                    flush_reviews(uid, state, local, stop)
                    received_session_id = state.get("received_session_id") if treatment else None
                    if treatment:
                        coupons.append({"coupon_id": f"{uid}:C1", "customer_id": uid, "sent_at": t0,
                            "expires_at": coupon_expires_at, "discount_rate": discount, "policy_id": coupon_policy,
                            "send_cost_minor": send_cost, "received_session_id": received_session_id})
                    return {"local": local, "state": state, "as_of_at": t0, "outcome_end_at": stop,
                        "session_diagnostics": deepcopy(session_diagnostic_rows[diagnostic_length:]),
                        "first_window": entry["first_window"], "source_rng_state": deepcopy(rng.bit_generator.state),
                        "review_rng_state": deepcopy(state["review_rng"].bit_generator.state),
                        "received_session_id": received_session_id, "coupons": coupons,
                        "forced_session_rng_state": forced_rng, "forced_review_rng_state": forced_review_rng}
                finally:
                    rng = old_rng
                    del session_diagnostic_rows[diagnostic_length:]
                    for counter, saved in zip(counters, saved_counters):
                        counter.clear(); counter.update(saved)

            _initial_bank_callback(bank, continue_snapshot, {"seed": seed, "as_of_at": t0,
                "observation_start_at": start, "canonical_model": canonical_model, "source_model": model,
                "receipt_model": purchase_response, "products": products_by_id,
                "prefix_session_diagnostics": deepcopy(session_diagnostic_rows),
                "accepted_candidate_count": candidates, "outer_rng_state": deepcopy(rng.bit_generator.state),
                "initial_bank_schema_version": 1,
                "generation_mode": mode, "private_first_checkout_trace": _first_checkout_trace,
                "validation_only": True, "effect_model": effect_model,
                "effect_model_sha256": hashlib.sha256(Path(effect_path).read_bytes()).hexdigest() if effect_path else None,
                "prefix_bank_sha256": initial_bank_reuse["bank_sha256"] if initial_bank_reuse else None,
                "coupon_validity_days": coupon_validity_days, "cart_expiry_weeks": self.cart_expiry_weeks,
                "checkout_preference_check_scope_start_at": preference_check_start,
                "calibration_world": population_calibration.calibration_world(self.config)})

        assignments, assignment_probabilities, assignment_metadata = assign_coupons(
            [row[0] for row in donors], assignment_spec, seed=seed, legacy=legacy_assignments)
        for treatment, propensity, (uid, index, profile, signed, state, local), snapshot_logit in zip(
                assignments, assignment_probabilities, donors, snapshot_logits):
            if coupon_effects is not None:
                rng = auxiliary_rng(uid, "coupon-calibrated-outcome")
            if purchase_response is not None:
                if treatment:
                    record = automatic_coupon_response(purchase_response, uid, t0, state["last_purchase"], t0)
                elif coupon_effects is None:
                    record = sample_coupon_response(purchase_response, seed, uid, t0, state["last_purchase"])
                else:
                    record = sample_coupon_response(purchase_response, seed, uid, t0, state["last_purchase"],
                                                    odds_multiplier=coupon_effects["redemption_odds_multiplier"])
                record.update(treatment=int(treatment), coupon_id=f"{uid}:C1" if treatment else None)
                state["coupon_response"] = record
                coupon_response_rows.append(record)
            if canonical_model is None:
                response = int(rng.choice(3, p=response_weights))
                shift = float(support[response])
            else:
                shift = response_offsets(state["canonical_type_response"], [0.])["return"]
                state["coupon_sent_at"] = t0 if treatment else None
            coupon_id = f"{uid}:C1" if treatment else None
            window = t0
            if treatment:
                state["coupon_sent_at"] = t0
                state.update(coupon_pending=True, coupon_received_at=None, received_session_id=None)
                coupon_visit(uid, profile, state, local, min(t0 + activity_window, end))
            treatment_rows.append({"customer_id": uid, "as_of_at": t0, "assigned_at": t0,
                "treatment": int(treatment), "assignment_probability": float(propensity), "experiment_id": experiment_policy,
                "coupon_id": coupon_id, "actual_sent": bool(treatment), "sent": bool(treatment),
                "send_cost_minor": send_cost if treatment else 0,
                "intervention_spec": f"one 10% coupon at t0 on the highest-unit-price purchased unit, valid {coupon_validity_days}d, no later sending"})
            first_outcome_window = True
            while window < end:
                upper = min(window + activity_window, end)
                baseline_logit = snapshot_logit if window == t0 else source_return_logit(local, index, window, state)
                current_shift = (canonical_offsets(state, window)["return"] if canonical_model is not None else
                                 shift if treatment and first_outcome_window else 0.)
                probability = (shift_return_probability(float(_sigmoid(baseline_logit + outcome_shift)), current_shift)
                               if canonical_model is not None else float(_sigmoid(baseline_logit + outcome_shift + current_shift)))
                baseline_probability = (float(_sigmoid(baseline_logit + outcome_shift))
                                        if coupon_effects is not None and treatment and (canonical_model is not None or first_outcome_window) else None)
                user_segment(uid, profile, signed, window, upper, probability, state, local, bool(treatment),
                             baseline_probability=baseline_probability)
                window = upper
                first_outcome_window = False
            flush_reviews(uid, state, local, end)
            if treatment:
                # NULL when the customer never visited before expiry (coupon not claimed).
                frames["coupons"].append({"coupon_id": coupon_id, "customer_id": uid, "sent_at": t0,
                    "expires_at": coupon_expires_at, "discount_rate": discount, "policy_id": coupon_policy,
                    "send_cost_minor": send_cost, "received_session_id": state.get("received_session_id")})
            frames["customers"].append({"customer_id": uid, "signed_up_at": signed})
            for key in local:
                frames[key].extend(local[key])
            review_diagnostic_rows.extend(state["review_diagnostics"])
            if canonical_model is not None:
                response_type = state["canonical_type_response"]["canonical_type"]
            else:
                response_index = response if coupon_effects is None else (0 if shift > 0 else 2 if shift < 0 else 1)
                response_type = ("P" if response_index == 0 else "SD" if response_index == 2 else
                                 "ST" if snapshot_logit > np.median(snapshot_logits) else "LC")
            baseline_return = float(_sigmoid(snapshot_logit + outcome_shift))
            coupon_return = float(_sigmoid(snapshot_logit + outcome_shift + shift))
            if canonical_model is not None:
                key = profile["home_group"]
                private = state["canonical_type_response"]
                timing_context = state["snapshot_timing_context"] if count_conditioned_timing else {}
                coupon_return = paper_return_probability(baseline_return, private["return_offset"], private["strength"],
                                                         visit_timing_model, key, activity_days, **timing_context)
                if response_type in MUST_VISIT_TYPES:
                    # ST/P always make the day-0 coupon visit, so they return within the window.
                    coupon_return = 1.
            elif coupon_effects is not None:
                key = (uid if count_conditioned_timing else
                       profile["home_group"] if population is not None else profile["profile_id"])
                coupon_return = baseline_return + (coupon_return - baseline_return) * contact_shares[key]
            diagnostic_rows.append({"customer_id": uid, "source_profile_id": profile["profile_id"],
                "home_persona": profile["home_group"],
                "response_type": response_type,
                f"no_coupon_return_probability_{activity_days}d": baseline_return,
                f"coupon_return_probability_{activity_days}d": coupon_return,
                "intervention_logit_shift": shift})
            diagnostic_rows[-1].update(state.get("first_planned_action_trace", {}))
            if _first_checkout_trace:
                diagnostic_rows[-1].update(checkout_preference_checks=state.get("checkout_preference_checks", 0),
                    checkout_preference_check_scope_start_at=preference_check_start,
                    checkout_preference_sha256=state.get("checkout_preference_sha256"),
                    checkout_preference_log_units=profile["checkout_spending_preference"][0],
                    checkout_preference_log_price=profile["checkout_spending_preference"][1],
                    first_checkout_trace=json.dumps(state["first_checkout_trace"], allow_nan=False) if "first_checkout_trace" in state else None)
            if count_conditioned_timing:
                diagnostic_rows[-1]["timing_prior_session_count_4w"] = state["snapshot_timing_context"]["prior_session_count"]
                if memory_timing:
                    diagnostic_rows[-1]["timing_older_session_count_4w"] = state["snapshot_timing_context"]["older_session_count"]
                    diagnostic_rows[-1]["timing_history_complete_8w"] = state["snapshot_timing_context"]["older_session_count"] is not None
            if canonical_model is not None:
                private = state["canonical_type_response"]
                diagnostic_rows[-1].update(canonical_coupon_return_offset=private["return_offset"],
                                          canonical_coupon_purchase_offset=private["purchase_offset"],
                                          canonical_coupon_strength=private["strength"])
                diagnostic_rows[-1].update(
                    {f"canonical_probability_{kind}": value for kind, value in
                     zip(("ST", "P", "SD", "LC"), private["canonical_probabilities"])})
                diagnostic_rows[-1].update(
                    {f"canonical_irl_{name}": value for name, value in
                     zip(("view", "cart", "remove", "purchase", "return_logit"), private["latent_coefficients"])})
            if return_state_model is not None:
                dynamics = state["return_dynamics"]
                diagnostic_rows[-1].update(return_eta_at_observation_end=float(dynamics.value_at(end)),
                    return_eta_at_snapshot=float(state["return_eta_at_snapshot"]),
                    return_eta_known_completed_sessions=dynamics.updates,
                    return_eta_right_censored_completions=len(dynamics.pending))
            if latent_sampler is not None:
                diagnostic_rows[-1].update(latent_reward_component=state["latent_reward_component"],
                                          latent_assignment_scope=state["latent_assignment_scope"])
            if gmm_return_only:
                diagnostic_rows[-1]["conditional_return_logit_offset"] = state["conditional_return_offset"]
            if continuous_shopping:
                draw = state.pop("gaussian_reward")
                offset_prefix = "gaussian_choice_logit_offset" if choice_gmm_path else "gaussian_reward_offset"
                diagnostic_rows[-1].update({f"{offset_prefix}_{action}": float(value)
                                           for action, value in zip(("view", "cart", "remove", "purchase"), draw["action_offsets"])})
                diagnostic_rows[-1]["gaussian_return_logit_offset"] = float(draw["return_offset"])
            if len(diagnostic_rows) % 1000 == 0:
                LOGGER.info("Completed outcomes: %s/%s customers", len(diagnostic_rows), n_customers)
        frames["events"].sort(key=lambda row: row["event_at"])
        identifiers = {row["event_id"]: index for index, row in enumerate(frames["events"], 1)}
        for row in frames["events"]:
            row["event_id"] = identifiers[row["event_id"]]
            if row.get("related_purchase_event_id") is not None:
                row["related_purchase_event_id"] = identifiers[row["related_purchase_event_id"]]
        for row in frames["orders"]:
            row["purchase_event_id"] = identifiers[row["purchase_event_id"]]
        for row in coupon_response_rows:
            if row["purchase_event_id"] is not None:
                row["purchase_event_id"] = identifiers[row["purchase_event_id"]]
            row["response_status"] = ("control" if not row["treatment"] else "redeemed" if row["coupon_used"]
                                      else "no_eligible_opportunity" if row["response_selected"] else "no_response")
        for row in review_diagnostic_rows:
            row["purchase_event_id"] = identifiers[row["purchase_event_id"]]
            if row["review_event_id"] is not None:
                row["review_event_id"] = identifiers[row["review_event_id"]]
        tables = {name: pd.DataFrame(rows, columns=RAW_COLUMNS[name]) for name, rows in frames.items()}
        for frame in tables.values():
            for column in ("signed_up_at", "started_at", "ended_at", "event_at", "sent_at", "expires_at"):
                if column in frame:
                    frame[column] = pd.to_datetime(frame[column], utc=True)
        purchase_lookup = tables["events"].set_index("event_id")[["customer_id", "event_at"]]
        order_details = tables["orders"].join(purchase_lookup, on="purchase_event_id")
        natural_sessions = return_sessions(tables)
        future_sessions = natural_sessions.loc[(natural_sessions.started_at >= t0) & (natural_sessions.started_at < outcome_end)]
        active = set(future_sessions.customer_id)
        window_revenue = order_details.loc[(order_details.event_at >= t0) & (order_details.event_at < outcome_end)].groupby("customer_id").paid_minor.sum()
        clv_end = t0 + pd.Timedelta(days=WEEKLY_TIME_SPEC["clv_label_days"])
        revenue12 = order_details.loc[(order_details.event_at >= t0) & (order_details.event_at < clv_end)].groupby("customer_id").paid_minor.sum()
        labels = []
        for row in treatment_rows:
            uid = row["customer_id"]
            labels.append({"customer_id": uid, "as_of_at": t0, "snapshot_at": t0, "snapshot_id": f"{uid}:{t0.isoformat()}",
                "outcome_end_at": outcome_end, "observation_end_at": end, "churn": int(uid not in active), "retained": int(uid in active),
                "future_retained": int(uid in active), f"future_revenue_{activity_days}d": int(window_revenue.get(uid, 0)),
                "future_revenue": int(window_revenue.get(uid, 0)),
                "future_revenue_12m": int(revenue12.get(uid, 0)) if end >= clv_end and not row["treatment"] else None,
                "clv_outcome_end_at": clv_end, "definition_id": generation_definition,
                "policy_id": coupon_policy if row["treatment"] else "no_new_coupon",
                "is_censored": False, "observation_status": "complete"})
        tables.update(labels=pd.DataFrame(labels), treatments=pd.DataFrame(treatment_rows),
                      diagnostics=pd.DataFrame(diagnostic_rows), session_diagnostics=pd.DataFrame(session_diagnostic_rows))
        if purchase_response is not None:
            tables["coupon_response_diagnostics"] = pd.DataFrame(coupon_response_rows)
        if "review" in event_models:
            tables["review_diagnostics"] = pd.DataFrame(review_diagnostic_rows, columns=[
                "customer_id", "order_id", "purchase_event_id", "product_id", "order_line_no", "purchased_at", "scheduled_at",
                "scheduled", "delay_seconds", "source_order_score", "response_probability", "source_cohort",
                "emitted", "review_event_id", "rating", "status"])
        observed = float(tables["labels"].churn.mean())
        unit_tag = "checkout-items" if uses_item_model else "checkout" if checkout_episodes else "unit"
        if purchase_response is not None:
            unit_tag += "-tianchi"
        if causal_policy is not None and termination_mode == "source_length":
            unit_tag += "-source-length"
        if visit_timing_model is not None:
            unit_tag += "-joint-timing"
        if population is not None:
            unit_tag += "-population"
        if canonical_model is not None:
            unit_tag += "-irl-canonical"
        if checkout_spending is not None:
            unit_tag += "-persistent-spending"
        if gmm_return_only:
            unit_tag += "-gmm-return"
        elif choice_gmm_path:
            unit_tag += "-choice-gmm"
        elif gmm_path:
            unit_tag += "-gmm"
        elif continuous_shopping:
            unit_tag += "-gaussian"
        version = 14 if checkout_spending is not None else 13 if choice_gmm_path else 12 if gmm_path and continuous_shopping else 11 if continuous_shopping else 10 if latent_return_offset is not None else 9 if latent_block is not None else 8 if causal_policy is not None else 7 if "review" in event_models else 6 if donor_prior is not None or checkout_kernel is not None or retention_mode == "source" else 5
        if native_four_week:
            version = 15
        metadata = {"schema_version": 7, "raw_schema_version": 6,
            "coupon_receipt_contract": "next_visit_v1",
            "dataset_id": f"cosmetics-source-v{version}-six-event-{unit_tag}-{mode}-{'104w' if weekly else str(months)+'m'}-seed{seed}",
            "seed": seed, "months": months, "clv_label_days": WEEKLY_TIME_SPEC["clv_label_days"],
            "currency": model["currency"], "amount_unit": model["minor_unit"],
            "distribution": ("source_conditioned_with_explicit_retention_calibration" if target is not None
                             else "source_conditioned_without_retention_intercept_shift"),
            "retention_mode": retention_mode, f"source_reference_activity_probability_{activity_days}d": source_reference_activity,
            **({"generation_time_spec": "native_4w_v1", "generation_window_days": 28,
                "activity_window_weeks": 4} if native_four_week else {}),
            "signup_clock": "supplied" if supplied is not None else signup_mode,
            "configured_target_churn_rate": self.config["churn"].get("target_rate"),
            "start_at": start.isoformat(), "end_at": end.isoformat(),
            "observation_start_at": start.isoformat(), "observation_end_at": end.isoformat(), "as_of_at": t0.isoformat(),
            "definition_id": generation_definition, "policy_id": experiment_policy,
            "eligibility_window_days": eligibility_days, "coupon_validity_days": coupon_validity_days,
            "min_customer_history_days": int(history_days), "coupon_assignment": assignment_metadata,
            "randomized_assignment": assignment_metadata["randomized"],
            "assignment_design": assignment_metadata["design"],
            "target_churn_rate": target, "expected_control_churn_rate": float(np.mean(1 - _sigmoid(snapshot_logits + outcome_shift))),
            "observed_churn_rate": observed, "history_logit_shift": history_shift, "outcome_logit_shift": outcome_shift,
            "candidate_customers": candidates, "eligible_customers": n_customers,
            "eligibility": f"session in [t0-{eligibility_days}d,t0), selection uses history only",
            "model_path": str(self.model_path), "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "return_model_path": return_model_path,
            "return_model_sha256": hashlib.sha256(return_model_bytes).hexdigest() if return_model_bytes else None,
            "return_model_type": "source_point_in_time_return_maxent" if return_model else "observed_profile_activity_baseline",
            "feature_set_version": "kit32-v1", "simulator_version": f"source-shopping-v{version}",
            "donor_personalization": ({"type": "persistent_latent_reward_policy", "posthoc_donor_multipliers": False}
                if latent_block is not None else {"type": "causal_reward_policy", "posthoc_donor_multipliers": False}
                if causal_policy is not None else {"type": donor_prior["type"], "strength": donor_prior["strength"],
                "base_probabilities": donor_prior["base_probabilities"], "alpha": donor_prior["alpha"],
                "policy_calibration": donor_prior.get("policy_calibration"),
                "count_units": donor_prior.get("count_units"),
                "meaning": "source-fitted posterior/prior multiplier; full-history donor counts are latent scenario traits"}
                if donor_prior is not None else {"type": "legacy_uniform_half_pseudocount_divided_by_global_frequency"}),
            "causal_shopping": ({"type": causal_block["type"], "discount": causal_block["discount"],
                "regularization": causal_block["regularization"], "state_count": len(causal_block["encoder"]["state_keys"]),
                "reward_basis_type": causal_block.get("reward_basis_type", "continuous"),
                "support_rule": causal_block.get("support_rule", "matching-sku"),
                "fit_target": causal_block.get("fit_target", "customer-macro"),
                "reward_features": causal_block.get("reward_feature_names", ["intercept", *causal_block["encoder"]["feature_names"]]),
                "termination": ("native source stopping-length; local non-END policy, not an exact fixed-length bridge"
                                if termination_mode == "source_length" else "learned END; max_events is a safety cap"),
                "scope": "source-observed within-session shopping MDP; auxiliary-event purchase effects are not jointly identified"}
                if causal_block is not None else None),
            "latent_shopping": ({"type": latent_block["type"], "discount": latent_block["discount"],
                "regularization": latent_block["regularization"], "state_count": latent_block["state_count"],
                "mixture_weights": latent_block["mixture_weights"], "feature_names": latent_block["feature_names"],
                "assignment": ("discrete shopping component with a GMM return draw conditioned on its action offsets"
                               if gmm_return_only else
                               "frozen representative IRL policy; individual choice-logit and return tastes use choice_gmm"
                               if choice_gmm_path else
                               "frozen parent dynamics; active reward mixture is specified by reward_gmm"
                               if gmm_path else
                               "one persistent component drawn from the synthetic profile group's aggregate mixture"
                               if population is not None else
                               "one persistent private component per synthetic customer; full observed source donor trait reconstruction, not heldout forecasting"
                               if latent_block.get("profile_posterior_assignment_scope") == "source_observation_trait_posterior"
                               else "one persistent private component per customer; train-prefix profile posterior or source population prior"),
                "posterior_bank_scope": latent_block.get("posterior_bank_scope"),
                "trait_reconstruction": latent_block.get("trait_reconstruction"),
                "observed_history": "shopping_observed_history_v1; completed last-action clock +30min strictly before decision",
                "termination": ("native source stopping-length; local non-END policy, not an exact fixed-length bridge"
                                if termination_mode == "source_length" else "learned END; max_events is a safety cap"),
                "visibility": "component and assignment scope occur only in private diagnostics, never business tables or predictor features",
                "scope": "source-observed shopping behavior with latent reward heterogeneity; no identified psychological or auxiliary-event causal effect"}
                if latent_block is not None else None),
            "latent_return_activity": (latent_block["return_activity"] if latent_return_offset is not None else None),
            "visit_timing": ({"model_path": str(visit_timing_path), "model_sha256": hashlib.sha256(visit_timing_bytes).hexdigest(),
                "type": visit_timing_model["type"], "scope_counts_all_attempts": dict(timing_scopes),
                "horizon_days": activity_days,
                **({"count_conditioning": visit_timing_model["count_conditioning"]} if count_conditioned_timing else {}),
                **({"count_memory": visit_timing_model["count_memory"]} if memory_timing else {}),
                "clock": (f"synthetic {activity_days}d schedules generated from population histograms; partial windows clipped without resampling"
                          if population is not None else f"native joint {activity_days}d start offsets; entry first-observed-day UTC anchor; regular windows KST midnight; partial windows clipped without resampling"),
                "collision": "ties retained; later scheduled start right-censors earlier shopping choices; no time compression"}
                if visit_timing_model is not None else None),
            "shopping_session_termination": {"mode": termination_mode,
                "decision_cap": max_events,
                "meaning": ("native observed stopping-length draw; policy conditioned on non-END actions; capped/window-clipped sessions are incomplete"
                            if termination_mode == "source_length" else "learned END; observed donor length is not sampled")},
            "event_scope_version": "shopping_coupon_review_v1",
            "event_types": ["view", "cart", "remove_from_cart", "purchase", "coupon_usage", "review"],
            "shopping_event_types": ["view", "cart", "remove_from_cart", "purchase"],
            "activity_clock": "shopping sessions only; asynchronous reviews do not reset nonvisit churn or lifecycle",
            "event_models": event_provenance,
            "review_generation": {"clock": "asynchronous, purchased-product-linked, no shopping session", "rating_kind": "product_star_scenario",
                "uniqueness": "one review per purchase_event_id/product_id; purchased quantity does not multiply reviews",
                "schedule_unit": ("one response and binned delay draw per order; responded order expands to its purchased products"
                                  if population is not None else "one Olist response/delay draw per order; responded order expands to its purchased products"),
                "assumption": "Olist survey scheduling transported to all purchased products and Amazon conditional stars are separate components; per-product response propensity and their joint distribution are not observed"},
            "coupon_application": {
                "scope": "one purchased unit", "selection": "highest unit_price_minor; ties choose lowest line_no",
                "discount_basis": "selected unit price, not basket gross or full line quantity",
                "source": "explicit user-requested simulator policy; not inferred from Tianchi or Cosmetics",
                "usage_event": "one coupon_usage per redeemed coupon, same time/session/customer as its related purchase",
                "shopping_context": "usage is an accounting event; excluded from MNL/return behavior counts, price reference and cart updates",
            },
            "simulator_code_sha256": simulator_sha,
            "runtime_code_sha256": runtime_hashes,
            "configuration_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "marketing_effect_source": "Hillstrom randomized 14d email mean transferred to the 30d visit window; latent signs are MaxEnt decomposition, not identified individual effects",
            "marketing_proxy_sha256": hashlib.sha256(message_path.read_bytes()).hexdigest(),
            "coupon_takeup_source": "dunnhumby targeted descriptive baseline; cross-domain transfer assumption",
            "coupon_model_sha256": hashlib.sha256(response_bytes if response_bytes else coupon_path.read_bytes()).hexdigest(),
            "coupon_purchase_response": ({
                "model_path": str(response_path), "model_sha256": hashlib.sha256(response_bytes).hexdigest(),
                "source": purchase_response.get("source"),
                "type": "observational_response_scenario", "window_days": 30,
                "cohort_clock": "purchase history strictly before sending; no observed purchase is not never purchased",
                "mechanism": "one keyed response draw per coupon, applied only at an eligible purchase sampled from the shopping policy",
                "requires_policy_purchase": True,
                "probability_scope": "source receipt rates and response timing transferred to already sampled eligible purchases",
                "replaces": "dunnhumby will_use_coupon gate; no multiplication of response rates",
                "causal_effect_identified": False, "full_purchase_counterfactual_replay": False,
                "response_type_scope": "ST/P/SD/LC remain Hillstrom visit-proxy diagnostics, not purchase effect types",
            } if purchase_response is not None else None),
            "shopping_choice_unit": model.get("choice_unit", "source_item_interaction"),
            "checkout_quantity_policy": CHECKOUT_QUANTITY_POLICY,
            "checkout_selection_policy": CHECKOUT_SELECTION_POLICY,
            "checkout_policy_version": 2,
            "cart_expiry_weeks": self.cart_expiry_weeks,
            "cart_inventory_training": latent_block.get("cart_inventory_contract") if latent_block else None,
            "checkout_template_scope_counts": dict(checkout_scopes),
            "checkout_generation": ({"type": checkout_spending["type"], "schema_version": checkout_spending["schema_version"],
                "fit": checkout_spending["fit"], "preference_clock": "one private draw per synthetic customer, fixed across all purchases",
                "pool": "source-supported joint size/price frequencies times conditional/marginal Gaussian density ratio",
                "cart_budget": "sampled checkout bounds each allocated SKU quantity; observed cart fraction guides partial fulfillment; remaining sampled units are direct purchases",
                "cart_fulfillment": checkout_spending.get("cart_fulfillment"),
                "replaces": "last-price transition kernel; no independent size draw", "causal_effect_identified": False}
                if checkout_spending is not None else {"type": checkout_kernel["type"], "loc": checkout_kernel["loc"],
                "scale": checkout_kernel["scale"], "training_transitions": checkout_kernel["training_transitions"],
                "profile_bank": ("synthetic checkout templates" if population is not None
                                 else "observed template frequencies without replacement; source pool after exhaustion"),
                "pool": ("generated group baskets conditioned on calibrated size and fitted log unit-mean price transitions"
                         if population is not None else "source templates conditioned on observed size and fitted log unit-mean price transitions"),
                "meaning": "finite evidence bank, not product stock or a lifetime personal assortment"}
                if checkout_kernel is not None else {"type": "iid_observed_donor_templates"}),
            "sampling_diagnostic_scope": "all generation attempts, including rejected enrollment histories; not factual event counts",
            "item_choice_scope_counts": dict(item_choice_scopes),
            "item_choice_fallback_counts": dict(item_choice_fallbacks),
            "item_choice_schema_version": population_item_kernel["schema_version"] if population_item_kernel else None,
            "first_planned_action_trace": "private first post-snapshot four-week planning decision; emitted-time censoring retained",
            "item_choice_type": (population_item_kernel["type"] if population_item_kernel is not None else
                                 "synthetic customer SKU preferences" if population is not None else
                                 item_kernel.get("type") if item_kernel else "fixed donor all-action top16 product frequencies"),
            "purchase_proxy": model.get("checkout_episode_definition") if checkout_episodes else "whole cart or one direct item; source has no verified orders",
            "assumptions": ["native Cosmetics currency not documented; no KRW conversion",
                ("prices are fixed by the supplied product catalog" if product_input is not None
                 else "synthetic SKU prices are sampled from aggregate price bins" if population is not None
                 else "fixed product price is positive observed source mode"),
                ("initial cart empty; sampled personalized checkout quantities bound partial cart fulfillment; remaining template units are direct; unpurchased held units remain"
                 if population is not None else
                 "initial cart empty; source checkout template quantities bound partial held SKU selection; unpurchased units remain; source rows are unit proxies"
                 if checkout_episodes else "initial cart empty; additions one unit; cart purchases checkout the whole basket"), "first observed event is not an actual source signup",
                "signup is supplied or structural uniform sampling, not verified source signup; lifecycle ENTRY/HOME/EXIT uses observed sessions and elapsed 28-day inactivity only",
                ("30d activity windows and retention calibration alter absolute source visit rates" if target is not None
                 else "fitted return probabilities have no target intercept shift; active-window scheduling and enrollment remain structural"),
                ("native source stopping length with a locally non-END learned policy; no donor action multipliers; not an exact fixed-length bridge"
                 if causal_policy is not None and termination_mode == "source_length" else
                 "first actions and END use the source-fitted causal reward policy; no posthoc donor weighting or forced donor length"
                 if causal_policy is not None else "first actions and session termination sample observed donor frequencies/lengths; MNL models subsequent nonterminal choices"),
                "the offer context is a last-view proxy; remove-only starts with unknown initial cart end without fabricated actions",
                ("active windows generate fresh timing patterns from fitted population summaries"
                 if population is not None else
                 "active windows use source joint count/time templates; five-month patterns extrapolate to longer runs"
                 if visit_timing_model is not None else "active-window timing is bounded observed idle gaps; five-month patterns extrapolate to longer runs"),
                ("paper section3.4 Eq4 coupon memory changes purchase and return logits, with zero direct offset from35d; magnitudes are transported scenario initializers"
                 if canonical_model is not None else
                 "experimental contact and price contrasts are transferred scenarios; direct effects end at the respective study horizons"
                 if coupon_effects is not None else "email-to-coupon, 14d-to-30d and individual response decomposition are scenarios"),
                "send cost is declared policy cost, not a measured source cost"],
            "table_rows": {name: len(frame) for name, frame in tables.items()}}
        if history_days:
            metadata["eligibility"] += f"; first observed shopping event at or before t0-{history_days}d"
        if source_observation_mode == "first_observed_entry_conditioned":
            metadata["source_observation_mode"] = source_observation_mode
            metadata["assumptions"].append("customer origin conditions its first observed entry; source entry offsets are relative to their first START, not verified account signup; later returns use the fitted activity law")
        if history_bank is not None:
            metadata["source_history_conditioning"] = history_provenance(history_schedule_path, history_bank)
            metadata["assumptions"].append("past session START clocks are bootstrapped from eligible outer-training source histories; past choices are generated by IRL; future activity is unconditioned on outcomes")
        if population is not None:
            metadata["profile_generation"] = "synthetic_population"
        if coupon_effects is not None:
            metadata["coupon_effect_calibration"] = {**coupon_effects, "visit_logit_shifts": support.tolist()}
            metadata["marketing_effect_source"] = "Hillstrom randomized contact risk difference, transferred to the configured contact horizon"
            metadata["coupon_purchase_response"].update(
                mechanism="calibrated shopping purchase odds, with separate Tianchi redemption draws on generated purchases",
                probability_scope="Tianchi purchase-history odds and delay shape, scaled to trial redemption among buyers",
                response_type_scope="visit shifts remain a latent scenario; no identified purchase effect types",
            )
        if initial_bank_reuse is not None:
            metadata["private_initial_bank_reuse"] = initial_bank_reuse
        if _first_checkout_trace:
            metadata["checkout_preference_check_scope_start_at"] = preference_check_start.isoformat()
        if canonical_model is not None:
            metadata["canonical_type_assignment"] = {
                "model_path": str(canonical_path),
                "model_sha256": hashlib.sha256(Path(canonical_path).read_bytes()).hexdigest(),
                "rule": "softmax of one L2-fitted linear transform of private IRL coefficients; one categorical draw before history generation",
                "covariates": ["view", "cart", "remove", "purchase", "return_logit"],
                "types": ["ST", "P", "SD", "LC"],
                "effect_kernel": "paper_equation4",
                "paper_sha256": canonical_model["coupon_effects"]["paper_sha256"],
                "zero_effect_at_weeks": 5,
                "visibility": "private state and diagnostics only",
                "causal_effect_identified": False}
            calibrated_protocol = canonical_model["coupon_effects"].get("calibration_protocol_sha256")
            metadata["coupon_effect_calibration"]["aggregate_effects_recalibrated"] = calibrated_protocol is not None
            metadata["coupon_effect_calibration"].pop("visit_logit_shifts")
            metadata["coupon_effect_calibration"]["direction_rule"] = "P positive, SD negative, ST/LC zero; all past receipt memories decay via paper Eq4 independently of discount use/expiry"
            metadata["coupon_memory"] = canonical_model["coupon_effects"]
            metadata["coupon_purchase_response"].update(
                mechanism="initial fixed IRL canonical type signs the purchase-choice odds; redemption remains a separate draw on actual purchases",
                response_type_scope="initial four-type latent scenario, not a visit-sign label or an identified individual counterfactual")
            metadata["marketing_effect_source"] = (
                "paper section3.4 equations3-4; Tianchi matched proportions and IRL covariates, with paper-model strength initializer4"
                if calibrated_protocol is None else
                "paper section3.4 equations3-4; persona strengths from same-customer send/no-send 14-day purchase calibration "
                f"(protocol {calibrated_protocol}, {canonical_model['coupon_effects'].get('strength_status')})")
            metadata["canonical_type_assignment"]["learned_effect_head"] = effect_model is not None
            if effect_model is not None:
                metadata["coupon_effect_head"] = {"model_sha256": hashlib.sha256(Path(effect_path).read_bytes()).hexdigest(),
                    "type": effect_model["type"], "formula": "type_sign * Eq4_exposure * softplus(intercept + weights @ standardized_theta)",
                    "q_and_birth_type_unchanged": True, "causal_effect_identified": False}
                metadata["marketing_effect_source"] = "Tianchi-fitted latent/type magnitude head with paper section3.4 Eq4 receipt memory; cross-domain transport"
        if purchase_response is not None:
            metadata["coupon_takeup_source"] = (
                "Tianchi timing and recency odds scaled to a trial redemption share among purchasers"
                if coupon_effects is not None else
                "Tianchi O2O observed 30d redemption by purchase history; scenario transfer, not causal uplift"
            )
            metadata["coupon_model_sha256"] = hashlib.sha256(response_bytes).hexdigest()
        if gmm_path:
            metadata["choice_gmm" if choice_gmm_path else "reward_gmm"] = {
                "model_path": str(gmm_path), "model_sha256": hashlib.sha256(gaussian_bytes).hexdigest(),
                "type": gaussian_block["type"], "means": gaussian_block["means"], "covariances": gaussian_block["covariances"],
                "parameter_names": gaussian_block["parameter_names"], "mixture_weights": gaussian_block["mixture_weights"],
                "assignment": ("one persistent GMM return draw conditional on the discrete shopping reward"
                               if gmm_return_only else
                               "one draw per customer using learned GMM source-donor posterior or population prior"
                               if gaussian_block.get("profile_posteriors") else
                               "one draw per customer using learned GMM population prior"),
                "visibility": "individual offsets occur only in private diagnostics"}
            if choice_gmm_path:
                metadata["choice_gmm"].update(parameter_units=gaussian_block["parameter_units"],
                    choice_temperatures=gaussian_block.get("choice_temperatures", [1.] * gaussian_block["component_count"]),
                    dispersion_scales=gaussian_block.get("dispersion_scales", [1.] * gaussian_block["component_count"]),
                    choice_rule="softmax((log representative IRL policy + personal choice-logit taste) / temperature)",
                    individual_bellman_replanning=False)
        elif gaussian_block is not None:
            metadata["gaussian_reward"] = {
                "model_path": str(gaussian_path), "model_sha256": hashlib.sha256(gaussian_bytes).hexdigest(),
                "type": gaussian_block["type"], "means": gaussian_block["means"], "variances": gaussian_block["variances"],
                "parameter_names": gaussian_block["parameter_names"],
                "assignment": "one persistent Gaussian reward draw per customer conditional on frozen discrete donor component gating",
                "scope": "two-stage source-MAP Gaussian synthesis extension; parent discrete forecast scores do not validate the Gaussian model",
                "forecast_validation_uses_gaussian": False,
                "visibility": "individual offsets occur only in private diagnostics, never business tables or predictor features"}
        if return_state_model is not None:
            metadata["private_return_state"] = {
                "model_path": str(return_state_path), "model_sha256": hashlib.sha256(return_state_bytes).hexdigest(),
                "type": return_state_model["type"], "rho": return_state_model["rho"],
                "stationary_std": return_state_model["stationary_std"],
                "initialization": "stationary draw at first observed START; independent private RNG stream",
                "update": "natural untruncated END +30min strictly before current clock; no EXIT/reentry reset",
                "emission": "global GLM + persistent static return offset + private eta, each added once",
                "visibility": "private diagnostics only; no public predictor added"}
        # Receipt/return-scope code is part of every generation identity, with or without coupons,
        # so no-coupon baselines and coupon replays of the same world share one runtime fingerprint.
        for name in ("coupon_receipt", "receipt_visits"):
            metadata["runtime_code_sha256"][name] = hashlib.sha256(Path(__file__).with_name(f"{name}.py").read_bytes()).hexdigest()
        if frames["coupons"]:
            metadata["coupon_redemption_policy"] = "first_eligible_order_v1"
            metadata["coupon_receipt_rule"] = ("ST/P always visit on day 0 (fitted START hour) to use the coupon; SD/LC claim it "
                "on their first natural visit before expiry; NULL if never claimed")
            if metadata.get("coupon_purchase_response") is not None:
                metadata["coupon_purchase_response"].update(
                    mechanism="automatically applied to first actual order at or after receipt and before expiry; single use",
                    probability_scope="conditional on an eligible order, application probability is one; controls retain legacy descriptive diagnostics")
            metadata["coupon_takeup_source"] = "explicit user-adopted auto-application policy; Tianchi unconditional take-up is not applied again"
        if weekly:metadata.update(weekly_metadata(), weeks=104,
            clock_resolution="weekly clock in Asia/Seoul; naive legacy start_at is interpreted in Asia/Seoul")
        if customer_id_prefix is not None:
            metadata.update(customer_id_prefix=customer_id_prefix,
                customer_id_scheme="internal U%07d, public PREFIX-%07d; RNG keyed by internal")
        identity = {key: metadata.get(key) for key in ("configuration_sha256", "model_sha256", "return_model_sha256",
            "coupon_model_sha256", "marketing_proxy_sha256", "runtime_code_sha256", "event_models", "visit_timing",
            "seed", "months", "start_at", "end_at")}
        if gmm_path:
            key = "choice_gmm" if choice_gmm_path else "reward_gmm"
            identity[key + "_model_sha256"] = metadata[key]["model_sha256"]
        elif gaussian_block is not None:
            identity["gaussian_reward_model_sha256"] = metadata["gaussian_reward"]["model_sha256"]
        if return_state_model is not None:
            identity["return_state_model_sha256"] = metadata["private_return_state"]["model_sha256"]
        if history_bank is not None:
            identity["source_history_schedule_sha256"] = metadata["source_history_conditioning"]["sha256"]
        if canonical_model is not None:
            identity["canonical_type_model_sha256"] = metadata["canonical_type_assignment"]["model_sha256"]
        identity["n_customers"] = n_customers
        identity["coupon_assignment"] = assignment_metadata
        if customer_id_prefix is not None:
            identity["customer_id_prefix"] = customer_id_prefix
        identity["time_spec"] = metadata.get("time_spec")
        identity["products_input_sha256"] = hashlib.sha256(pd.util.hash_pandas_object(
            pd.DataFrame(product_rows), index=False).to_numpy().tobytes()).hexdigest()
        identity["supplied_customers_sha256"] = (hashlib.sha256(pd.util.hash_pandas_object(
            supplied[["customer_id", "signed_up_at"]], index=False).to_numpy().tobytes()).hexdigest() if supplied is not None else None)
        # Attempt counts are outcomes of the seeded run, not inputs to its identity.
        if identity["visit_timing"] is not None:
            identity["visit_timing"] = {k: v for k, v in identity["visit_timing"].items() if k != "scope_counts_all_attempts"}
        metadata["generation_fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        metadata["dataset_id"] += f"-n{n_customers}-{metadata['generation_fingerprint'][:16]}"
        personas = tables["diagnostics"].set_index("customer_id").home_persona.to_dict()
        tables["lifecycle"] = build_observed_lifecycle(tables["sessions"], metadata, personas)
        final_states = tables["lifecycle"].groupby("customer_id", sort=False).life_cycle.last()
        tables["diagnostics"]["life_cycle_end"] = tables["diagnostics"].customer_id.map(final_states)
        metadata["lifecycle_contract"] = tables["lifecycle"].attrs
        metadata["session_diagnostic_clock"] = "completed session ended_at; cart stock is not known at session start"
        metadata["table_rows"] = {name: len(frame) for name, frame in tables.items()}
        tables, metadata = redefine_outcomes(
            tables, metadata, outcome_days=self.settings.get("outcome_days", 28), shopping_model=model,
            eligibility_days=eligibility_days,
            **({"visit_timing_model": visit_timing_model} if visit_timing_model is not None else {}))
        tables, metadata = relabel_customer_ids(tables, metadata, customer_id_prefix)
        return SimulationResult(tables, time.perf_counter() - started, metadata)
