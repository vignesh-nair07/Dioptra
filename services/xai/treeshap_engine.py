"""TreeSHAP local feature attribution engine for tabular URL and DOM models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from services.tier1_models.url_engine import DEFAULT_MODEL_PATH as DEFAULT_URL_MODEL_PATH
from services.tier1_models.url_engine import LexicalURLEngine
from services.tier2_sandbox.dom_scorer import (
    DEFAULT_DOM_MODEL_PATH,
    DOM_FEATURE_NAMES,
    dom_features_to_vector,
)

logger = logging.getLogger(__name__)


def _unwrap_booster(model: Any) -> Any:
    """Return an underlying LightGBM Booster when passed a wrapper engine, or the model itself."""
    if model is None:
        return None
    inner = getattr(model, "_model", None)
    return inner if inner is not None else model


def _load_lgbm_booster(path: Path) -> Any:
    if not path.is_file():
        return None
    import lightgbm as lgb

    # Load via model_str so Python normalizes CRLF -> LF on Windows checkouts
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def _compute_tree_shap(
    model: Any,
    vector: list[float],
    feature_names: list[str],
) -> tuple[dict[str, float], float]:
    """Compute exact path-dependent TreeSHAP values and base margin for one sample.

    Uses LightGBM's native C++ ``pred_contrib=True`` when available (exact Lundberg
    tree-path-dependent TreeSHAP, zero extra dependencies, sub-millisecond latency).
    Falls back to ``shap.TreeExplainer`` for other tree-based estimators.
    """
    booster = _unwrap_booster(model)
    if booster is None:
        raise RuntimeError("No tree model available for TreeSHAP explanation.")

    # Native LightGBM exact TreeSHAP (returns [phi_0, ..., phi_{d-1}, base_value])
    module_name = type(booster).__module__
    if module_name.startswith("lightgbm") and hasattr(booster, "predict"):
        contrib = booster.predict([vector], pred_contrib=True, num_threads=1)[0]
        values = {
            name: round(float(val), 6)
            for name, val in zip(feature_names, contrib[:-1], strict=True)
        }
        base_value = round(float(contrib[-1]), 6)
        return values, base_value

    # Generic fallback via shap.TreeExplainer (requires optional 'shap' package)
    import numpy as np
    import shap

    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
    arr = np.asarray([vector], dtype=float)
    raw_shap = explainer.shap_values(arr)
    if isinstance(raw_shap, list):
        phi_row = raw_shap[-1][0]
        base_val = explainer.expected_value[-1]
    else:
        phi_row = raw_shap[0]
        base_val = explainer.expected_value
    values = {
        name: round(float(val), 6)
        for name, val in zip(feature_names, phi_row, strict=True)
    }
    return values, round(float(np.asarray(base_val).reshape(-1)[0]), 6)


class TreeSHAPEngine:
    """Computes exact Shapley additive explanations for Dioptra's URL and DOM tree models."""

    def __init__(self, url_model: Any = None, dom_model: Any = None) -> None:
        self.url_model = url_model
        self.dom_model = dom_model

    def _get_url_model(self) -> Any:
        if self.url_model is None and DEFAULT_URL_MODEL_PATH.is_file():
            self.url_model = _load_lgbm_booster(DEFAULT_URL_MODEL_PATH)
        return self.url_model

    def _get_dom_model(self) -> Any:
        if self.dom_model is None and DEFAULT_DOM_MODEL_PATH.is_file():
            self.dom_model = _load_lgbm_booster(DEFAULT_DOM_MODEL_PATH)
        return self.dom_model

    def explain_url_features(self, features: dict[str, float | int]) -> dict[str, float]:
        """Compute TreeSHAP attribution values (phi_j) for the 23 lexical URL features.

        Args:
            features: Dictionary of extracted lexical URL features.

        Returns:
            Dictionary mapping feature names to signed SHAP log-odds contributions.
        """
        if not features:
            return {}
        model = self._get_url_model()
        if model is None:
            raise FileNotFoundError(
                f"URL LightGBM model not found at {DEFAULT_URL_MODEL_PATH}."
            )
        feature_names = list(LexicalURLEngine.FEATURE_NAMES)
        vector = [float(features.get(name, 0.0) or 0.0) for name in feature_names]
        shap_map, _ = _compute_tree_shap(model, vector, feature_names)
        return shap_map

    def explain_url_with_base(
        self, features: dict[str, float | int]
    ) -> tuple[dict[str, float], float]:
        """Compute URL TreeSHAP contributions along with the model's expected base margin."""
        if not features:
            return {}, 0.0
        model = self._get_url_model()
        if model is None:
            raise FileNotFoundError(
                f"URL LightGBM model not found at {DEFAULT_URL_MODEL_PATH}."
            )
        feature_names = list(LexicalURLEngine.FEATURE_NAMES)
        vector = [float(features.get(name, 0.0) or 0.0) for name in feature_names]
        return _compute_tree_shap(model, vector, feature_names)

    def explain_dom_features(self, features: dict[str, Any]) -> dict[str, float]:
        """Compute TreeSHAP attribution values for the 24 structural DOM features.

        Args:
            features: Dictionary of extracted DOM features.

        Returns:
            Dictionary mapping DOM feature names to signed SHAP log-odds contributions.
        """
        if not features:
            return {}
        model = self._get_dom_model()
        if model is None:
            raise FileNotFoundError(
                f"DOM LightGBM model not found at {DEFAULT_DOM_MODEL_PATH}."
            )
        feature_names = list(DOM_FEATURE_NAMES)
        booster = _unwrap_booster(model)
        if hasattr(booster, "num_feature") and booster.num_feature() == 6:
            feature_names = feature_names[:6]
        vector = dom_features_to_vector(features, feature_names)
        shap_map, _ = _compute_tree_shap(model, vector, feature_names)
        return shap_map

    def explain_dom_with_base(
        self, features: dict[str, Any]
    ) -> tuple[dict[str, float], float]:
        """Compute DOM TreeSHAP contributions along with the model's expected base margin."""
        if not features:
            return {}, 0.0
        model = self._get_dom_model()
        if model is None:
            raise FileNotFoundError(
                f"DOM LightGBM model not found at {DEFAULT_DOM_MODEL_PATH}."
            )
        feature_names = list(DOM_FEATURE_NAMES)
        booster = _unwrap_booster(model)
        if hasattr(booster, "num_feature") and booster.num_feature() == 6:
            feature_names = feature_names[:6]
        vector = dom_features_to_vector(features, feature_names)
        return _compute_tree_shap(model, vector, feature_names)


def summarize_top_shap_factors(
    shap_values: dict[str, float],
    *,
    top_k: int = 3,
    positive_only: bool = True,
) -> list[str]:
    """Convert raw SHAP feature attributions into concise human-readable risk phrases."""
    items = [
        (name, val)
        for name, val in shap_values.items()
        if (val > 0 if positive_only else val != 0)
    ]
    items.sort(key=lambda kv: abs(kv[1]), reverse=True)
    top = items[:top_k]
    labels = {
        "path_length": "Unusual URL path length",
        "url_length": "Long URL structure",
        "host_length": "Long hostname",
        "query_length": "Extensive URL query string",
        "subdomain_depth": "Multiple nested subdomains",
        "ip_address_flag": "Direct IP address used instead of domain",
        "at_symbol_count": "URL contains '@' redirect symbol",
        "punycode_flag": "Internationalized punycode domain (homograph risk)",
        "hyphen_count": "Multiple hyphens in hostname",
        "digit_count": "High digit count in URL",
        "digit_letter_ratio": "High ratio of digits to letters in URL",
        "suspicious_word_count": "Phishing-related keywords in URL",
        "char_entropy": "High URL character randomness",
        "host_entropy": "High hostname randomness",
        "is_url_shortener": "Shortened URL hides true destination",
        "tld_length": "Unusual top-level domain length",
        "tld_in_subdomain": "Domain extension spoofed inside subdomain",
        "suspicious_tld_flag": "High-abuse top-level domain",
        "slash_count": "Deep URL path nesting",
        "num_params": "Many URL query parameters",
        "special_char_count": "Heavy use of special URL characters",
        "dot_count": "Many dot-separated labels in hostname",
        "non_standard_port_flag": "Non-standard network port in URL",
        "has_password_input": "Webpage requests a password",
        "password_input_count": "Multiple password input fields on page",
        "external_form_action_count": "Form submits data to an external domain",
        "anchor_domain_mismatch_count": "Deceptive links with mismatched domains",
        "total_forms": "Unusual form structure on page",
        "total_anchors": "Sparse or unusual link density on page",
        "total_inputs": "Form input count profile",
        "hidden_input_count": "Hidden form input fields",
        "email_input_count": "Email credential input field",
        "insecure_form_count": "Unencrypted HTTP form submission",
        "null_or_empty_form_action_count": "Form with empty/placeholder action",
        "external_anchor_ratio": "High share of external links",
        "null_anchor_ratio": "Many placeholder (#/void) links",
        "external_script_ratio": "External JavaScript loaded on page",
        "external_resource_ratio": "High share of third-party page resources",
        "external_favicon_flag": "Favicon loaded from external domain",
        "iframe_count": "Embedded iframe elements",
        "missing_title_flag": "Page is missing an HTML title",
        "meta_refresh_flag": "Automatic meta-refresh redirect",
        "script_tag_count": "Script tag count profile",
        "html_length_log": "Compact or unusual HTML page size",
        "visible_text_ratio": "Low visible text ratio",
        "auth_lure_cue_count": "Authentication/login lure cues in page text",
        "right_click_block_flag": "JavaScript blocks right-click inspection",
    }
    return [f"{labels.get(name, name)} ({name}: {val:+.3f})" for name, val in top]
