"""DOM structural feature scorer with LightGBM, Platt calibration, and rule-based fallback."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DOM_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "dom_lgbm.txt"

DOM_FEATURE_NAMES: list[str] = [
    "has_password_input",
    "password_input_count",
    "external_form_action_count",
    "anchor_domain_mismatch_count",
    "total_forms",
    "total_anchors",
    "total_inputs",
    "hidden_input_count",
    "email_input_count",
    "insecure_form_count",
    "null_or_empty_form_action_count",
    "external_anchor_ratio",
    "null_anchor_ratio",
    "external_script_ratio",
    "external_resource_ratio",
    "external_favicon_flag",
    "iframe_count",
    "missing_title_flag",
    "meta_refresh_flag",
    "script_tag_count",
    "html_length_log",
    "visible_text_ratio",
    "auth_lure_cue_count",
    "right_click_block_flag",
]


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dom_features_to_vector(
    dom_features: dict[str, Any],
    feature_names: list[str] | None = None,
) -> list[float]:
    """Convert an extracted DOM feature dict into an ordered numeric vector."""
    names = feature_names or DOM_FEATURE_NAMES
    computed: dict[str, float] = {
        "has_password_input": float(bool(dom_features.get("has_password_input", False))),
        "password_input_count": float(dom_features.get("password_input_count", 0)),
        "external_form_action_count": float(
            dom_features.get(
                "external_form_action_count",
                len(dom_features.get("external_form_actions", [])),
            )
        ),
        "anchor_domain_mismatch_count": float(
            dom_features.get(
                "anchor_domain_mismatch_count",
                len(dom_features.get("anchor_domain_mismatches", [])),
            )
        ),
    }
    vector: list[float] = []
    for name in names:
        if name in computed:
            vector.append(computed[name])
        else:
            vector.append(float(dom_features.get(name, 0.0) or 0.0))
    return vector


class DOMScorer:
    """Scorer for webpage DOM structural indicators with LightGBM and deterministic fallback."""

    FEATURE_NAMES: list[str] = DOM_FEATURE_NAMES

    def __init__(self, model_path: str | Path | None = None) -> None:
        """Initialize DOM scorer, auto-loading bundled artifact when present."""
        self.model_path: Path | None = (
            Path(model_path)
            if model_path is not None
            else (DEFAULT_DOM_MODEL_PATH if DEFAULT_DOM_MODEL_PATH.is_file() else None)
        )
        self._model: Any = None
        self._calibration: dict[str, Any] | None = None
        self._metadata: dict[str, Any] = {}
        self._active_features: list[str] = list(DOM_FEATURE_NAMES)
        self._is_loaded = False

        if self.model_path is not None and self.model_path.is_file():
            try:
                self.load_model()
            except Exception as exc:
                logger.warning(
                    "Failed to load LightGBM model from %s: %s. Using fallback.",
                    self.model_path,
                    exc,
                )

    @property
    def is_loaded(self) -> bool:
        """Whether the trained LightGBM Booster is loaded."""
        return self._is_loaded and self._model is not None

    def load_model(self) -> None:
        """Load trained LightGBM booster and optional Platt calibration sidecar from disk."""
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(f"LightGBM model weights not found at: {self.model_path}")

        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("lightgbm package is not installed; falling back to rule-based scorer.")
            self._is_loaded = False
            return

        # Load via model_str so Python normalizes CRLF -> LF on Windows checkouts
        booster = lgb.Booster(model_str=self.model_path.read_text(encoding="utf-8"))
        meta_path = self.model_path.with_name(f"{self.model_path.stem}_meta.json")
        metadata: dict[str, Any] = {}
        calibration: dict[str, Any] | None = None
        active_features = list(DOM_FEATURE_NAMES)

        if meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            saved_features = metadata.get("feature_names")
            if isinstance(saved_features, list) and saved_features:
                active_features = [str(f) for f in saved_features]
            cal = metadata.get("platt_calibration")
            if isinstance(cal, dict) and "coef" in cal and "intercept" in cal:
                calibration = cal
        elif booster.num_feature() == 6:
            # Backwards compatibility for legacy 6-feature boosters without sidecar metadata
            active_features = DOM_FEATURE_NAMES[:6]

        self._model = booster
        self._metadata = metadata
        self._calibration = calibration
        self._active_features = active_features
        self._is_loaded = True

    def score_dom(self, dom_features: dict[str, Any]) -> float:
        """Compute phishing probability P_dom from extracted DOM indicators.

        Uses calibrated LightGBM when loaded; otherwise falls back to deterministic rules.
        """
        if not dom_features:
            return 0.0

        if self._is_loaded and self._model is not None:
            try:
                vector = dom_features_to_vector(dom_features, self._active_features)
                if self._calibration is not None:
                    coef = float(self._calibration["coef"])
                    intercept = float(self._calibration["intercept"])
                    raw_score = float(
                        self._model.predict([vector], raw_score=True, num_threads=1)[0]
                    )
                    return float(max(0.0, min(1.0, round(_sigmoid(coef * raw_score + intercept), 4))))

                prob = float(self._model.predict([vector], num_threads=1)[0])
                return float(max(0.0, min(1.0, round(prob, 4))))
            except Exception as exc:
                logger.warning(
                    "LightGBM prediction failed (%s); reverting to rule-based fallback.", exc
                )

        return self._rule_based_fallback(dom_features)

    def _rule_based_fallback(self, dom_features: dict[str, Any]) -> float:
        """Calibrated heuristic scoring when model weights are not present."""
        has_password = bool(dom_features.get("has_password_input", False))
        external_forms = dom_features.get("external_form_actions", [])
        has_external_form = len(external_forms) > 0
        anchor_mismatches = dom_features.get("anchor_domain_mismatches", [])
        mismatch_count = len(anchor_mismatches)

        score = 0.05
        if has_password:
            score += 0.25
        if has_external_form:
            score += 0.20
        if has_password and has_external_form:
            score += 0.35
        if mismatch_count > 0:
            score += min(0.30, 0.15 * mismatch_count)

        return float(max(0.0, min(1.0, round(score, 4))))
