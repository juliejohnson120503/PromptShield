"""
Uncertainty Estimation & Abstention Utilities for PromptShield AI (Stage 3)
=========================================================================
Provides calibrated probability normalization (temperature scaling),
normalized Shannon entropy, top-1 / top-2 margin, neural-symbolic disagreement
measurement, and conservative abstention decisions.

Calibration parameters default to neutral / validation-tuned values;
never calibrate thresholds against frozen test sets.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# Default calibration constants (tuned on validation split only)
DEFAULT_TEMPERATURE: float = 1.0
DEFAULT_ENTROPY_THRESHOLD: float = 0.78
DEFAULT_MARGIN_THRESHOLD: float = 0.10
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.48


@dataclass(frozen=True)
class UncertaintyMetrics:
    """Structured uncertainty assessment for a classification prediction."""
    top_label: str
    top_confidence: float
    second_label: Optional[str]
    second_confidence: float
    margin: float
    normalized_entropy: float
    disagreement: float
    should_abstain: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "top_label": self.top_label,
            "top_confidence": round(self.top_confidence, 4),
            "second_label": self.second_label,
            "second_confidence": round(self.second_confidence, 4),
            "margin": round(self.margin, 4),
            "normalized_entropy": round(self.normalized_entropy, 4),
            "disagreement": round(self.disagreement, 4),
            "should_abstain": self.should_abstain,
            "reason": self.reason,
        }


def calibrate_scores(
    raw_scores: Dict[str, float],
    temperature: float = DEFAULT_TEMPERATURE,
) -> Dict[str, float]:
    """
    Convert non-negative raw confidence scores into a temperature-scaled
    probability distribution summing to 1.0.

    Uses log-odds / logit sharpening bounded away from 0/1 to avoid
    divide-by-zero or infinite logits when multi-label model outputs hit
    near-boundary confidences.
    """
    if not raw_scores:
        return {}

    temp = max(1e-3, float(temperature))
    eps = 1e-6
    logits: Dict[str, float] = {}
    for label, score in raw_scores.items():
        p = min(1.0 - eps, max(eps, float(score)))
        logits[label] = math.log(p / (1.0 - p)) / temp

    max_logit = max(logits.values())
    exps = {lbl: math.exp(val - max_logit) for lbl, val in logits.items()}
    total = sum(exps.values()) or 1.0
    return {lbl: val / total for lbl, val in exps.items()}


def normalized_shannon_entropy(probs: Dict[str, float]) -> float:
    """
    Compute Shannon entropy normalized by log(K) so values lie in [0.0, 1.0].
    0.0 indicates complete certainty; 1.0 indicates a uniform distribution.
    """
    k = len(probs)
    if k <= 1:
        return 0.0
    entropy = 0.0
    for p in probs.values():
        if p > 1e-12:
            entropy -= p * math.log(p)
    return max(0.0, min(1.0, entropy / math.log(k)))


def compute_uncertainty(
    probs: Dict[str, float],
    symbolic_top_label: Optional[str] = None,
    conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> UncertaintyMetrics:
    """
    Evaluate confidence, margin, normalized entropy, and symbolic disagreement
    over a probability distribution and decide whether to abstain conservatively.
    """
    if not probs:
        return UncertaintyMetrics(
            top_label="UNKNOWN",
            top_confidence=0.0,
            second_label=None,
            second_confidence=0.0,
            margin=0.0,
            normalized_entropy=1.0,
            disagreement=0.0,
            should_abstain=True,
            reason="Empty probability distribution",
        )

    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    top_label, top_conf = ranked[0]
    second_label, second_conf = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = max(0.0, top_conf - second_conf)
    entropy = normalized_shannon_entropy(probs)

    disagreement = 0.0
    if symbolic_top_label and symbolic_top_label != top_label:
        sym_prob = probs.get(symbolic_top_label, 0.0)
        disagreement = max(0.0, top_conf - sym_prob)

    reasons = []
    if top_conf < conf_threshold:
        reasons.append(f"low_conf({top_conf:.2f}<{conf_threshold:.2f})")
    if entropy > entropy_threshold:
        reasons.append(f"high_entropy({entropy:.2f}>{entropy_threshold:.2f})")
    if len(ranked) > 1 and margin < margin_threshold:
        reasons.append(f"narrow_margin({margin:.2f}<{margin_threshold:.2f})")

    should_abstain = len(reasons) > 0
    reason_str = "; ".join(reasons) if reasons else "confident_consensus"

    return UncertaintyMetrics(
        top_label=top_label,
        top_confidence=top_conf,
        second_label=second_label,
        second_confidence=second_conf,
        margin=margin,
        normalized_entropy=entropy,
        disagreement=disagreement,
        should_abstain=should_abstain,
        reason=reason_str,
    )


def fit_temperature_nll(
    logits_or_probs: list[Tuple[Dict[str, float], str]],
    candidate_temps: Optional[list[float]] = None,
) -> float:
    """
    Find the scalar temperature T minimizing validation Negative Log-Likelihood
    over a held-out calibration set (dev/val only).
    """
    if not logits_or_probs:
        return DEFAULT_TEMPERATURE
    temps = candidate_temps or [0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5]
    best_t = DEFAULT_TEMPERATURE
    best_nll = float("inf")
    eps = 1e-9
    for t in temps:
        nll = 0.0
        for raw, target in logits_or_probs:
            probs = calibrate_scores(raw, temperature=t)
            nll -= math.log(max(eps, probs.get(target, eps)))
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return best_t

