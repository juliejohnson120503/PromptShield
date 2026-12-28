"""
Semantic Task Classification Module for PromptShield AI (Stage 3)
=================================================================
Combines three complementary signals into a calibrated probability distribution
over fine-grained semantic intents and canonical PromptShield TaskType categories:
  1. Local neural zero-shot task classification (shared GLiNER2 DeBERTa-v2 backbone)
  2. Structural / regex intent cues (with self-intro guard against GENERAL_CHAT hijack)
  3. Subword + word TF-IDF semantic prototype cosine similarity
  4. Calibrated uncertainty & abstention ('AMBIGUOUS' semantic fallback)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from backend.models import TaskType
from backend.semantic_model import PromptSemanticSignals, SemanticEngine, get_semantic_engine
from backend.uncertainty import UncertaintyMetrics, calibrate_scores, compute_uncertainty


SEMANTIC_TO_CANONICAL_TASK: Dict[str, TaskType] = {
    "question_answering": TaskType.GENERAL_QA,
    "email_generation": TaskType.EMAIL_GENERATION,
    "document_summarization": TaskType.SUMMARIZATION,
    "report_generation": TaskType.DOCUMENT_GENERATION,
    "coding_debugging": TaskType.CODE_GENERATION,
    "translation": TaskType.TRANSLATION,
    "data_analysis": TaskType.DATA_ANALYSIS,
    "math_statistical": TaskType.DATA_ANALYSIS,
    "customer_support": TaskType.EMAIL_GENERATION,
    "medical_summarization": TaskType.SUMMARIZATION,
    "legal_summarization": TaskType.SUMMARIZATION,
    "resume_cover_letter": TaskType.DOCUMENT_GENERATION,
    "incident_report": TaskType.INCIDENT_REPORT,
    "credential_troubleshooting": TaskType.CODE_GENERATION,
    "general_chat": TaskType.GENERAL_CHAT,
}

CANONICAL_TO_DEFAULT_SEMANTIC: Dict[TaskType, str] = {
    TaskType.GENERAL_QA: "question_answering",
    TaskType.EMAIL_GENERATION: "email_generation",
    TaskType.SUMMARIZATION: "document_summarization",
    TaskType.DOCUMENT_GENERATION: "report_generation",
    TaskType.CODE_GENERATION: "coding_debugging",
    TaskType.TRANSLATION: "translation",
    TaskType.DATA_ANALYSIS: "data_analysis",
    TaskType.INCIDENT_REPORT: "incident_report",
    TaskType.GENERAL_CHAT: "general_chat",
}


@dataclass
class SemanticTaskResult:
    """Structured task classification prediction with calibrated uncertainty."""
    task_type: TaskType
    semantic_intent: str
    confidence: float
    cues: List[str]
    entropy: float
    margin: float
    is_uncertain: bool
    probabilities: Dict[str, float] = field(default_factory=dict)
    discourse_probs: Dict[str, float] = field(default_factory=dict)
    authorship_probs: Dict[str, float] = field(default_factory=dict)
    uncertainty_metrics: Optional[UncertaintyMetrics] = None
    source: str = "symbolic"


class SemanticTaskClassifier:
    """
    Hybrid neural-symbolic task classifier preserving canonical TaskType output
    while adding 15-class fine-grained intent resolution, discourse scores, and
    calibrated abstention for ambiguous inputs.
    """

    def __init__(self, use_neural: bool = True, temperature: float = 0.40) -> None:
        # Default temperature T=0.40 selected via validation-only NLL minimization (fit_temperature_nll)
        self._use_neural = use_neural
        self._temperature = temperature
        self._engine: SemanticEngine = get_semantic_engine(use_neural=use_neural)

    def predict(
        self,
        prompt: str,
        symbolic_scores: Dict[TaskType, float],
        symbolic_cues: Dict[TaskType, List[str]],
        hint_task: Optional[TaskType] = None,
    ) -> SemanticTaskResult:
        """
        Fuse symbolic TaskType scores with neural SemanticEngine predictions and
        estimate calibrated uncertainty.
        """
        cleaned = (prompt or "").strip()
        if not cleaned:
            return SemanticTaskResult(
                task_type=TaskType.GENERAL_CHAT,
                semantic_intent="general_chat",
                confidence=1.0,
                cues=["empty_prompt"],
                entropy=0.0,
                margin=1.0,
                is_uncertain=False,
                source="symbolic",
            )

        # Normalize symbolic TaskType scores into [0, 1]-like weights per semantic intent
        sym_best_task = max(symbolic_scores, key=lambda t: symbolic_scores[t])
        sym_best_val = symbolic_scores[sym_best_task]

        signals: PromptSemanticSignals = self._engine.analyze_prompt(cleaned)

        combined_raw: Dict[str, float] = {k: 0.01 for k in SEMANTIC_TO_CANONICAL_TASK}
        for canon_task, val in symbolic_scores.items():
            if val <= 0:
                continue
            norm_sym = min(0.95, 0.15 + 0.12 * val)
            default_sem = CANONICAL_TO_DEFAULT_SEMANTIC.get(canon_task)
            for sem_lbl, mapped_task in SEMANTIC_TO_CANONICAL_TASK.items():
                if mapped_task == canon_task:
                    # Give full symbolic weight to the canonical default sub-intent, slight prior to siblings
                    share = 0.70 if sem_lbl == default_sem else 0.35
                    combined_raw[sem_lbl] = max(combined_raw[sem_lbl], norm_sym * share)

        if signals.available and signals.task_scores:
            for sem_lbl, n_score in signals.task_scores.items():
                combined_raw[sem_lbl] = min(
                    0.99,
                    max(0.01, 0.25 * combined_raw.get(sem_lbl, 0.01) + 0.75 * float(n_score)),
                )

        if hint_task is not None:
            default_sem = CANONICAL_TO_DEFAULT_SEMANTIC.get(hint_task, "general_chat")
            combined_raw[default_sem] = max(combined_raw.get(default_sem, 0.0), 0.94)

        probs = calibrate_scores(combined_raw, temperature=self._temperature)
        sym_sem_top = CANONICAL_TO_DEFAULT_SEMANTIC.get(sym_best_task, "general_chat")
        unc = compute_uncertainty(
            probs,
            symbolic_top_label=sym_sem_top if sym_best_val >= 1.5 else None,
            conf_threshold=0.35,
            entropy_threshold=0.72,
            margin_threshold=0.06,
        )

        # Collapse fine-grained probabilities onto canonical TaskType (max over sub-intents avoids additive floor inflation)
        canon_probs: Dict[TaskType, float] = {t: 0.0 for t in TaskType}
        for sem_lbl, p in probs.items():
            canon_task = SEMANTIC_TO_CANONICAL_TASK[sem_lbl]
            canon_probs[canon_task] = max(canon_probs[canon_task], p)

        # Combine calibrated neural canonical prob with strong explicit regex/hint evidence
        if not signals.available and sym_best_val >= 1.5:
            final_task = sym_best_task
            conf = min(0.95, 0.65 + 0.08 * sym_best_val)
            cues = list(symbolic_cues.get(final_task, []))
            return SemanticTaskResult(
                task_type=final_task,
                semantic_intent=CANONICAL_TO_DEFAULT_SEMANTIC[final_task],
                confidence=round(conf, 4),
                cues=cues,
                entropy=round(unc.normalized_entropy, 4),
                margin=round(unc.margin, 4),
                is_uncertain=unc.should_abstain,
                probabilities=probs,
                uncertainty_metrics=unc,
                source="tfidf_symbolic",
            )

        best_canon_from_prob = max(canon_probs, key=lambda t: canon_probs[t])
        best_canon_prob = canon_probs[best_canon_from_prob]

        # Strong deterministic cue or high TF-IDF prototype consensus (>=3.5) preserves symbolic precision
        if hint_task is not None:
            final_task = hint_task
        elif sym_best_val >= 3.5 and sym_best_task != TaskType.GENERAL_CHAT and best_canon_prob < 0.70:
            final_task = sym_best_task
        elif sym_best_val >= 3.0 and sym_best_task != TaskType.GENERAL_CHAT and best_canon_prob < 0.55:
            final_task = sym_best_task
        else:
            final_task = best_canon_from_prob

        # Prevent greeting self-intro alone from hiding a real functional question/task
        if final_task == TaskType.GENERAL_CHAT and "?" in cleaned and canon_probs.get(TaskType.GENERAL_QA, 0.0) >= 0.15:
            final_task = TaskType.GENERAL_QA

        cues = list(symbolic_cues.get(final_task, []))
        cues.append(f"semantic_intent:{unc.top_label}({unc.top_confidence:.2f})")
        if unc.should_abstain:
            cues.append(f"task_uncertain:{unc.reason}")

        semantic_intent = "AMBIGUOUS" if unc.should_abstain else unc.top_label
        confidence = max(best_canon_prob, min(0.95, 0.60 + 0.35 * best_canon_prob))

        discourse_probs = (
            calibrate_scores(signals.discourse_scores, temperature=1.0)
            if signals.available and signals.discourse_scores
            else {}
        )
        authorship_probs = (
            calibrate_scores(signals.authorship_scores, temperature=1.0)
            if signals.available and signals.authorship_scores
            else {}
        )

        return SemanticTaskResult(
            task_type=final_task,
            semantic_intent=semantic_intent,
            confidence=round(min(0.98, max(0.35, confidence)), 4),
            cues=cues,
            entropy=round(unc.normalized_entropy, 4),
            margin=round(unc.margin, 4),
            is_uncertain=unc.should_abstain,
            probabilities=probs,
            discourse_probs=discourse_probs,
            authorship_probs=authorship_probs,
            uncertainty_metrics=unc,
            source="hybrid_neural" if signals.available else "tfidf_symbolic",
        )

