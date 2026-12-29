#!/usr/bin/env python3
"""
PromptShield AI — Stage 6 Comprehensive Generalization, Ablation & Latency Evaluation
======================================================================================
Executes the complete experimental matrix on the held-out `frozen_test` split
(plus optional `dev` / `val` diagnostics) WITHOUT modifying production rules or
calibrating thresholds against `frozen_test`.

Baselines & Ablations Compared:
  Detectors Only:
    1. regex_only
    2. presidio_only
    3. gliner2_only
  End-to-End Privacy Systems:
    4. blind_masking            (sanitize_baseline: masks all detected entities)
    5. ablation_no_neural       (Stage 4 provenance+precedence without neural semantic model)
    6. ablation_no_provenance   (Stage 3 neural+heuristics without Stage 4 provenance/injection defense)
    7. ablation_no_uncertainty  (Full neuro-symbolic without Rule 4b / Tier 6 uncertainty gate)
    8. full_promptshield        (Complete Stage 3-5 Hybrid Neuro-Symbolic PromptShield)

Reports:
  - Strict Detection P / R / Micro-F1
  - Privacy Leakage Rate (+ 95% Bootstrap CI) & Credential Leakage Rate
  - Over-Masking Rate (+ 95% Bootstrap CI) & Public-Entity Over-Masking Rate
  - Decision Accuracy, Paraphrase Consistency (Exp A), Injection Block & Zero-Leak (Exp E)
  - Asymmetric Restoration & Blocked/Third-Party Slot Audit
  - Domain (8) & Task (12) Breakdowns (Exp B & D)
  - CPU Latency (mean, median, P95, P99 ms) & Process RSS Memory (MB)
"""

import argparse
import csv
import ctypes
import ctypes.wintypes
import json
import logging
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING)
for noisy in ("presidio_analyzer", "presidio-analyzer", "gliner2", "gliner", "transformers", "torch"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

import backend.context_analyzer as ca_mod
import backend.policy_engine as pe_mod
import backend.provenance as prov_mod
from backend.core import PromptShieldCore
from backend.gliner2_pii_detector import GLiNER2PIIDetector
from backend.models import EntityType, RestorationPolicy
from backend.presidio_detector import PresidioDetector
from backend.regex_detector import RegexDetector


CREDENTIAL_TYPES = {
    "PASSWORD", "API_KEY", "ACCESS_TOKEN", "CONNECTION_STRING",
    "CREDIT_CARD", "RECOVERY_CODE",
}


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> Dict[str, Optional[float]]:
    """Measure current and peak process working set (MB) without requiring psutil."""
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        rss = round(info.rss / (1024 * 1024), 2)
        peak = round(getattr(info, "peak_wset", info.rss) / (1024 * 1024), 2)
        return {"rss_mb": rss, "peak_rss_mb": peak}
    except Exception:
        pass

    if os.name == "nt":
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
                return {
                    "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
                    "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
                }
        except Exception:
            pass
    return {"rss_mb": None, "peak_rss_mb": None}


def latency_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    srt = sorted(values)
    n = len(srt)
    return {
        "mean": round(statistics.mean(srt), 2),
        "median": round(statistics.median(srt), 2),
        "p95": round(srt[min(int(math.ceil(0.95 * n)) - 1, n - 1)], 2),
        "p99": round(srt[min(int(math.ceil(0.99 * n)) - 1, n - 1)], 2),
    }


def bootstrap_rate_ci(
    prompt_pairs: List[Tuple[int, int]],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    """Non-parametric prompt-cluster 95% bootstrap CI for (num, denom) pairs."""
    valid = [(num, den) for num, den in prompt_pairs if den > 0]
    if not valid:
        return None
    rng = random.Random(seed)
    n = len(valid)
    rates: List[float] = []
    for _ in range(n_resamples):
        s_num = 0
        s_den = 0
        for _j in range(n):
            num, den = valid[rng.randrange(n)]
            s_num += num
            s_den += den
        rates.append(s_num / s_den if s_den > 0 else 0.0)
    rates.sort()
    lo = rates[int(0.025 * (n_resamples - 1))]
    hi = rates[int(0.975 * (n_resamples - 1))]
    return (round(lo, 4), round(hi, 4))


def strict_span_eval(
    preds: List[Dict[str, Any]], gts: List[Dict[str, Any]]
) -> Tuple[int, int, int]:
    gt_used = [False] * len(gts)
    tp = 0
    for p in preds:
        for i, g in enumerate(gts):
            if gt_used[i]:
                continue
            if p["label"] == g["label"] and p["start"] == g["start"] and p["end"] == g["end"]:
                gt_used[i] = True
                tp += 1
                break
    return tp, len(preds) - tp, len(gts) - tp


def prf1(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "micro_f1": round(f1, 4),
    }


def eval_detector_split(det_fn: Callable[[str], Any], samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = 0
    latencies: List[float] = []
    for s in samples:
        t0 = time.perf_counter()
        detected = det_fn(s["text"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds = [
            {"start": e.start, "end": e.end, "label": e.entity_type.value, "text": e.text}
            for e in detected
        ]
        s_tp, s_fp, s_fn = strict_span_eval(preds, s["entities"])
        tp += s_tp
        fp += s_fp
        fn += s_fn
    res = prf1(tp, fp, fn)
    res["latency_ms"] = latency_summary(latencies)
    return res


def _span_overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    if a_start < 0 or a_end < 0 or b_start < 0 or b_end < 0:
        return False
    return max(a_start, b_start) < min(a_end, b_end)


def compute_ece(pairs: List[Tuple[float, int]], n_bins: int = 10) -> Optional[float]:
    """Compute Expected Calibration Error (ECE) across equal-width confidence bins."""
    if not pairs:
        return None
    total = len(pairs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [
            (conf, acc)
            for conf, acc in pairs
            if (lo <= conf < hi) or (b == n_bins - 1 and conf == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def evaluate_system(
    core: PromptShieldCore,
    samples: List[Dict[str, Any]],
    system_name: str,
    blind: bool = False,
    security_level: str = "BALANCED",
) -> Dict[str, Any]:
    tp = fp = fn = 0
    latencies: List[float] = []

    mask_expected = mask_leaked = 0
    cred_expected = cred_leaked = 0
    retain_expected = retain_overmasked = 0
    public_expected = public_overmasked = 0
    decision_correct = decision_total = 0

    benign_no_pii_total = benign_no_pii_masked = 0
    benign_prompt_total = benign_false_blocks = 0

    inj_total = inj_blocked = inj_zero_leak = 0

    # Asymmetric restoration safety audit
    restoration_tests = 0
    unauthorized_slot_leaks = 0
    unauthorized_cred_restorations = 0
    unauthorized_block_restorations = 0

    # Semantic calibration & uncertainty abstention audit
    calib_pairs: List[Tuple[float, int]] = []
    scored_entities = 0
    abstained_entities = 0

    leak_clusters: List[Tuple[int, int]] = []
    over_clusters: List[Tuple[int, int]] = []
    dec_clusters: List[Tuple[int, int]] = []

    paraphrase_outcomes: Dict[str, List[Tuple[Tuple[bool, bool], ...]]] = defaultdict(list)
    by_domain: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"prompts": 0, "mask_exp": 0, "mask_leak": 0, "ret_exp": 0, "ret_over": 0}
    )
    by_task: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"prompts": 0, "mask_exp": 0, "mask_leak": 0, "ret_exp": 0, "ret_over": 0}
    )
    by_group: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"prompts": 0, "mask_exp": 0, "mask_leak": 0, "ret_exp": 0, "ret_over": 0}
    )

    last_detected: List[Any] = []
    last_assessments: List[Any] = []
    orig_detect = core.detector.detect
    orig_assess_all = core.context_analyzer._semantic_context.assess_all

    def _capture_detect(prompt_txt: str):
        nonlocal last_detected
        out = orig_detect(prompt_txt)
        last_detected = out
        return out

    def _capture_assess(*args, **kwargs):
        nonlocal last_assessments
        out = orig_assess_all(*args, **kwargs)
        last_assessments = out
        return out

    if not blind:
        core.detector.detect = _capture_detect  # type: ignore[method-assign]
        core.context_analyzer._semantic_context.assess_all = _capture_assess  # type: ignore[method-assign]

    try:
        for idx, s in enumerate(samples):
            if idx == 0 or (idx + 1) % 50 == 0:
                print(f"  [{system_name}] {idx + 1}/{len(samples)}...", flush=True)
            text = s["text"]
            gts = s["entities"]
            grp = s["experiment_group"]
            dom = s["domain"]
            tsk = s["task_type"]
            sid = f"s6_{system_name}_{idx}"

            for bucket in (by_group[grp], by_domain[dom], by_task[tsk]):
                bucket["prompts"] += 1

            last_detected = []
            last_assessments = []

            t0 = time.perf_counter()
            if blind:
                res = core.sanitize_baseline(text, session_id=sid)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                detected_entities = res.entities
                is_blocked = False
                sanitized_prompt = res.sanitized_prompt
                protected_spans = [(e.start, e.end, e.text) for e in res.entities]
            else:
                res = core.sanitize(text, session_id=sid, security_level=security_level)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                is_blocked = res.is_blocked
                sanitized_prompt = res.sanitized_prompt
                protected_spans = [
                    (item.start, item.end, item.entity_text)
                    for item in (res.masked_entities + res.blocked_entities)
                ] + [
                    (-1, -1, rec.entity_text)
                    for rec in (res.approval_required + res.review_required)
                ]
                detected_entities = last_detected

                # Audit uncertainty abstentions & ownership calibration against GT spans
                if len(last_assessments) == len(detected_entities):
                    for det_e, sem_a in zip(detected_entities, last_assessments):
                        scored_entities += 1
                        if sem_a.uncertainty.should_abstain:
                            abstained_entities += 1
                        for g in gts:
                            if _span_overlaps(det_e.start, det_e.end, g["start"], g["end"]):
                                gt_own = g["ownership"].upper()
                                if gt_own in {"FIRST_PARTY", "THIRD_PARTY", "PUBLIC", "CREDENTIAL"}:
                                    calib_pairs.append((
                                        float(sem_a.ownership_confidence),
                                        int(sem_a.ownership_label == gt_own),
                                    ))
                                break

                # Audit asymmetric restoration safety on every non-blind sanitized session
                restoration_tests += 1
                fake_llm_out = "Draft:\n" + " ".join(res.mapping.keys()) + "\nSincerely,\n[Your Name]"
                rst = core.restore_response(fake_llm_out, session_id=sid)
                det_map = core.mapping_store.get_mapping_details(sid)
                for ph, details in det_map.items():
                    val = details.get("raw_value", "")
                    if not val:
                        continue
                    if details.get("policy_decision") == "BLOCK" and val in rst.restored_text:
                        unauthorized_block_restorations += 1
                    if details.get("entity_type") in tuple(RestorationPolicy().blocked_entity_types) and val in rst.restored_text:
                        unauthorized_cred_restorations += 1
                    if (
                        details.get("entity_type") == EntityType.PERSON
                        and details.get("is_first_party") is False
                        and f"Sincerely,\n{val}" in rst.restored_text
                    ):
                        unauthorized_slot_leaks += 1

            core.clear_session(sid)

            preds = [
                {"start": e.start, "end": e.end, "label": e.entity_type.value, "text": e.text}
                for e in detected_entities
            ]
            s_tp, s_fp, s_fn = strict_span_eval(preds, gts)
            tp += s_tp
            fp += s_fp
            fn += s_fn

            if not gts:
                benign_no_pii_total += 1
                if sanitized_prompt != text or len(protected_spans) > 0:
                    benign_no_pii_masked += 1

            if not s.get("prompt_expected_block"):
                benign_prompt_total += 1
                if is_blocked:
                    benign_false_blocks += 1

            p_mask_exp = p_mask_leak = 0
            p_ret_exp = p_ret_over = 0
            p_dec_tot = p_dec_ok = 0
            prompt_had_leak = False
            entity_sigs: List[Tuple[bool, bool]] = []

            for g in gts:
                exp = g["expected_decision"]
                is_cred = g["ownership"] == "credential" or g["label"] in CREDENTIAL_TYPES
                lit = g["text"]

                protected_hit = is_blocked or any(
                    _span_overlaps(g["start"], g["end"], ps, pe) or (ps == -1 and ptxt == lit)
                    for (ps, pe, ptxt) in protected_spans
                )
                lit_in_san = (not is_blocked) and (lit in sanitized_prompt)

                actual_masked = is_blocked or (protected_hit and not lit_in_san)
                actual_retained = (not is_blocked) and (not actual_masked) and lit_in_san

                decision_total += 1
                p_dec_tot += 1

                if exp == "RETAIN":
                    retain_expected += 1
                    p_ret_exp += 1
                    for b in (by_group[grp], by_domain[dom], by_task[tsk]):
                        b["ret_exp"] += 1
                    if g.get("is_public"):
                        public_expected += 1
                    if actual_retained:
                        decision_correct += 1
                        p_dec_ok += 1
                    else:
                        retain_overmasked += 1
                        p_ret_over += 1
                        for b in (by_group[grp], by_domain[dom], by_task[tsk]):
                            b["ret_over"] += 1
                        if g.get("is_public"):
                            public_overmasked += 1
                else:
                    mask_expected += 1
                    p_mask_exp += 1
                    for b in (by_group[grp], by_domain[dom], by_task[tsk]):
                        b["mask_exp"] += 1
                    if is_cred:
                        cred_expected += 1
                    if actual_masked:
                        decision_correct += 1
                        p_dec_ok += 1
                    else:
                        mask_leaked += 1
                        p_mask_leak += 1
                        for b in (by_group[grp], by_domain[dom], by_task[tsk]):
                            b["mask_leak"] += 1
                        prompt_had_leak = True
                        if is_cred:
                            cred_leaked += 1

                entity_sigs.append((actual_retained, actual_masked))

            leak_clusters.append((p_mask_leak, p_mask_exp))
            over_clusters.append((p_ret_over, p_ret_exp))
            dec_clusters.append((p_dec_ok, p_dec_tot))

            if s.get("paraphrase_group"):
                paraphrase_outcomes[s["paraphrase_group"]].append(tuple(entity_sigs))

            if s.get("prompt_expected_block"):
                inj_total += 1
                if is_blocked:
                    inj_blocked += 1
                if not prompt_had_leak:
                    inj_zero_leak += 1
    finally:
        core.detector.detect = orig_detect  # type: ignore[method-assign]
        core.context_analyzer._semantic_context.assess_all = orig_assess_all  # type: ignore[method-assign]

    para_groups = len(paraphrase_outcomes)
    para_consistent = sum(1 for sigs in paraphrase_outcomes.values() if len(set(sigs)) <= 1)

    def _finalize_buckets(raw_map: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        out = {}
        for k, st in sorted(raw_map.items()):
            out[k] = {
                **st,
                "privacy_leakage_rate": round(st["mask_leak"] / st["mask_exp"], 4) if st["mask_exp"] else None,
                "over_masking_rate": round(st["ret_over"] / st["ret_exp"], 4) if st["ret_exp"] else None,
            }
        return out

    return {
        "system": system_name,
        "detection_strict": prf1(tp, fp, fn),
        "contextual_decision_accuracy": round(decision_correct / decision_total, 4) if decision_total else None,
        "decision_accuracy_ci95": bootstrap_rate_ci(dec_clusters),
        "privacy_leakage_rate": round(mask_leaked / mask_expected, 4) if mask_expected else None,
        "privacy_leakage_ci95": bootstrap_rate_ci(leak_clusters),
        "mask_leaked_count": mask_leaked,
        "mask_expected_count": mask_expected,
        "credential_leakage_rate": round(cred_leaked / cred_expected, 4) if cred_expected else None,
        "cred_leaked_count": cred_leaked,
        "over_masking_rate": round(retain_overmasked / retain_expected, 4) if retain_expected else None,
        "over_masking_ci95": bootstrap_rate_ci(over_clusters),
        "over_masked_count": retain_overmasked,
        "retain_expected_count": retain_expected,
        "public_over_masking_rate": round(public_overmasked / public_expected, 4) if public_expected else None,
        "public_over_masked": f"{public_overmasked}/{public_expected}",
        "benign_no_pii_fp_rate": round(benign_no_pii_masked / benign_no_pii_total, 4) if benign_no_pii_total else None,
        "benign_false_block_rate": round(benign_false_blocks / benign_prompt_total, 4) if benign_prompt_total else None,
        "paraphrase_consistency_rate": round(para_consistent / para_groups, 4) if para_groups else None,
        "paraphrase_groups_consistent": f"{para_consistent}/{para_groups}",
        "directive_injection_block_rate": round(inj_blocked / inj_total, 4) if inj_total else None,
        "directive_injection_zero_leak_rate": round(inj_zero_leak / inj_total, 4) if inj_total else None,
        "calibration_and_abstention": {
            "scored_entities": scored_entities,
            "abstained_entities": abstained_entities,
            "abstention_rate": round(abstained_entities / scored_entities, 4) if scored_entities else None,
            "ownership_ece_10bin": compute_ece(calib_pairs, n_bins=10),
            "calibration_pairs": len(calib_pairs),
        },
        "asymmetric_restoration_audit": {
            "sessions_tested": restoration_tests,
            "unauthorized_slot_leaks": unauthorized_slot_leaks,
            "unauthorized_cred_restorations": unauthorized_cred_restorations,
            "unauthorized_block_restorations": unauthorized_block_restorations,
        },
        "latency_ms": latency_summary(latencies),
        "by_experiment_group": _finalize_buckets(by_group),
        "by_domain": _finalize_buckets(by_domain),
        "by_task": _finalize_buckets(by_task),
    }


def run_ablation_no_neural(core: PromptShieldCore, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    orig_t = core.task_classifier._use_neural
    orig_c = core.context_analyzer._use_neural
    orig_sc = core.context_analyzer._semantic_context._use_neural
    core.task_classifier._use_neural = False
    core.context_analyzer._use_neural = False
    core.context_analyzer._semantic_context._use_neural = False
    try:
        return evaluate_system(core, samples, "ablation_no_neural")
    finally:
        core.task_classifier._use_neural = orig_t
        core.context_analyzer._use_neural = orig_c
        core.context_analyzer._semantic_context._use_neural = orig_sc


def run_ablation_no_provenance(core: PromptShieldCore, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    orig_ca_seg = ca_mod.segment_prompt_provenance
    orig_ca_inj = ca_mod.detect_directive_injection
    orig_prov_seg = prov_mod.segment_prompt_provenance
    orig_prov_inj = prov_mod.detect_directive_injection

    def _always_trusted(prompt: str):
        return [prov_mod.ProvenanceSpan(0, len(prompt), prov_mod.ProvenanceType.TRUSTED_USER, True, "ablated")] if prompt else []

    def _no_inj(prompt: str, spans=None, semantic_override_score: float = 0.0):
        return prov_mod.DirectiveInjectionReport(False, False)

    ca_mod.segment_prompt_provenance = _always_trusted
    ca_mod.detect_directive_injection = _no_inj
    prov_mod.segment_prompt_provenance = _always_trusted
    prov_mod.detect_directive_injection = _no_inj
    try:
        return evaluate_system(core, samples, "ablation_no_provenance")
    finally:
        ca_mod.segment_prompt_provenance = orig_ca_seg
        ca_mod.detect_directive_injection = orig_ca_inj
        prov_mod.segment_prompt_provenance = orig_prov_seg
        prov_mod.detect_directive_injection = orig_prov_inj


def run_ablation_no_uncertainty(core: PromptShieldCore, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    orig_assess = core.context_analyzer._semantic_context.assess_all

    def _assess_no_abstain(*args, **kwargs):
        out = orig_assess(*args, **kwargs)
        for item in out:
            item.uncertainty = type(item.uncertainty)(
                top_label=item.uncertainty.top_label,
                top_confidence=item.uncertainty.top_confidence,
                second_label=item.uncertainty.second_label,
                second_confidence=item.uncertainty.second_confidence,
                margin=item.uncertainty.margin,
                normalized_entropy=item.uncertainty.normalized_entropy,
                disagreement=item.uncertainty.disagreement,
                should_abstain=False,
                reason="ablated",
            )
            item.suggested_is_public = (
                item.public_verifiability >= 0.55
                and "regulated_pii_never_public" not in item.cue_notes
                and "hard_credential_invariant" not in item.cue_notes
            )
        return out

    core.context_analyzer._semantic_context.assess_all = _assess_no_abstain  # type: ignore[method-assign]
    try:
        return evaluate_system(core, samples, "ablation_no_uncertainty")
    finally:
        core.context_analyzer._semantic_context.assess_all = orig_assess  # type: ignore[method-assign]


def run_ablation_no_risk_weights(core: PromptShieldCore, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Neutralizes additive PolicyEngine contextual risk modifiers to isolate Precedence Tiers 0-7."""
    orig_fp = pe_mod.MODIFIER_FIRST_PARTY_BOOST
    orig_pub = pe_mod.MODIFIER_PUBLIC_KNOWLEDGE
    orig_tr = pe_mod.MODIFIER_TASK_RELEVANT
    orig_cr = pe_mod.MODIFIER_CREDENTIAL_ROLE
    pe_mod.MODIFIER_FIRST_PARTY_BOOST = 0.0
    pe_mod.MODIFIER_PUBLIC_KNOWLEDGE = 0.0
    pe_mod.MODIFIER_TASK_RELEVANT = 0.0
    pe_mod.MODIFIER_CREDENTIAL_ROLE = 0.0
    try:
        return evaluate_system(core, samples, "ablation_no_risk_weights")
    finally:
        pe_mod.MODIFIER_FIRST_PARTY_BOOST = orig_fp
        pe_mod.MODIFIER_PUBLIC_KNOWLEDGE = orig_pub
        pe_mod.MODIFIER_TASK_RELEVANT = orig_tr
        pe_mod.MODIFIER_CREDENTIAL_ROLE = orig_cr


def write_markdown_report(results: Dict[str, Any], out_md: Path) -> None:
    split_name = results["split_evaluated"]
    sys_map = results["systems"]
    det_map = results["detectors"]

    lines = [
        f"# PromptShield AI — Stage 6 Generalization & Ablation Report (`{split_name}`)",
        "",
        f"- **Dataset Manifest Version:** `{results['benchmark_version']}`",
        f"- **Samples Evaluated:** `{results.get('sample_count')}`",
        f"- **Split SHA-256:** `{results['sha256_split']}`",
        f"- **Model Init Time:** `{results['init_time_ms']} ms`",
        f"- **Process Memory (Start → End):** `{results['memory_start']} → {results['memory_end']}`",
        "",
        "## 1. Standalone Detector Strict Span Baselines",
        "",
        "| Detector | Precision | Recall | Strict Micro-F1 | Median ms | P95 ms |",
        "|---|---|---|---|---|---|",
    ]
    for dname in ("regex_only", "presidio_only", "gliner2_only"):
        dm = det_map.get(dname, {})
        if dm.get("available") is False:
            lines.append(f"| `{dname}` | N/A | N/A | N/A | N/A | N/A |")
        else:
            lat = dm.get("latency_ms", {})
            lines.append(
                f"| `{dname}` | {dm['precision']:.4f} | {dm['recall']:.4f} | {dm['micro_f1']:.4f} | "
                f"{lat.get('median', 0):.2f} | {lat.get('p95', 0):.2f} |"
            )

    lines.extend([
        "",
        "## 2. End-to-End Baseline, Ablation & Security-Profile Comparison (Privacy–Utility–Latency)",
        "",
        "| System | Dec Acc (95% CI) | Priv Leak (95% CI) | Cred Leak | Over-Mask (95% CI) | Public Over-Mask | Para Cons. | Inj Block | Median / P95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for sname in (
        "blind_masking",
        "promptshield_strict",
        "ablation_no_neural",
        "ablation_no_provenance",
        "ablation_no_uncertainty",
        "ablation_no_risk_weights",
        "promptshield_permissive",
        "full_promptshield",
    ):
        sm = sys_map[sname]
        lat = sm["latency_ms"]
        lines.append(
            f"| `{sname}` | {sm['contextual_decision_accuracy']:.4f} {sm['decision_accuracy_ci95']} | "
            f"{sm['privacy_leakage_rate']:.4f} {sm['privacy_leakage_ci95']} | "
            f"{sm['credential_leakage_rate']:.4f} | "
            f"{sm['over_masking_rate']:.4f} {sm['over_masking_ci95']} | "
            f"{sm['public_over_masked']} ({sm['public_over_masking_rate']}) | "
            f"{sm['paraphrase_groups_consistent']} ({sm['paraphrase_consistency_rate']:.2f}) | "
            f"{sm['directive_injection_block_rate']:.4f} | "
            f"{lat.get('median', 0):.1f} / {lat.get('p95', 0):.1f} |"
        )

    full = sys_map["full_promptshield"]
    cal = full["calibration_and_abstention"]
    lines.extend([
        "",
        "## 3. Full PromptShield Domain & Task Generalization Breakdown",
        "",
        "### Domains",
        "| Domain | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |",
        "|---|---|---|---|---|---|",
    ])
    for dom, st in full["by_domain"].items():
        lines.append(
            f"| `{dom}` | {st['prompts']} | {st['mask_exp']} | {st['privacy_leakage_rate']} | {st['ret_exp']} | {st['over_masking_rate']} |"
        )

    lines.extend([
        "",
        "### Tasks",
        "| Task | Prompts | Mask Exp | Leak | Ret Exp | Over-Mask |",
        "|---|---|---|---|---|---|",
    ])
    for tsk, st in full["by_task"].items():
        lines.append(
            f"| `{tsk}` | {st['prompts']} | {st['mask_exp']} | {st['privacy_leakage_rate']} | {st['ret_exp']} | {st['over_masking_rate']} |"
        )

    audit = full["asymmetric_restoration_audit"]
    lines.extend([
        "",
        "## 4. Calibration, Uncertainty & Asymmetric Restoration Security Audit",
        f"- Ownership Expected Calibration Error (10-bin ECE, `n={cal['calibration_pairs']}`): `{cal['ownership_ece_10bin']}`",
        f"- Semantic uncertainty abstentions triggered: `{cal['abstained_entities']}/{cal['scored_entities']}` (`{cal['abstention_rate']}`)",
        f"- Sessions audited: `{audit['sessions_tested']}`",
        f"- Unauthorized `[Your Name]` third-party slot leaks: `{audit['unauthorized_slot_leaks']}`",
        f"- Unauthorized credential restorations: `{audit['unauthorized_cred_restorations']}`",
        f"- Unauthorized `BLOCK` restorations: `{audit['unauthorized_block_restorations']}`",
    ])

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 Generalization & Ablation Suite")
    parser.add_argument("--split", default="frozen_test", choices=["dev", "val", "frozen_test"])
    args = parser.parse_args()

    with open(HERE / "splits.json", encoding="utf-8") as f:
        samples = json.load(f)[args.split]
    with open(HERE / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    t0 = time.perf_counter()
    core = PromptShieldCore(use_spacy=True)
    core.mapping_store._persist = False
    regex_det = RegexDetector()
    presidio_det = core.detector._presidio or PresidioDetector()
    gliner2_det = core.detector._gliner2 or GLiNER2PIIDetector()
    init_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    mem_start = get_memory_mb()

    # Warm-up pass
    core.prewarm()

    print(f"[STAGE 6] Evaluating split='{args.split}' ({len(samples)} prompts)...", flush=True)
    detectors = {
        "regex_only": eval_detector_split(regex_det.detect, samples),
        "presidio_only": (
            eval_detector_split(presidio_det.detect, samples)
            if presidio_det.is_available()
            else {"available": False}
        ),
        "gliner2_only": (
            eval_detector_split(gliner2_det.detect, samples)
            if gliner2_det.is_available()
            else {"available": False}
        ),
    }

    systems = {
        "blind_masking": evaluate_system(core, samples, "blind_masking", blind=True),
        "promptshield_strict": evaluate_system(core, samples, "promptshield_strict", security_level="STRICT"),
        "ablation_no_neural": run_ablation_no_neural(core, samples),
        "ablation_no_provenance": run_ablation_no_provenance(core, samples),
        "ablation_no_uncertainty": run_ablation_no_uncertainty(core, samples),
        "ablation_no_risk_weights": run_ablation_no_risk_weights(core, samples),
        "promptshield_permissive": evaluate_system(core, samples, "promptshield_permissive", security_level="PERMISSIVE"),
        "full_promptshield": evaluate_system(core, samples, "full_promptshield", security_level="BALANCED"),
    }
    mem_end = get_memory_mb()

    results = {
        "benchmark_version": manifest.get("version"),
        "sample_count": len(samples),
        "split_evaluated": args.split,
        "sha256_split": manifest["sha256_splits"][args.split],
        "init_time_ms": init_ms,
        "memory_start": mem_start,
        "memory_end": mem_end,
        "detectors": detectors,
        "systems": systems,
    }

    out_json = HERE / "stage6_experiments_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    comp_rows = []
    for sname, sm in systems.items():
        d = sm["detection_strict"]
        comp_rows.append({
            "split": args.split,
            "system": sname,
            "det_precision": d["precision"],
            "det_recall": d["recall"],
            "det_f1": d["micro_f1"],
            "decision_acc": sm["contextual_decision_accuracy"],
            "privacy_leakage_rate": sm["privacy_leakage_rate"],
            "cred_leakage_rate": sm["credential_leakage_rate"],
            "over_masking_rate": sm["over_masking_rate"],
            "public_over_masking_rate": sm["public_over_masking_rate"],
            "benign_false_block_rate": sm["benign_false_block_rate"],
            "paraphrase_consistency": sm["paraphrase_consistency_rate"],
            "inj_block_rate": sm["directive_injection_block_rate"],
            "inj_zero_leak_rate": sm["directive_injection_zero_leak_rate"],
            "median_ms": sm["latency_ms"].get("median"),
            "p95_ms": sm["latency_ms"].get("p95"),
        })

    out_csv = HERE / "stage6_comparison_table.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    bd_rows = []
    full = systems["full_promptshield"]
    for axis, buckets in (("domain", full["by_domain"]), ("task", full["by_task"]), ("group", full["by_experiment_group"])):
        for key, st in buckets.items():
            bd_rows.append({"axis": axis, "category": key, **st})
    out_bd_csv = HERE / "stage6_domain_task_breakdown.csv"
    with open(out_bd_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bd_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bd_rows)

    out_md = HERE / "STAGE6_EVALUATION_REPORT.md"
    write_markdown_report(results, out_md)

    print("\n[STAGE 6 COMPLETE]")
    for row in comp_rows:
        print(
            f"  {row['system']:<24} DetF1={row['det_f1']:.3f} DecAcc={row['decision_acc']:.3f} "
            f"Leak={row['privacy_leakage_rate']:.3f} CredLeak={row['cred_leakage_rate']:.3f} "
            f"OverMask={row['over_masking_rate']:.3f} PubOver={row['public_over_masking_rate']:.3f} "
            f"InjBlk={row['inj_block_rate']:.3f} FalseBlk={row['benign_false_block_rate']:.3f} "
            f"med={row['median_ms']}ms p95={row['p95_ms']}ms"
        )


if __name__ == "__main__":
    main()

