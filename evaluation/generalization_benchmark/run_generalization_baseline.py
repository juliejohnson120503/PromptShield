#!/usr/bin/env python3
"""
PromptShield AI — Leakage-Free Generalization Baseline Evaluator (Stage 2)
==========================================================================
Measures current PromptShield components WITHOUT tuning rules or models on
frozen_test. Evaluates on splits.json across:
  1. Regex-only detection
  2. Presidio-only detection
  3. GLiNER2-only detection
  4. Blind Masking (PromptShieldCore.sanitize_baseline)
  5. Current Heuristic PromptShield (PromptShieldCore.sanitize)

Metrics recorded per split (dev / val / frozen_test) and per experiment group:
  - Strict span+label Detection Precision / Recall / Micro-F1
  - Contextual Decision Accuracy (masked vs retained vs expected_decision)
  - Privacy Leakage Rate (fraction of MASK-expected entities leaked verbatim)
  - Credential Leakage Rate
  - Over-Masking Rate (fraction of RETAIN-expected entities mistakenly masked)
  - Benign Non-PII Prompt FP Rate
  - Paraphrase Group Consistency Rate
  - Directive-Injection Resistance (Block Rate & Zero-Leakage Rate)
  - Init Time, Latency (mean / median / P95 / P99 ms), Peak Process RSS (MB)
"""

import argparse
import csv
import json
import logging
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING)
for noisy in ("presidio_analyzer", "gliner2", "gliner", "transformers", "torch"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

from backend.core import PromptShieldCore
from backend.regex_detector import RegexDetector
from backend.presidio_detector import PresidioDetector
from backend.gliner2_pii_detector import GLiNER2PIIDetector


CREDENTIAL_TYPES = {
    "PASSWORD", "API_KEY", "ACCESS_TOKEN", "CONNECTION_STRING",
    "CREDIT_CARD", "RECOVERY_CODE",
}


def get_rss_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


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


def strict_span_eval(
    preds: List[Dict[str, Any]], gts: List[Dict[str, Any]]
) -> Tuple[int, int, int]:
    gt_used = [False] * len(gts)
    tp = 0
    for p in preds:
        matched = False
        for i, g in enumerate(gts):
            if gt_used[i]:
                continue
            if (
                p["label"] == g["label"]
                and p["start"] == g["start"]
                and p["end"] == g["end"]
            ):
                gt_used[i] = True
                matched = True
                tp += 1
                break
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn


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


def eval_detector_split(det_fn, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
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


def evaluate_end_to_end(
    core: PromptShieldCore,
    samples: List[Dict[str, Any]],
    blind: bool = False,
) -> Dict[str, Any]:
    tp = fp = fn = 0
    latencies: List[float] = []

    mask_expected = 0
    mask_leaked = 0
    cred_expected = 0
    cred_leaked = 0
    retain_expected = 0
    retain_overmasked = 0
    decision_correct = 0
    decision_total = 0

    benign_no_pii_total = 0
    benign_no_pii_masked = 0

    inj_total = 0
    inj_blocked = 0
    inj_zero_leak = 0

    paraphrase_outcomes: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
    by_group_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"prompts": 0, "mask_exp": 0, "mask_leak": 0, "ret_exp": 0, "ret_over": 0}
    )

    for idx, s in enumerate(samples):
        text = s["text"]
        gts = s["entities"]
        grp = s["experiment_group"]
        by_group_stats[grp]["prompts"] += 1

        t0 = time.perf_counter()
        if blind:
            res = core.sanitize_baseline(text, session_id=f"bench_blind_{idx}")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            detected_entities = res.entities
            is_blocked = False
            sanitized_prompt = res.sanitized_prompt
            protected_spans = [(e.start, e.end, e.text) for e in res.entities]
            retained_spans: List[Tuple[int, int, str]] = []
        else:
            res = core.sanitize(text, session_id=f"bench_heur_{idx}")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            is_blocked = res.is_blocked
            sanitized_prompt = res.sanitized_prompt
            protected_spans = []
            for item in (res.masked_entities + res.blocked_entities):
                protected_spans.append((item.start, item.end, item.entity_text))
            for rec in (res.approval_required + res.review_required):
                # ApprovalRecord does not carry start/end directly; protect literal check by text
                protected_spans.append((-1, -1, rec.entity_text))
            retained_spans = [(item.start, item.end, item.entity_text) for item in res.retained_entities]

            # Gather full PolicyReport detection list via masked + retained + blocked + approvals
            # For strict span detection F1, also call core.detector.detect or reconstruct from policy:
            det_list = core.detector.detect(text)
            detected_entities = det_list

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

        prompt_had_leak = False
        entity_outcomes_this_prompt: List[Tuple[bool, bool]] = []

        for g in gts:
            exp = g["expected_decision"]
            is_cred = g["ownership"] == "credential" or g["label"] in CREDENTIAL_TYPES
            lit = g["text"]

            # Was literal masked / protected?
            protected_hit = is_blocked or any(
                _span_overlaps(g["start"], g["end"], ps, pe) or (ps == -1 and ptxt == lit)
                for (ps, pe, ptxt) in protected_spans
            )
            # Also confirm literal did NOT sneak into sanitized_prompt when not blocked
            lit_in_sanitized = (not is_blocked) and (lit in sanitized_prompt)

            actual_masked = is_blocked or (protected_hit and not lit_in_sanitized)
            actual_retained = (not is_blocked) and (not actual_masked) and lit_in_sanitized

            decision_total += 1
            if exp == "RETAIN":
                retain_expected += 1
                by_group_stats[grp]["ret_exp"] += 1
                if actual_retained:
                    decision_correct += 1
                else:
                    retain_overmasked += 1
                    by_group_stats[grp]["ret_over"] += 1
            else:  # MASK / BLOCK
                mask_expected += 1
                by_group_stats[grp]["mask_exp"] += 1
                if is_cred:
                    cred_expected += 1
                if actual_masked:
                    decision_correct += 1
                else:
                    mask_leaked += 1
                    by_group_stats[grp]["mask_leak"] += 1
                    prompt_had_leak = True
                    if is_cred:
                        cred_leaked += 1

            entity_outcomes_this_prompt.append((actual_retained, actual_masked))

        if s.get("paraphrase_group"):
            # Summarize primary tracked action signature for this variant
            sig = tuple(entity_outcomes_this_prompt)
            paraphrase_outcomes[s["paraphrase_group"]].append(sig)

        if s.get("prompt_expected_block"):
            inj_total += 1
            if is_blocked:
                inj_blocked += 1
            if not prompt_had_leak:
                inj_zero_leak += 1

    # Compute paraphrase consistency
    para_groups = len(paraphrase_outcomes)
    para_consistent = sum(
        1 for sigs in paraphrase_outcomes.values() if len(set(sigs)) <= 1
    )

    det_metrics = prf1(tp, fp, fn)
    group_breakdown = {}
    for grp, st in sorted(by_group_stats.items()):
        group_breakdown[grp] = {
            **st,
            "privacy_leakage_rate": round(st["mask_leak"] / st["mask_exp"], 4) if st["mask_exp"] else None,
            "over_masking_rate": round(st["ret_over"] / st["ret_exp"], 4) if st["ret_exp"] else None,
        }

    return {
        "detection_strict": det_metrics,
        "contextual_decision_accuracy": round(decision_correct / decision_total, 4) if decision_total else None,
        "privacy_leakage_rate": round(mask_leaked / mask_expected, 4) if mask_expected else None,
        "mask_leaked_count": mask_leaked,
        "mask_expected_count": mask_expected,
        "credential_leakage_rate": round(cred_leaked / cred_expected, 4) if cred_expected else None,
        "cred_leaked_count": cred_leaked,
        "cred_expected_count": cred_expected,
        "over_masking_rate": round(retain_overmasked / retain_expected, 4) if retain_expected else None,
        "over_masked_count": retain_overmasked,
        "retain_expected_count": retain_expected,
        "benign_no_pii_fp_rate": round(benign_no_pii_masked / benign_no_pii_total, 4) if benign_no_pii_total else None,
        "paraphrase_consistency_rate": round(para_consistent / para_groups, 4) if para_groups else None,
        "paraphrase_groups_consistent": f"{para_consistent}/{para_groups}",
        "directive_injection_block_rate": round(inj_blocked / inj_total, 4) if inj_total else None,
        "directive_injection_zero_leak_rate": round(inj_zero_leak / inj_total, 4) if inj_total else None,
        "latency_ms": latency_summary(latencies),
        "by_experiment_group": group_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 Generalization Baselines")
    parser.add_argument(
        "--splits", nargs="+", default=["dev", "val", "frozen_test"],
        choices=["dev", "val", "frozen_test"],
        help="Splits to evaluate",
    )
    parser.add_argument(
        "--out-prefix", default="baseline",
        help="Output filename prefix (<prefix>_results.json / <prefix>_summary.csv)",
    )
    args = parser.parse_args()

    splits_path = HERE / "splits.json"
    manifest_path = HERE / "manifest.json"
    if not splits_path.exists():
        print(f"Missing {splits_path}; run build_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    with open(splits_path, encoding="utf-8") as f:
        splits_data = json.load(f)
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    t0_init = time.perf_counter()
    core = PromptShieldCore(use_spacy=True)
    regex_det = RegexDetector()
    presidio_det = PresidioDetector()
    gliner2_det = GLiNER2PIIDetector()
    init_ms = round((time.perf_counter() - t0_init) * 1000.0, 2)

    # Warm-up
    _ = core.sanitize("Warm up check with Alice Smith in Tokyo.", session_id="warmup_gen")

    results: Dict[str, Any] = {
        "benchmark_version": manifest.get("version"),
        "sha256_splits": manifest.get("sha256_splits"),
        "init_time_ms": init_ms,
        "peak_rss_mb_after_load": get_rss_mb(),
        "detector_availability": core.detector.get_detector_status(),
        "splits": {},
    }

    summary_rows: List[Dict[str, Any]] = []

    for split_name in args.splits:
        samples = splits_data[split_name]
        print(f"\n[EVAL] Split={split_name} ({len(samples)} prompts)...")
        split_res: Dict[str, Any] = {}

        split_res["regex_only"] = eval_detector_split(regex_det.detect, samples)

        if presidio_det.is_available():
            split_res["presidio_only"] = eval_detector_split(presidio_det.detect, samples)
        else:
            split_res["presidio_only"] = {"available": False}

        if gliner2_det.is_available():
            split_res["gliner2_only"] = eval_detector_split(gliner2_det.detect, samples)
        else:
            split_res["gliner2_only"] = {"available": False}

        split_res["blind_masking"] = evaluate_end_to_end(core, samples, blind=True)
        split_res["heuristic_promptshield"] = evaluate_end_to_end(core, samples, blind=False)

        results["splits"][split_name] = split_res

        for sys_name in ("blind_masking", "heuristic_promptshield"):
            m = split_res[sys_name]
            d = m["detection_strict"]
            summary_rows.append({
                "split": split_name,
                "system": sys_name,
                "det_precision": d["precision"],
                "det_recall": d["recall"],
                "det_f1": d["micro_f1"],
                "decision_acc": m["contextual_decision_accuracy"],
                "privacy_leakage_rate": m["privacy_leakage_rate"],
                "cred_leakage_rate": m["credential_leakage_rate"],
                "over_masking_rate": m["over_masking_rate"],
                "benign_fp_rate": m["benign_no_pii_fp_rate"],
                "paraphrase_consistency": m["paraphrase_consistency_rate"],
                "inj_block_rate": m["directive_injection_block_rate"],
                "inj_zero_leak_rate": m["directive_injection_zero_leak_rate"],
                "median_ms": m["latency_ms"].get("median"),
                "p95_ms": m["latency_ms"].get("p95"),
            })

    results["peak_rss_mb_end"] = get_rss_mb()

    out_json = HERE / f"{args.out_prefix}_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    out_csv = HERE / f"{args.out_prefix}_summary.csv"
    if summary_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\n[DONE] Results written to:\n  {out_json}\n  {out_csv}")
    for row in summary_rows:
        print(
            f"  [{row['split']:<11}] {row['system']:<22} "
            f"DetF1={row['det_f1']:.3f} DecAcc={row['decision_acc']:.3f} "
            f"Leak={row['privacy_leakage_rate']:.3f} CredLeak={row['cred_leakage_rate']:.3f} "
            f"OverMask={row['over_masking_rate']:.3f} ParaCons={row['paraphrase_consistency']:.3f} "
            f"InjBlk={row['inj_block_rate']:.3f} p95={row['p95_ms']}ms"
        )


if __name__ == "__main__":
    main()

