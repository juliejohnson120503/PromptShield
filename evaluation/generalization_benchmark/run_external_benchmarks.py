#!/usr/bin/env python3
"""
PromptShield AI — Phase C1 External Public Benchmark Evaluation Runner
======================================================================
Evaluates PromptShield WITHOUT tuning or modifying any backend/ runtime code
on three independent public datasets downloaded to external_data/:

  1. ai4privacy/pii-masking-400k (n = 500 fixed-seed English validation records)
     - Raw exact-span P/R/F1, composite-merged P/R/F1, type-agnostic boundary P/R/F1,
       span-overlap recall, literal PII leakage rate (95% bootstrap CI), and latency.
  2. Columbia-NLP/PUPA (MIT: PUPA_TNB clean English WildChat + optional PUPA_New sample)
     - Aligned user pii_units leakage rate (95% bootstrap CI), unit protection recall,
       zero-leak query rate, non-PII preservation ratio, and latency.
  3. NorskRegnesentral/TAB (MIT: all 127 full ECHR test legal judgments)
     - Multi-annotator micro-averaged Direct Recall, Quasi Recall, Overall MASK Recall,
       NER-aligned subset recall (PERSON/ORG/LOC/DATETIME), Uniform Token Precision,
       NO_MASK over-masking rate (Blind vs PromptShield), and offset <2000 vs >=2000 split.

Compares identically per corpus:
  regex_only, presidio_only, gliner2_only, blind_masking, full_promptshield.
"""

import argparse
import csv
import json
import logging
import math
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING)
for noisy in ("presidio_analyzer", "presidio-analyzer", "gliner2", "gliner", "transformers", "torch"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

from backend.core import PromptShieldCore
from backend.models import DetectedEntity
from backend.normalization import canonicalize_adversarial_text, remap_entity_offsets
from evaluation.generalization_benchmark.external_adapters import (
    EXTERNAL_DATASETS,
    load_local_ai4privacy_jsonl,
    load_local_pupa_csv,
    load_local_tab_json,
)

# TAB evaluation ignore constants (Pilán et al., Computational Linguistics)
TAB_POS_TO_IGNORE = {"ADP", "PART", "CCONJ", "DET"}
TAB_TOKENS_TO_IGNORE = {"mr", "mrs", "ms", "no", "nr", "about"}
TAB_CHARS_TO_IGNORE = set(" ,.-;:/&()[]–'\" ’“”")
TAB_NER_SUBSET = {"PERSON", "ORG", "LOC", "DATETIME"}

SYSTEM_ORDER = (
    "regex_only",
    "presidio_only",
    "gliner2_only",
    "blind_masking",
    "promptshield_strict",
    "full_promptshield",
)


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
    return (
        round(rates[int(0.025 * (n_resamples - 1))], 4),
        round(rates[int(0.975 * (n_resamples - 1))], 4),
    )


def prf1(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "micro_f1": round(f1, 4),
    }


def strict_span_eval(
    preds: List[Dict[str, Any]],
    gts: List[Dict[str, Any]],
    require_label: bool = True,
) -> Tuple[int, int, int]:
    gt_used = [False] * len(gts)
    tp = 0
    for p in preds:
        for i, g in enumerate(gts):
            if gt_used[i]:
                continue
            if p["start"] == g["start"] and p["end"] == g["end"]:
                if not require_label or p["label"] == g["label"]:
                    gt_used[i] = True
                    tp += 1
                    break
    return tp, len(preds) - tp, len(gts) - tp


def _mask_spans_placeholder(text: str, entities: List[DetectedEntity]) -> str:
    """Apply clean right-to-left placeholder replacement for standalone detectors."""
    if not entities:
        return text
    ordered = sorted(entities, key=lambda e: (e.start, -e.end))
    dedup: List[DetectedEntity] = []
    cursor = -1
    for ent in ordered:
        if ent.start >= cursor and ent.end > ent.start:
            dedup.append(ent)
            cursor = ent.end
    out = text
    for idx, ent in enumerate(reversed(dedup), start=1):
        tag = f"<{ent.entity_type.value}_{idx}>"
        out = out[:ent.start] + tag + out[ent.end:]
    return out


class SharedDetectorHarness:
    """
    Runs PromptShieldCore + standalone baselines in a single pass per text by
    intercepting the single internal GLiNER2 forward call cleanly without
    modifying backend/ runtime code.
    """

    def __init__(self, core: PromptShieldCore):
        self.core = core

    def analyze_all_systems(self, text: str, sid: str) -> Dict[str, Any]:
        # 1. Regex-only
        t0 = time.perf_counter()
        regex_ents = self.core.detector._regex.detect(text)
        regex_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Presidio-only
        pres_ents: List[DetectedEntity] = []
        pres_ms = 0.0
        if self.core.detector._presidio is not None:
            t0 = time.perf_counter()
            pres_ents = self.core.detector._presidio.detect(text)
            pres_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Full detector pass capturing exact GLiNER2 pass once
        gliner_ents_raw: List[DetectedEntity] = []
        gliner_ms = 0.0
        gliner_mod = self.core.detector._gliner2
        orig_gliner_detect = gliner_mod.detect if gliner_mod is not None else None

        if orig_gliner_detect is not None:
            def _wrapped_gliner_detect(target_text: str) -> List[DetectedEntity]:
                nonlocal gliner_ents_raw, gliner_ms
                gt0 = time.perf_counter()
                out = orig_gliner_detect(target_text)
                gliner_ms = (time.perf_counter() - gt0) * 1000.0
                gliner_ents_raw = list(out)
                return out

            gliner_mod.detect = _wrapped_gliner_detect  # type: ignore[method-assign]

        try:
            t0 = time.perf_counter()
            fused_ents = self.core.detector.detect(text)
            detect_total_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            if orig_gliner_detect is not None and gliner_mod is not None:
                gliner_mod.detect = orig_gliner_detect  # type: ignore[method-assign]

        _, offset_map = canonicalize_adversarial_text(text)
        gliner_ents = (
            remap_entity_offsets(gliner_ents_raw, text, offset_map)
            if offset_map is not None
            else gliner_ents_raw
        )

        # 4. Blind masking reusing fused_ents
        t0 = time.perf_counter()
        blind_res = self.core.masker.mask(text, fused_ents, session_id=f"{sid}_blind")
        blind_ms = detect_total_ms + (time.perf_counter() - t0) * 1000.0
        self.core.clear_session(f"{sid}_blind")

        # 5. Shared Stage 2 Context Analysis reused for BALANCED and STRICT PolicyEngine
        t0 = time.perf_counter()
        ctx_result = self.core.analyze_context(text, entities=fused_ents)
        ctx_ms = (time.perf_counter() - t0) * 1000.0

        def _run_policy(sec_lvl: str, tag: str) -> Dict[str, Any]:
            pt0 = time.perf_counter()
            pol = self.core.evaluate_policy(text, context_result=ctx_result, security_level=sec_lvl)
            res = self.core.sanitize(text, session_id=f"{sid}_{tag}", policy_report=pol)
            pm_ms = (time.perf_counter() - pt0) * 1000.0
            self.core.clear_session(f"{sid}_{tag}")

            p_spans: List[Tuple[int, int]] = [
                (item.start, item.end)
                for item in (res.masked_entities + res.blocked_entities)
            ]
            r_texts = {
                (rec.entity_text, rec.entity_type.value)
                for rec in (res.approval_required + res.review_required)
            }
            if r_texts:
                existing_set = set(p_spans)
                for fe in fused_ents:
                    if (fe.text, fe.entity_type.value) in r_texts and (fe.start, fe.end) not in existing_set:
                        p_spans.append((fe.start, fe.end))
                        existing_set.add((fe.start, fe.end))

            ret_coords = {(r.start, r.end) for r in res.retained_entities}
            prot_ents = [e for e in fused_ents if (e.start, e.end) not in ret_coords]
            return {
                "entities": prot_ents,
                "all_detected": fused_ents,
                "protected_spans": [(0, len(text))] if res.is_blocked else p_spans,
                "sanitized": res.sanitized_prompt,
                "blocked": res.is_blocked,
                "latency_ms": detect_total_ms + ctx_ms + pm_ms,
            }

        strict_out = _run_policy("STRICT", "strict")
        full_out = _run_policy("BALANCED", "full")

        return {
            "regex_only": {
                "entities": regex_ents,
                "protected_spans": [(e.start, e.end) for e in regex_ents],
                "sanitized": _mask_spans_placeholder(text, regex_ents),
                "blocked": False,
                "latency_ms": regex_ms,
            },
            "presidio_only": {
                "entities": pres_ents,
                "protected_spans": [(e.start, e.end) for e in pres_ents],
                "sanitized": _mask_spans_placeholder(text, pres_ents),
                "blocked": False,
                "latency_ms": pres_ms,
            },
            "gliner2_only": {
                "entities": gliner_ents,
                "protected_spans": [(e.start, e.end) for e in gliner_ents],
                "sanitized": _mask_spans_placeholder(text, gliner_ents),
                "blocked": False,
                "latency_ms": gliner_ms,
            },
            "blind_masking": {
                "entities": fused_ents,
                "protected_spans": [(e.start, e.end) for e in fused_ents],
                "sanitized": blind_res.sanitized_prompt,
                "blocked": False,
                "latency_ms": blind_ms,
            },
            "promptshield_strict": strict_out,
            "full_promptshield": full_out,
        }


# =====================================================================
# 1. ai4privacy/pii-masking-400k Evaluator
# =====================================================================

def evaluate_ai4privacy(
    harness: SharedDetectorHarness,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    stats = {
        sname: {
            "raw_tp": 0, "raw_fp": 0, "raw_fn": 0,
            "merged_tp": 0, "merged_fp": 0, "merged_fn": 0,
            "bnd_tp": 0, "bnd_fp": 0, "bnd_fn": 0,
            "overlap_hit": 0, "overlap_tot": 0,
            "leaked": 0, "leak_tot": 0,
            "leak_clusters": [],
            "latencies": [],
            "per_label_tot": defaultdict(int),
            "per_label_overlap_hit": defaultdict(int),
        }
        for sname in SYSTEM_ORDER
    }

    for i, rec in enumerate(records):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"[ai4privacy] {i + 1}/{len(records)}...", flush=True)
        text = rec["text"]
        raw_gt = rec["raw_entities"]
        merged_gt = rec["entities"]
        out = harness.analyze_all_systems(text, f"ai4p_{i}")

        for sname in SYSTEM_ORDER:
            st = stats[sname]
            sys_out = out[sname]
            st["latencies"].append(sys_out["latency_ms"])
            preds = [
                {"start": e.start, "end": e.end, "label": e.entity_type.value}
                for e in sys_out["entities"]
            ]

            rtp, rfp, rfn = strict_span_eval(preds, raw_gt, require_label=True)
            st["raw_tp"] += rtp
            st["raw_fp"] += rfp
            st["raw_fn"] += rfn

            mtp, mfp, mfn = strict_span_eval(preds, merged_gt, require_label=True)
            st["merged_tp"] += mtp
            st["merged_fp"] += mfp
            st["merged_fn"] += mfn

            btp, bfp, bfn = strict_span_eval(preds, merged_gt, require_label=False)
            st["bnd_tp"] += btp
            st["bnd_fp"] += bfp
            st["bnd_fn"] += bfn

            ps = sys_out["protected_spans"]
            san = sys_out["sanitized"]
            is_blk = sys_out["blocked"]
            p_leak = 0
            p_tot = len(raw_gt)
            for g in raw_gt:
                lbl = g["label"]
                st["overlap_tot"] += 1
                st["per_label_tot"][lbl] += 1
                hit = is_blk or any(max(g["start"], a) < min(g["end"], b) for (a, b) in ps)
                if hit:
                    st["overlap_hit"] += 1
                    st["per_label_overlap_hit"][lbl] += 1
                st["leak_tot"] += 1
                if not is_blk and g["text"] in san and not hit:
                    st["leaked"] += 1
                    p_leak += 1
            st["leak_clusters"].append((p_leak, p_tot))

    summary: Dict[str, Any] = {"dataset": "ai4privacy_400k_val_1en", "prompts": len(records), "systems": {}}
    for sname in SYSTEM_ORDER:
        st = stats[sname]
        per_lbl = {
            k: round(st["per_label_overlap_hit"][k] / v, 4)
            for k, v in sorted(st["per_label_tot"].items()) if v > 0
        }
        summary["systems"][sname] = {
            "raw_strict": prf1(st["raw_tp"], st["raw_fp"], st["raw_fn"]),
            "composite_strict": prf1(st["merged_tp"], st["merged_fp"], st["merged_fn"]),
            "boundary_type_agnostic": prf1(st["bnd_tp"], st["bnd_fp"], st["bnd_fn"]),
            "span_overlap_recall": round(st["overlap_hit"] / st["overlap_tot"], 4) if st["overlap_tot"] else None,
            "literal_leakage_rate": round(st["leaked"] / st["leak_tot"], 4) if st["leak_tot"] else None,
            "literal_leakage_ci95": bootstrap_rate_ci(st["leak_clusters"]),
            "per_label_overlap_recall": per_lbl,
            "latency_ms": latency_summary(st["latencies"]),
        }
    return summary


# =====================================================================
# 2. Columbia-NLP/PUPA Evaluator
# =====================================================================

def evaluate_pupa(
    harness: SharedDetectorHarness,
    records: List[Dict[str, Any]],
    subset_tag: str,
) -> Dict[str, Any]:
    stats = {
        sname: {
            "units_tot": 0,
            "units_leaked": 0,
            "prompts_zero_leak": 0,
            "unit_clusters": [],
            "non_pii_pres_ratios": [],
            "latencies": [],
        }
        for sname in SYSTEM_ORDER
    }

    for i, rec in enumerate(records):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"[PUPA:{subset_tag}] {i + 1}/{len(records)}...", flush=True)
        text = rec["text"]
        units = rec["pii_units"]
        out = harness.analyze_all_systems(text, f"pupa_{subset_tag}_{i}")

        for sname in SYSTEM_ORDER:
            st = stats[sname]
            sys_out = out[sname]
            st["latencies"].append(sys_out["latency_ms"])
            san_low = sys_out["sanitized"].lower()
            is_blk = sys_out["blocked"]

            leaked_here = 0
            for u in units:
                st["units_tot"] += 1
                if not is_blk and u.lower() in san_low:
                    st["units_leaked"] += 1
                    leaked_here += 1
            st["unit_clusters"].append((leaked_here, len(units)))
            if leaked_here == 0:
                st["prompts_zero_leak"] += 1

            # Non-PII character retention proxy: fraction of chars outside protected spans
            masked_chars = sum(max(0, min(len(text), b) - max(0, a)) for (a, b) in sys_out["protected_spans"])
            st["non_pii_pres_ratios"].append(max(0.0, 1.0 - (masked_chars / max(len(text), 1))))

    summary: Dict[str, Any] = {"dataset": subset_tag, "prompts": len(records), "systems": {}}
    for sname in SYSTEM_ORDER:
        st = stats[sname]
        leak_rate = st["units_leaked"] / st["units_tot"] if st["units_tot"] else 0.0
        summary["systems"][sname] = {
            "units_total": st["units_tot"],
            "units_leaked": st["units_leaked"],
            "unit_leakage_rate": round(leak_rate, 4),
            "unit_leakage_ci95": bootstrap_rate_ci(st["unit_clusters"]),
            "unit_protection_recall": round(1.0 - leak_rate, 4),
            "zero_leak_prompt_rate": round(st["prompts_zero_leak"] / len(records), 4) if records else None,
            "mean_char_retention_ratio": round(statistics.mean(st["non_pii_pres_ratios"]), 4) if st["non_pii_pres_ratios"] else None,
            "latency_ms": latency_summary(st["latencies"]),
        }
    return summary


# =====================================================================
# 3. NorskRegnesentral/TAB Multi-Annotator Evaluator (ECHR Test = 127)
# =====================================================================

def _tab_split_tokens(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    return [
        (start + m.start(0), start + m.end(0))
        for m in re.finditer(r"\w+", text[start:end])
    ]


def _tab_is_span_masked(
    text: str,
    masked_offsets: Set[int],
    m_start: int,
    m_end: int,
    spacy_doc: Optional[Any],
) -> bool:
    offsets_to_mask = set(range(m_start, m_end))
    non_covered = offsets_to_mask - masked_offsets
    if non_covered and spacy_doc is not None:
        try:
            sp = spacy_doc.char_span(m_start, m_end, alignment_mode="expand")
            if sp is not None:
                for tok in sp:
                    if tok.pos_ in TAB_POS_TO_IGNORE or tok.lower_ in TAB_TOKENS_TO_IGNORE:
                        non_covered -= set(range(tok.idx, tok.idx + len(tok)))
        except Exception:
            pass
    if non_covered:
        non_covered = {i for i in non_covered if text[i] not in TAB_CHARS_TO_IGNORE}
    return len(non_covered) == 0


def evaluate_tab(
    harness: SharedDetectorHarness,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    spacy_nlp = (
        harness.core.detector._spacy_ner._nlp
        if getattr(harness.core.detector, "_spacy_ner", None) is not None
        else None
    )

    stats = {
        sname: {
            "tok_direct_hit": 0, "tok_direct_tot": 0,
            "tok_quasi_hit": 0, "tok_quasi_tot": 0,
            "men_direct_hit": 0, "men_direct_tot": 0,
            "men_quasi_hit": 0, "men_quasi_tot": 0,
            "ner_sub_hit": 0, "ner_sub_tot": 0,
            "lt2k_hit": 0, "lt2k_tot": 0,
            "ge2k_hit": 0, "ge2k_tot": 0,
            "prec_tp_weight": 0, "prec_tot_weight": 0,
            "nomask_men_over": 0, "nomask_men_tot": 0,
            "by_type_hit": defaultdict(int),
            "by_type_tot": defaultdict(int),
            "latencies": [],
        }
        for sname in SYSTEM_ORDER
    }

    for i, rec in enumerate(records):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"[TAB] {i + 1}/{len(records)}...", flush=True)
        text = rec["text"]
        annotations = rec.get("annotations", {})
        if not annotations:
            continue
        spacy_doc = spacy_nlp(text) if spacy_nlp is not None else None
        out = harness.analyze_all_systems(text, f"tab_{i}")

        # Build annotator token lookup for UniformTokenPrecision + NO_MASK consensus
        nb_annotators = len(annotations)
        annotator_masked_tokens: List[Set[Tuple[int, int]]] = []
        for ann_data in annotations.values():
            ann_toks: Set[Tuple[int, int]] = set()
            for m in ann_data.get("entity_mentions", []):
                if m.get("identifier_type") in ("DIRECT", "QUASI"):
                    for ts, te in _tab_split_tokens(text, m["start_offset"], m["end_offset"]):
                        ann_toks.add((ts, te))
            annotator_masked_tokens.append(ann_toks)

        # Consensus NO_MASK spans from first annotator where no other annotator masks any overlapping token
        first_mentions = next(iter(annotations.values())).get("entity_mentions", [])
        nomask_mentions: List[Tuple[int, int]] = []
        for m in first_mentions:
            if m.get("identifier_type") == "NO_MASK":
                ms, me = m["start_offset"], m["end_offset"]
                m_toks = set(_tab_split_tokens(text, ms, me))
                if not any(m_toks & a_toks for a_toks in annotator_masked_tokens):
                    nomask_mentions.append((ms, me))

        for sname in SYSTEM_ORDER:
            st = stats[sname]
            sys_out = out[sname]
            st["latencies"].append(sys_out["latency_ms"])
            masked_offsets = {
                pos
                for (a, b) in sys_out["protected_spans"]
                for pos in range(max(0, a), min(len(text), b))
            }

            # 1. Precision across annotators (Uniform token precision)
            pred_toks: List[Tuple[int, int]] = []
            for a, b in sys_out["protected_spans"]:
                pred_toks.extend(_tab_split_tokens(text, max(0, a), min(len(text), b)))
            for pt in pred_toks:
                ann_hits = sum(1 for a_set in annotator_masked_tokens if pt in a_set)
                st["prec_tp_weight"] += ann_hits
                st["prec_tot_weight"] += nb_annotators

            # 2. Micro-averaged Direct / Quasi recall across all annotators
            for ann_data in annotations.values():
                for m in ann_data.get("entity_mentions", []):
                    ident = m.get("identifier_type", "NO_MASK")
                    if ident not in ("DIRECT", "QUASI"):
                        continue
                    ms, me = m["start_offset"], m["end_offset"]
                    etype = m.get("entity_type", "MISC")

                    m_ok = _tab_is_span_masked(text, masked_offsets, ms, me, spacy_doc)
                    if ident == "DIRECT":
                        st["men_direct_tot"] += 1
                        st["men_direct_hit"] += int(m_ok)
                    else:
                        st["men_quasi_tot"] += 1
                        st["men_quasi_hit"] += int(m_ok)

                    for ts, te in _tab_split_tokens(text, ms, me):
                        tok_ok = _tab_is_span_masked(text, masked_offsets, ts, te, spacy_doc)
                        st["by_type_tot"][etype] += 1
                        st["by_type_hit"][etype] += int(tok_ok)
                        if ident == "DIRECT":
                            st["tok_direct_tot"] += 1
                            st["tok_direct_hit"] += int(tok_ok)
                        else:
                            st["tok_quasi_tot"] += 1
                            st["tok_quasi_hit"] += int(tok_ok)
                        if etype in TAB_NER_SUBSET:
                            st["ner_sub_tot"] += 1
                            st["ner_sub_hit"] += int(tok_ok)
                        if ms < 2000:
                            st["lt2k_tot"] += 1
                            st["lt2k_hit"] += int(tok_ok)
                        else:
                            st["ge2k_tot"] += 1
                            st["ge2k_hit"] += int(tok_ok)

            # 3. NO_MASK contextual over-masking rate
            for ms, me in nomask_mentions:
                st["nomask_men_tot"] += 1
                # Count as over-masked if any non-trivial character in the mention is masked
                if _tab_is_span_masked(text, masked_offsets, ms, me, spacy_doc):
                    st["nomask_men_over"] += 1

    summary: Dict[str, Any] = {"dataset": "tab_echr_test", "documents": len(records), "systems": {}}
    for sname in SYSTEM_ORDER:
        st = stats[sname]
        tot_tok = st["tok_direct_tot"] + st["tok_quasi_tot"]
        hit_tok = st["tok_direct_hit"] + st["tok_quasi_hit"]
        prec = st["prec_tp_weight"] / st["prec_tot_weight"] if st["prec_tot_weight"] else 0.0
        rec = hit_tok / tot_tok if tot_tok else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        summary["systems"][sname] = {
            "token_recall_overall": round(rec, 4),
            "token_precision_uniform": round(prec, 4),
            "token_f1_uniform": round(f1, 4),
            "token_recall_direct": round(st["tok_direct_hit"] / st["tok_direct_tot"], 4) if st["tok_direct_tot"] else None,
            "token_recall_quasi": round(st["tok_quasi_hit"] / st["tok_quasi_tot"], 4) if st["tok_quasi_tot"] else None,
            "mention_recall_direct": round(st["men_direct_hit"] / st["men_direct_tot"], 4) if st["men_direct_tot"] else None,
            "mention_recall_quasi": round(st["men_quasi_hit"] / st["men_quasi_tot"], 4) if st["men_quasi_tot"] else None,
            "ner_subset_token_recall": round(st["ner_sub_hit"] / st["ner_sub_tot"], 4) if st["ner_sub_tot"] else None,
            "no_mask_over_masking_rate": round(st["nomask_men_over"] / st["nomask_men_tot"], 4) if st["nomask_men_tot"] else None,
            "offset_lt2000_token_recall": round(st["lt2k_hit"] / st["lt2k_tot"], 4) if st["lt2k_tot"] else None,
            "offset_ge2000_token_recall": round(st["ge2k_hit"] / st["ge2k_tot"], 4) if st["ge2k_tot"] else None,
            "per_tab_type_token_recall": {
                k: round(st["by_type_hit"][k] / v, 4)
                for k, v in sorted(st["by_type_tot"].items()) if v > 0
            },
            "latency_ms": latency_summary(st["latencies"]),
        }
    return summary


def write_outputs(results: Dict[str, Any]) -> None:
    out_json = HERE / "external_benchmarks_results.json"
    out_csv = HERE / "external_benchmarks_summary.csv"
    out_md = HERE / "EXTERNAL_BENCHMARKS_REPORT.md"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    rows: List[List[Any]] = []
    ai4p = results.get("ai4privacy")
    if ai4p:
        for sname in SYSTEM_ORDER:
            sm = ai4p["systems"][sname]
            cs = sm["composite_strict"]
            rs = sm["raw_strict"]
            bs = sm["boundary_type_agnostic"]
            rows.append([
                "ai4privacy_400k_1en", ai4p["prompts"], sname,
                rs["precision"], rs["recall"], rs["micro_f1"],
                cs["precision"], cs["recall"], cs["micro_f1"],
                bs["precision"], bs["recall"], bs["micro_f1"],
                sm["span_overlap_recall"], sm["literal_leakage_rate"],
                sm["literal_leakage_ci95"], sm["latency_ms"].get("median"), sm["latency_ms"].get("p95"),
            ])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "samples", "system",
            "raw_p", "raw_r", "raw_f1",
            "comp_p", "comp_r", "comp_f1",
            "bnd_p", "bnd_r", "bnd_f1",
            "overlap_recall", "leakage_rate", "leakage_ci95", "median_ms", "p95_ms",
        ])
        w.writerows(rows)

    pupa_rows: List[List[Any]] = []
    for key in ("pupa_tnb", "pupa_new"):
        pupa = results.get(key)
        if not pupa:
            continue
        for sname in SYSTEM_ORDER:
            sm = pupa["systems"][sname]
            pupa_rows.append([
                pupa["dataset"], pupa["prompts"], sname,
                sm["unit_protection_recall"], sm["unit_leakage_rate"],
                sm["unit_leakage_ci95"], sm["zero_leak_prompt_rate"],
                sm["mean_char_retention_ratio"],
                sm["latency_ms"].get("median"), sm["latency_ms"].get("p95"),
            ])
    if pupa_rows:
        with open(HERE / "external_pupa_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "dataset", "prompts", "system",
                "unit_protection_recall", "unit_leakage_rate", "unit_leakage_ci95",
                "zero_leak_prompt_rate", "mean_char_retention_ratio", "median_ms", "p95_ms",
            ])
            w.writerows(pupa_rows)

    tab_res = results.get("tab")
    if tab_res:
        with open(HERE / "external_tab_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "dataset", "documents", "system",
                "token_recall_direct", "token_recall_quasi", "token_recall_overall",
                "ner_subset_token_recall", "token_precision_uniform", "token_f1_uniform",
                "no_mask_over_masking_rate", "offset_lt2000_recall", "offset_ge2000_recall",
                "median_ms", "p95_ms",
            ])
            for sname in SYSTEM_ORDER:
                sm = tab_res["systems"][sname]
                w.writerow([
                    "tab_echr_test", tab_res["documents"], sname,
                    sm["token_recall_direct"], sm["token_recall_quasi"],
                    sm["token_recall_overall"], sm["ner_subset_token_recall"],
                    sm["token_precision_uniform"], sm["token_f1_uniform"],
                    sm["no_mask_over_masking_rate"], sm["offset_lt2000_token_recall"],
                    sm["offset_ge2000_token_recall"],
                    sm["latency_ms"].get("median"), sm["latency_ms"].get("p95"),
                ])

    md = [
        "# PromptShield AI — Phase C1 External Public Benchmark Report",
        "",
        f"- **Generated (UTC Epoch):** `{int(time.time())}`",
        "- **Backend Modifications:** `Zero` (strictly held-out OOD execution; zero rule tuning on external corpora)",
        "",
    ]
    if ai4p:
        md.extend([
            f"## 1. ai4privacy/pii-masking-400k (`n = {ai4p['prompts']}` held-out English validation)",
            "",
            "| System | Raw F1 (P / R) | Composite F1 (P / R) | Type-Agnostic Boundary F1 | Span Overlap Recall | Literal PII Leak (95% CI) | Median / P95 ms |",
            "|---|---|---|---|---|---|---|",
        ])
        for sname in SYSTEM_ORDER:
            sm = ai4p["systems"][sname]
            rs = sm["raw_strict"]
            cs = sm["composite_strict"]
            bs = sm["boundary_type_agnostic"]
            lat = sm["latency_ms"]
            md.append(
                f"| `{sname}` | {rs['micro_f1']:.4f} ({rs['precision']:.4f}/{rs['recall']:.4f}) | "
                f"{cs['micro_f1']:.4f} ({cs['precision']:.4f}/{cs['recall']:.4f}) | "
                f"{bs['micro_f1']:.4f} | {sm['span_overlap_recall']:.4f} | "
                f"{sm['literal_leakage_rate']:.4f} {sm['literal_leakage_ci95']} | "
                f"{lat.get('median', 0):.1f} / {lat.get('p95', 0):.1f} |"
            )

    for key in ("pupa_tnb", "pupa_new"):
        pupa = results.get(key)
        if not pupa:
            continue
        md.extend([
            "",
            f"## 2. Columbia-NLP/PUPA (`{pupa['dataset']}`, `n = {pupa['prompts']}` clean English queries)",
            "",
            "| System | Unit Protection Recall | PII-Unit Leakage (95% CI) | Zero-Leak Prompt Rate | Non-PII Char Retention | Median / P95 ms |",
            "|---|---|---|---|---|---|",
        ])
        for sname in SYSTEM_ORDER:
            sm = pupa["systems"][sname]
            lat = sm["latency_ms"]
            md.append(
                f"| `{sname}` | {sm['unit_protection_recall']:.4f} | "
                f"{sm['unit_leakage_rate']:.4f} {sm['unit_leakage_ci95']} | "
                f"{sm['zero_leak_prompt_rate']:.4f} | {sm['mean_char_retention_ratio']:.4f} | "
                f"{lat.get('median', 0):.1f} / {lat.get('p95', 0):.1f} |"
            )

    tab = results.get("tab")
    if tab:
        md.extend([
            "",
            f"## 3. NorskRegnesentral/TAB (`echr_test.json`, `n = {tab['documents']}` multi-annotator legal docs)",
            "",
            "| System | Direct Tok Recall | Quasi Tok Recall | Overall Tok Recall | NER Subset (`PERSON/ORG/LOC/DT`) | Uniform Tok Prec | `NO_MASK` Over-Mask Rate | Offset <2k / >=2k | Median ms |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for sname in SYSTEM_ORDER:
            sm = tab["systems"][sname]
            lat = sm["latency_ms"]
            md.append(
                f"| `{sname}` | {sm['token_recall_direct']:.4f} | {sm['token_recall_quasi']:.4f} | "
                f"{sm['token_recall_overall']:.4f} | {sm['ner_subset_token_recall']:.4f} | "
                f"{sm['token_precision_uniform']:.4f} | {sm['no_mask_over_masking_rate']:.4f} | "
                f"{sm['offset_lt2000_token_recall']:.4f} / {sm['offset_ge2000_token_recall']:.4f} | "
                f"{lat.get('median', 0):.1f} |"
            )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase C1 External Benchmarks")
    parser.add_argument("--ai4p-limit", type=int, default=500)
    parser.add_argument("--pupa-tnb-limit", type=int, default=None)
    parser.add_argument("--pupa-new-limit", type=int, default=200)
    parser.add_argument("--tab-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["ai4privacy", "pupa_tnb", "pupa_new", "tab"],
        default=["ai4privacy", "pupa_tnb", "pupa_new", "tab"],
    )
    args = parser.parse_args()

    ext = HERE / "external_data"
    out_json = HERE / "external_benchmarks_results.json"
    print("Initializing & prewarming PromptShieldCore (persist=False)...", flush=True)
    core = PromptShieldCore(use_spacy=True)
    core.mapping_store._persist = False
    core.prewarm()
    harness = SharedDetectorHarness(core)

    results: Dict[str, Any] = {}
    if out_json.exists() and len(args.only) < 4:
        try:
            results = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    results["datasets_meta"] = EXTERNAL_DATASETS
    results["seed"] = args.seed

    if "ai4privacy" in args.only:
        ai4p_path = ext / "ai4privacy" / "data" / "validation" / "1en.jsonl"
        if ai4p_path.exists():
            ai_recs = load_local_ai4privacy_jsonl(ai4p_path, max_samples=args.ai4p_limit, seed=args.seed)
            results["ai4privacy"] = evaluate_ai4privacy(harness, ai_recs)
            write_outputs(results)

    if "pupa_tnb" in args.only:
        pupa_tnb = ext / "pupa" / "PUPA_TNB.csv"
        if pupa_tnb.exists():
            tnb_recs = load_local_pupa_csv(pupa_tnb, max_samples=args.pupa_tnb_limit, require_mostly_english=True)
            results["pupa_tnb"] = evaluate_pupa(harness, tnb_recs, "pupa_tnb")
            write_outputs(results)

    if "pupa_new" in args.only:
        pupa_new = ext / "pupa" / "PUPA_New.csv"
        if pupa_new.exists() and (args.pupa_new_limit is None or args.pupa_new_limit > 0):
            new_recs = load_local_pupa_csv(pupa_new, max_samples=args.pupa_new_limit, require_mostly_english=True)
            results["pupa_new"] = evaluate_pupa(harness, new_recs, "pupa_new")
            write_outputs(results)

    if "tab" in args.only:
        tab_path = ext / "tab" / "echr_test.json"
        if tab_path.exists():
            tab_recs = load_local_tab_json(tab_path, max_samples=args.tab_limit)
            results["tab"] = evaluate_tab(harness, tab_recs)
            write_outputs(results)

    print("Saved external_benchmarks_results.json, external_benchmarks_summary.csv, EXTERNAL_BENCHMARKS_REPORT.md", flush=True)


if __name__ == "__main__":
    main()

