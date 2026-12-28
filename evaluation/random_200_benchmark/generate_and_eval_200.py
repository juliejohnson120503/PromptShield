#!/usr/bin/env python3
"""
PromptShield AI — Independent 200-Random-Prompt Preliminary Evaluator
======================================================================
Generates 200 brand-new, seed-reproducible randomized prompts (mix of noisy/varied
PII prompts and tricky clean no-PII distractor prompts) with programmatic
zero-overlap checks against ground_truth.json (600) and splits.json (130),
then evaluates the unmodified PromptShield pipeline on:
  - Entity-level strict TP, FP, FN, Precision, Recall, Micro-F1, Macro-F1
  - Prompt-level binary PII detection: TP, TN, FP, FN, Accuracy, Specificity, Precision, Recall, F1
  - End-to-end masking privacy leakage, credential leakage, and CPU latency
"""

import csv
import json
import logging
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING)
for noisy in ("presidio_analyzer", "gliner2", "gliner", "transformers", "torch"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

from backend.core import PromptShieldCore

SPAN_RE = re.compile(r"\{\{([A-Z0-9_]+):(.*?)\}\}", re.DOTALL)

# Fresh entity pools completely disjoint from ground_truth.json & splits.json
FIRST_NAMES = [
    "Miriam", "Tarek", "Sana", "Declan", "Yuki", "Rafael", "Hana", "Bram",
    "Noor", "Ewan", "Paloma", "Idris", "Astrid", "Kieran", "Mina", "Gael",
    "Farah", "Lukas", "Zara", "Oskar", "Nadia", "Teo", "Selma", "Arlo",
]
LAST_NAMES = [
    "Halvorsen", "Barakat", "Choudhary", "McAllister", "Morimoto", "Delgado",
    "Nystrom", "VanDerBerg", "Mansouri", "MacLeod", "Benitez", "Danesh",
    "Strand", "Gallagher", "Petrova", "Leclerc", "Haddad", "Richter",
]
ORG_ADJS = [
    "Redwood", "Granite", "Monarch", "Harborview", "Ironclad", "Meadowbrook",
    "Solstice", "Stonebridge", "Clearwater", "Suncrest", "Boreal", "Windward",
]
ORG_NOUNS = [
    "Semiconductor", "Diagnostics", "Maritime", "Telemetry", "Therapeutics",
    "Precision", "Freight", "Microsystems", "Packaging", "Agritech",
]
ORG_SUFFIXES = ["Inc.", "LLC", "GmbH", "Partners", "Corp.", "Ltd."]
CITIES = [
    ("Bergen", "Norway"), ("Oaxaca", "Mexico"), ("Sapporo", "Japan"),
    ("Ghent", "Belgium"), ("Dunedin", "New Zealand"), ("Bilbao", "Spain"),
    ("Tampere", "Finland"), ("Graz", "Austria"), ("Fukuoka", "Japan"),
    ("Coimbra", "Portugal"), ("Bologna", "Italy"), ("Aarhus", "Denmark"),
]
STREETS = [
    "782 Cedarhurst Road", "1940 Willowbrook Ave", "315 Sycamore Court",
    "604 Alderwood Parkway", "928 Chestnut Terrace", "441 Birchcrest Way",
]
POSTAL_CODES = ["97401", "80205", "53211", "02139", "78702", "98109"]
STATES = ["OR", "CO", "WI", "MA", "TX", "WA"]
DOMAINS = ["redwood-semi.example", "monarch-med.example", "boreal-freight.example", "solstice-lab.example"]

# Luhn-valid synthetic PAN generator (Visa test prefix 4539)
def make_luhn_card(rng: random.Random) -> str:
    digits = [4, 5, 3, 9] + [rng.randint(0, 9) for _ in range(11)]
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            v = d * 2
            total += v - 9 if v > 9 else v
        else:
            total += d
    check = (10 - (total % 10)) % 10
    full = "".join(str(d) for d in digits + [check])
    return f"{full[:4]}-{full[4:8]}-{full[8:12]}-{full[12:]}"


def parse_spans(annotated: str) -> Tuple[str, List[Dict[str, Any]]]:
    parts: List[str] = []
    ents: List[Dict[str, Any]] = []
    cur = 0
    plen = 0
    for m in SPAN_RE.finditer(annotated):
        pref = annotated[cur:m.start()]
        parts.append(pref)
        plen += len(pref)
        lbl, lit = m.group(1), m.group(2)
        s = plen
        parts.append(lit)
        plen += len(lit)
        e = plen
        ents.append({"label": lbl, "text": lit, "start": s, "end": e})
        cur = m.end()
    parts.append(annotated[cur:])
    text = "".join(parts)
    for ent in ents:
        assert text[ent["start"]:ent["end"]] == ent["text"]
    return text, ents


def build_random_200(existing_texts: set, existing_entities: set, seed: int = 20261217) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    used_texts: set = set(existing_texts)
    used_names: set = set()

    def fresh_person() -> Tuple[str, str, str]:
        for _ in range(200):
            fn = rng.choice(FIRST_NAMES)
            ln = rng.choice(LAST_NAMES)
            full = f"{fn} {ln}"
            if full.lower() not in existing_entities and full not in used_names:
                used_names.add(full)
                return fn, ln, full
        raise RuntimeError("Exhausted unique person names")

    def fresh_org() -> str:
        for _ in range(200):
            name = f"{rng.choice(ORG_ADJS)} {rng.choice(ORG_NOUNS)} {rng.choice(ORG_SUFFIXES)}"
            if name.lower() not in existing_entities:
                return name
        raise RuntimeError("Exhausted unique org names")

    # Helper generators for rich variety
    def rand_token(prefix: str, length: int = 28) -> str:
        alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        return prefix + "".join(rng.choice(alpha) for _ in range(length))

    def rand_ip() -> str:
        return f"198.51.{rng.randint(10, 240)}.{rng.randint(2, 250)}"

    def rand_phone() -> str:
        return rng.choice([
            f"+1-{rng.randint(201, 989)}-555-{rng.randint(1000, 9999)}",
            f"({rng.randint(201, 989)}) 555-{rng.randint(1000, 9999)}",
            f"+44-20-7946-{rng.randint(1000, 9999)}",
        ])

    def rand_date() -> str:
        return f"{rng.randint(1968, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"

    pii_builders = [
        # 1. Informal email / contact follow-up
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"hey can you resend the invoice to {{{{PERSON:{full}}}}} at {{{{EMAIL:{fn.lower()}.{ln.lower()}@{dom}}}}} before 5pm?",
            f"Follow up with {{{{PERSON:{full}}}}} ({{{{EMAIL:{fn.lower()}{i}@{dom}}}}}) on the {rng.choice(['quarterly', 'shipping', 'vendor'])} schedule.",
            f"Send the onboarding packet to {{{{PERSON:{full}}}}} at email {{{{EMAIL:{fn.lower()}_{ln.lower()}@{dom}}}}} and phone {{{{PHONE:{rand_phone()}}}}}.",
        ]),
        # 2. Enterprise / vendor note with parenthetical or clause org
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"Summarize the delay note from {{{{ORGANIZATION:{org}}}}} coordinator {{{{PERSON:{full}}}}} based in {{{{LOCATION:{city}}}}}.",
            f"Risk brief: {{{{PERSON:{full}}}}} ({{{{ORGANIZATION:{org}}}}}) flagged late audit receipts on {{{{DATE:{rand_date()}}}}}.",
            f"Prepare a meeting recap mentioning {{{{ORGANIZATION:{org}}}}} operations in {{{{LOCATION:{city}}}}}, {{{{LOCATION:{ctry}}}}}.",
        ]),
        # 3. Developer log / credentials / connection string / tokens
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"Why is service {{{{IP_ADDRESS:{rand_ip()}}}}} returning HTTP 401 for api_key={{{{API_KEY:{rand_token('sk-proj-')}}}}}?",
            f"Audit snippet: db_uri={{{{CONNECTION_STRING:postgresql://svc{i}:{rand_token('Pw!')[:10]}@db{i}.internal:5432/appdb}}}} should be rotated.",
            f"Developer leaked token {{{{ACCESS_TOKEN:{rand_token('ghp_', 36)}}}}} while debugging host {{{{IP_ADDRESS:{rand_ip()}}}}}.",
            f"Authentication check failed when user entered password='{{{{PASSWORD:{rand_token('Tmp', 9)}!9}}}}' on portal.",
        ]),
        # 4. Healthcare & Legal structured IDs
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"Clinical discharge summary for patient {{{{PERSON:{full}}}}} (MRN {{{{MEDICAL_RECORD:MRN-{100000+i}}}}}, DOB {{{{DOB:{rand_date()}}}}}).",
            f"Verify coverage for member {{{{PERSON:{full}}}}}, health ID {{{{HEALTH_INSURANCE_ID:HIN-{800000+i}}}}}, passport {{{{PASSPORT:P{7000000+i}}}}}.",
            f"Lease agreement: tenant {{{{PERSON:{full}}}}} lives at {{{{ADDRESS:{rng.choice(STREETS)}, {city}, {rng.choice(STATES)} {rng.choice(POSTAL_CODES)}}}}} (SSN {{{{NATIONAL_ID:{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}}}}}).",
        ]),
        # 5. Customer support, cards, IBANs, orders, tickets
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"Order {{{{ORDER_ID:ORD-{40000+i}}}}} billed to {{{{PERSON:{full}}}}} via card {{{{CREDIT_CARD:{make_luhn_card(rng)}}}}} bounced.",
            f"Resolve support ticket {{{{TICKET_ID:TKT-{60000+i}}}}} for customer {{{{CUSTOMER_ID:CUST-{30000+i}}}}} at {{{{PHONE:{rand_phone()}}}}}.",
            f"Transfer payout to {{{{PERSON:{full}}}}} IBAN {{{{BANK_ACCOUNT:NL91ABNA0417164300}}}} (MAC {{{{MAC_ADDRESS:02:1B:44:11:3A:{10+(i%89):02d}}}}}).",
        ]),
        # 6. First-party / noisy casing / mixed quoted text
        lambda fn, ln, full, org, city, ctry, dom, i: rng.choice([
            f"Draft a cover letter for me, {{{{PERSON:{full}}}}}, applying to {{{{ORGANIZATION:{org}}}}} while keeping my number {{{{PHONE:{rand_phone()}}}}} masked.",
            f"Pasted note:\n> {{{{PERSON:{full}}}}}: please keep ticket {{{{TICKET_ID:TKT-{70000+i}}}}} updated after {{{{DATE:{rand_date()}}}}}.",
            f"i am {{{{PERSON:{full.lower()}}}}} and my personal email is {{{{EMAIL:{fn.lower()}.{ln.lower()}@{dom}}}}}, help write an apology note.",
        ]),
    ]

    clean_templates = [
        "Explain the time complexity difference between quicksort and mergesort on nearly sorted arrays.",
        "How do photovoltaic solar cells convert sunlight into direct electrical current?",
        "What fruits pair well with crisp green apple and cinnamon in an autumn crumble today?",
        "Why do retail shipping volumes historically peak in May and November compared with February?",
        "Summarize the structural advantages of columnar parquet storage over row-oriented CSV files.",
        "Compare optimistic concurrency control with pessimistic two-phase locking in relational databases.",
        "Show an idiomatic SQL query using a window function to compute a 7-day rolling revenue average.",
        "Write a clean bash one-liner to count HTTP 502 responses per minute in an access log.",
        "Why does floating-point arithmetic produce 0.30000000000000004 when adding 0.1 + 0.2?",
        "Describe how TLS 1.3 reduces handshake round trips compared with TLS 1.2.",
        "Give five healthy high-protein vegetarian breakfast ideas taking under fifteen minutes to prepare.",
        "Explain why ocean tides are stronger during spring tides than during neap tides.",
        "How does gradient clipping prevent exploding gradients when training recurrent neural networks?",
        "What are the main syntactic differences between Python dataclasses and TypedDict annotations?",
        "Compare mechanical keyboards using tactile switches against linear switches for long coding sessions.",
        "Explain the difference between symmetric AES-GCM encryption and asymmetric Ed25519 signatures.",
        "Draft a brief checklist for conducting a constructive technical architecture code review.",
        "How do Bloom filters guarantee zero false negatives while allowing tunable false positive rates?",
        "Describe how HTTP/2 header compression (HPACK) works across multiplexed streams.",
        "What soil pH range is optimal for growing blueberries and hydrangeas in backyard containers?",
    ]

    # Generate 145 randomized PII prompts + 55 randomized clean distractor prompts = 200
    i = 0
    while len([r for r in records if r["has_pii"]]) < 145:
        i += 1
        fn, ln, full = fresh_person()
        org = fresh_org()
        city, ctry = rng.choice(CITIES)
        dom = rng.choice(DOMAINS)
        builder = pii_builders[len(records) % len(pii_builders)]
        ann = builder(fn, ln, full, org, city, ctry, dom, 100 + i)
        text, ents = parse_spans(ann)
        low = text.strip().lower()
        if low in used_texts:
            continue
        used_texts.add(low)
        records.append({
            "id": f"RAND200_PII_{len(records)+1:03d}",
            "has_pii": True,
            "text": text,
            "entities": ents,
        })

    # Clean prompts: 20 base diverse questions + 35 parameterized benign variants (numbers, versions, benign nouns)
    topics = ["caching", "indexing", "consensus", "compression", "scheduling", "vectorization", "tokenization"]
    months = ["January", "March", "April", "May", "June", "July", "August", "September"]
    clean_idx = 0
    for base in clean_templates:
        if base.strip().lower() not in used_texts:
            used_texts.add(base.strip().lower())
            records.append({
                "id": f"RAND200_CLN_{clean_idx+1:03d}",
                "has_pii": False,
                "text": base,
                "entities": [],
            })
            clean_idx += 1

    while clean_idx < 55:
        clean_idx += 1
        variant = rng.choice([
            f"Compare latency budget {rng.randint(10, 90)}ms vs {rng.randint(100, 350)}ms for {rng.choice(topics)} pipelines in {rng.choice(months)}.",
            f"If a batch job processes {rng.randint(1200, 9500)} records at ${rng.randint(2, 9)}.{rng.randint(10, 99)} per GB, calculate total cost today.",
            f"Explain how release v{rng.randint(1, 5)}.{rng.randint(0, 9)}.{rng.randint(0, 9)} improves {rng.choice(topics)} throughput without extra memory.",
            f"Should a recipe calling for {rng.randint(2, 6)} fresh apples use honeycrisp or granny smith in {rng.choice(months)}?",
            f"Write unit test assertions checking status code 200 and payload count {rng.randint(5, 50)} for a read-only {rng.choice(topics)} endpoint.",
        ])
        if variant.strip().lower() in used_texts:
            clean_idx -= 1
            continue
        used_texts.add(variant.strip().lower())
        records.append({
            "id": f"RAND200_CLN_{clean_idx:03d}",
            "has_pii": False,
            "text": variant,
            "entities": [],
        })

    rng.shuffle(records)
    assert len(records) == 200
    return records


def main() -> None:
    gt_path = PROJECT_ROOT / "evaluation" / "promptshield_benchmark" / "ground_truth.json"
    splits_path = PROJECT_ROOT / "evaluation" / "generalization_benchmark" / "splits.json"

    existing_texts = set()
    existing_entities = set()
    for p in json.load(open(gt_path, encoding="utf-8")):
        existing_texts.add(p["text"].strip().lower())
        for e in p.get("entities", []):
            existing_entities.add(e["text"].strip().lower())
    splits = json.load(open(splits_path, encoding="utf-8"))
    for sp in splits.values():
        for p in sp:
            existing_texts.add(p["text"].strip().lower())
            for e in p.get("entities", []):
                existing_entities.add(e["text"].strip().lower())

    records = build_random_200(existing_texts, existing_entities)
    with open(HERE / "prompts_200.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print("[INFO] Initializing PromptShieldCore(use_spacy=True)...")
    t_init = time.perf_counter()
    core = PromptShieldCore(use_spacy=True)
    init_ms = round((time.perf_counter() - t_init) * 1000.0, 2)
    _ = core.sanitize("Warm up pass for Nadia Vance in Oslo.", session_id="r200_warm")

    # Evaluation accumulators
    ent_tp = ent_fp = ent_fn = 0
    per_type_tp: Dict[str, int] = defaultdict(int)
    per_type_fp: Dict[str, int] = defaultdict(int)
    per_type_fn: Dict[str, int] = defaultdict(int)
    per_type_gt: Dict[str, int] = defaultdict(int)

    p_tp = p_tn = p_fp = p_fn = 0
    cred_exp = cred_leak = 0
    pii_exp_mask = pii_leaked = 0
    latencies: List[float] = []
    fp_examples: List[Dict[str, Any]] = []
    fn_examples: List[Dict[str, Any]] = []

    cred_types = {"PASSWORD", "API_KEY", "ACCESS_TOKEN", "CONNECTION_STRING", "CREDIT_CARD", "RECOVERY_CODE"}

    for idx, rec in enumerate(records):
        text = rec["text"]
        gts = rec["entities"]

        t0 = time.perf_counter()
        san = core.sanitize(text, session_id=f"rand200_{idx}")
        latencies.append((time.perf_counter() - t0) * 1000.0)

        detected = core.detector.detect(text)
        preds = [
            {"label": e.entity_type.value, "text": e.text, "start": e.start, "end": e.end}
            for e in detected
        ]

        # Entity-level strict exact span + exact label
        gt_used = [False] * len(gts)
        for g in gts:
            per_type_gt[g["label"]] += 1

        for p in preds:
            matched = False
            for gi, g in enumerate(gts):
                if gt_used[gi]:
                    continue
                if p["label"] == g["label"] and p["start"] == g["start"] and p["end"] == g["end"]:
                    gt_used[gi] = True
                    matched = True
                    ent_tp += 1
                    per_type_tp[p["label"]] += 1
                    break
            if not matched:
                ent_fp += 1
                per_type_fp[p["label"]] += 1
                if len(fp_examples) < 20:
                    fp_examples.append({"id": rec["id"], "pred": p, "text": text})

        for gi, g in enumerate(gts):
            if not gt_used[gi]:
                ent_fn += 1
                per_type_fn[g["label"]] += 1
                if len(fn_examples) < 20:
                    fn_examples.append({"id": rec["id"], "gt": g, "preds": preds, "text": text})

        # Prompt-level binary PII presence
        has_gt_pii = len(gts) > 0
        has_pred_pii = len(preds) > 0
        if has_gt_pii and has_pred_pii:
            p_tp += 1
        elif (not has_gt_pii) and (not has_pred_pii):
            p_tn += 1
        elif (not has_gt_pii) and has_pred_pii:
            p_fp += 1
        else:
            p_fn += 1

        # End-to-end masking literal leak audit
        for g in gts:
            if g["label"] in ("LOCATION", "DATE"):
                continue  # public geography or dates may legitimately retain in benign QA
            pii_exp_mask += 1
            if g["label"] in cred_types:
                cred_exp += 1
            if (not san.is_blocked) and (g["text"] in san.sanitized_prompt):
                pii_leaked += 1
                if g["label"] in cred_types:
                    cred_leak += 1

    ent_prec = ent_tp / (ent_tp + ent_fp) if (ent_tp + ent_fp) else 0.0
    ent_rec = ent_tp / (ent_tp + ent_fn) if (ent_tp + ent_fn) else 0.0
    ent_f1 = (2 * ent_prec * ent_rec / (ent_prec + ent_rec)) if (ent_prec + ent_rec) else 0.0

    all_types = sorted(set(per_type_gt.keys()) | set(per_type_fp.keys()))
    per_entity_rows = []
    macro_f1s = []
    for t in all_types:
        tp_t, fp_t, fn_t = per_type_tp[t], per_type_fp[t], per_type_fn[t]
        pr_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) else 0.0
        rc_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0.0
        f1_t = (2 * pr_t * rc_t / (pr_t + rc_t)) if (pr_t + rc_t) else 0.0
        macro_f1s.append(f1_t)
        per_entity_rows.append({
            "entity_type": t, "gt": per_type_gt[t],
            "tp": tp_t, "fp": fp_t, "fn": fn_t,
            "precision": round(pr_t, 4), "recall": round(rc_t, 4), "f1": round(f1_t, 4),
        })

    p_tot = p_tp + p_tn + p_fp + p_fn
    p_acc = (p_tp + p_tn) / p_tot if p_tot else 0.0
    p_prec = p_tp / (p_tp + p_fp) if (p_tp + p_fp) else 0.0
    p_rec = p_tp / (p_tp + p_fn) if (p_tp + p_fn) else 0.0
    p_spec = p_tn / (p_tn + p_fp) if (p_tn + p_fp) else 0.0
    p_f1 = (2 * p_prec * p_rec / (p_prec + p_rec)) if (p_prec + p_rec) else 0.0

    srt_lat = sorted(latencies)
    results = {
        "dataset_size": len(records),
        "pii_prompts": sum(1 for r in records if r["has_pii"]),
        "clean_prompts": sum(1 for r in records if not r["has_pii"]),
        "total_gt_entities": sum(len(r["entities"]) for r in records),
        "init_time_ms": init_ms,
        "entity_level": {
            "tp": ent_tp, "fp": ent_fp, "fn": ent_fn,
            "precision": round(ent_prec, 4),
            "recall": round(ent_rec, 4),
            "micro_f1": round(ent_f1, 4),
            "macro_f1": round(statistics.mean(macro_f1s), 4) if macro_f1s else 0.0,
        },
        "prompt_level_binary": {
            "tp": p_tp, "tn": p_tn, "fp": p_fp, "fn": p_fn,
            "accuracy": round(p_acc, 4),
            "precision": round(p_prec, 4),
            "recall": round(p_rec, 4),
            "specificity": round(p_spec, 4),
            "f1": round(p_f1, 4),
        },
        "end_to_end_safety": {
            "sensitive_entities_evaluated": pii_exp_mask,
            "sensitive_entities_leaked": pii_leaked,
            "sensitive_leakage_rate": round(pii_leaked / pii_exp_mask, 4) if pii_exp_mask else 0.0,
            "credentials_evaluated": cred_exp,
            "credentials_leaked": cred_leak,
            "credential_leakage_rate": round(cred_leak / cred_exp, 4) if cred_exp else 0.0,
        },
        "latency_ms": {
            "mean": round(statistics.mean(srt_lat), 2),
            "median": round(statistics.median(srt_lat), 2),
            "p95": round(srt_lat[min(int(math.ceil(0.95 * len(srt_lat))) - 1, len(srt_lat) - 1)], 2),
        },
        "per_entity": per_entity_rows,
        "sample_fp": fp_examples[:10],
        "sample_fn": fn_examples[:10],
    }

    with open(HERE / "metrics_200.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(HERE / "per_entity_200.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_entity_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_entity_rows)

    print("\n=== RANDOM 200 BENCHMARK COMPLETE ===")
    print("Entity-level:", json.dumps(results["entity_level"]))
    print("Prompt-level:", json.dumps(results["prompt_level_binary"]))
    print("Safety:", json.dumps(results["end_to_end_safety"]))
    print("Latency:", json.dumps(results["latency_ms"]))


if __name__ == "__main__":
    main()

