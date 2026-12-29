"""
External Public Dataset License Registry & Optional Loader Adapters
=================================================================
Provides standardized normalization from public PII & contextual-privacy
benchmarks into PromptShield's evaluation schema when executed in an online
environment with `datasets` installed or with locally downloaded JSONL files.

Note: PromptShield's core CI/sandbox environment runs offline without the
`datasets` package; therefore `splits.json` provides a self-contained offline
benchmark, while these adapters allow reproducible cross-benchmark evaluation
on public corpora wherever local/cached files are supplied.
"""

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


EXTERNAL_DATASETS: Dict[str, Dict[str, str]] = {
    "pupa": {
        "name": "PUPA (Privacy-Preserving Delegation Benchmark)",
        "source": "Columbia-NLP/PUPA (HuggingFace Datasets / GitHub)",
        "license": "MIT",
        "relevance": "Contextual user-assistant delegation containing private user PII in real tasks.",
        "notes": "PUPA_TNB.csv / PUPA_New.csv contain WildChat queries with crowd-labeled `pii_units`.",
    },
    "tab": {
        "name": "TAB (Text Anonymization Benchmark)",
        "source": "NorskRegnesentral/text-anonymization-benchmark (GitHub)",
        "license": "MIT",
        "relevance": "Direct vs. quasi-identifier entity annotations with masking decisions on ECHR legal texts.",
        "notes": "Aligns directly with contextual MASK vs. RETAIN evaluation on multi-annotator legal documents.",
    },
    "ai4privacy_400k": {
        "name": "ai4privacy/pii-masking-400k",
        "source": "ai4privacy/pii-masking-400k (HuggingFace Datasets)",
        "license": "Academic non-commercial open research license (never redistribute raw files; see license.md)",
        "relevance": "Broad span-level PII detection generalization across unseen entities and templates.",
        "notes": "Contains 17 English `privacy_mask` span labels; contextual ownership is not explicitly annotated.",
    },
}


# Canonical label normalization from external datasets into PromptShield EntityType values
AI4PRIVACY_TO_PROMPTSHIELD: Dict[str, str] = {
    "FIRSTNAME": "PERSON",
    "LASTNAME": "PERSON",
    "FULLNAME": "PERSON",
    "GIVENNAME": "PERSON",
    "SURNAME": "PERSON",
    "EMAIL": "EMAIL",
    "PHONENUMBER": "PHONE",
    "TELEPHONENUM": "PHONE",
    "PHONEIMEI": "PII_OTHER",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "IBAN": "BANK_ACCOUNT",
    "ACCOUNTNUM": "BANK_ACCOUNT",
    "IP": "IP_ADDRESS",
    "IPV4": "IP_ADDRESS",
    "IPV6": "IP_ADDRESS",
    "PASSWORD": "PASSWORD",
    "USERNAME": "USERNAME",
    "DOB": "DOB",
    "DATEOFBIRTH": "DOB",
    "DATE": "DATE",
    "STREETADDRESS": "ADDRESS",
    "STREET": "ADDRESS",
    "BUILDINGNUM": "ADDRESS",
    "BUILDINGNUMBER": "ADDRESS",
    "ZIPCODE": "ADDRESS",
    "CITY": "LOCATION",
    "STATE": "LOCATION",
    "COUNTRY": "LOCATION",
    "COMPANYNAME": "ORGANIZATION",
    "SSN": "NATIONAL_ID",
    "SOCIALNUM": "NATIONAL_ID",
    "IDCARDNUM": "NATIONAL_ID",
    "TAXNUM": "TAX_ID",
    "DRIVERLICENSENUM": "DRIVER_LICENSE",
}


def _merge_ai4p_composite_spans(
    text: str, raw_spans: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Merge adjacent sub-entity fragments (`GIVENNAME`+`SURNAME` -> `PERSON`,
    `BUILDINGNUM`+`STREET`[+`ZIPCODE`] -> `ADDRESS`) when separated only by
    whitespace or `, ` so NER-level systems are not penalized for standard
    full-name / full-street spans alongside raw fragment evaluation.
    """
    if not raw_spans:
        return []
    ordered = sorted(raw_spans, key=lambda x: (x["start"], x["end"]))
    name_parts = {"GIVENNAME", "FIRSTNAME", "SURNAME", "LASTNAME"}
    addr_parts = {"BUILDINGNUM", "BUILDINGNUMBER", "STREET", "STREETADDRESS", "ZIPCODE"}

    merged: List[Dict[str, Any]] = []
    i = 0
    while i < len(ordered):
        cur = dict(ordered[i])
        cur_raw_lbl = cur.get("raw_label", "")
        if cur_raw_lbl in name_parts:
            j = i + 1
            while j < len(ordered) and ordered[j].get("raw_label", "") in name_parts:
                gap = text[cur["end"]:ordered[j]["start"]]
                if len(gap) <= 2 and gap.strip() == "":
                    cur["end"] = ordered[j]["end"]
                    cur["text"] = text[cur["start"]:cur["end"]]
                    cur["label"] = "PERSON"
                    cur["raw_label"] = "FULLNAME_MERGED"
                    j += 1
                else:
                    break
            merged.append(cur)
            i = j
            continue

        if cur_raw_lbl in addr_parts:
            j = i + 1
            while j < len(ordered) and ordered[j].get("raw_label", "") in addr_parts:
                gap = text[cur["end"]:ordered[j]["start"]]
                if gap in ("", " ", ", ", ","):
                    cur["end"] = ordered[j]["end"]
                    cur["text"] = text[cur["start"]:cur["end"]]
                    cur["label"] = "ADDRESS"
                    cur["raw_label"] = "ADDRESS_MERGED"
                    j += 1
                else:
                    break
            merged.append(cur)
            i = j
            continue

        merged.append(cur)
        i += 1
    return merged


def load_local_ai4privacy_jsonl(
    path: Path,
    max_samples: Optional[int] = 500,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Deterministically sample `max_samples` held-out English records from
    ai4privacy/pii-masking-400k JSONL and map to PromptShield's evaluation schema.
    """
    all_rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_rows.append(json.loads(line))

    if max_samples is not None and max_samples < len(all_rows):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(all_rows)), max_samples))
        chosen = [all_rows[idx] for idx in indices]
    else:
        chosen = all_rows

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(chosen):
        text = row["source_text"]
        raw_entities: List[Dict[str, Any]] = []
        for m in row.get("privacy_mask", []):
            raw_lbl = m["label"]
            mapped = AI4PRIVACY_TO_PROMPTSHIELD.get(raw_lbl, "PII_OTHER")
            s, e = int(m["start"]), int(m["end"])
            if 0 <= s < e <= len(text):
                raw_entities.append({
                    "text": text[s:e],
                    "start": s,
                    "end": e,
                    "label": mapped,
                    "raw_label": raw_lbl,
                    "expected_decision": "MASK",
                })
        records.append({
            "id": str(row.get("uid", f"AI4P_{idx}")),
            "split": "external_ai4privacy",
            "text": text,
            "raw_entities": raw_entities,
            "entities": _merge_ai4p_composite_spans(text, raw_entities),
        })
    return records


def load_local_pupa_csv(
    path: Path,
    max_samples: Optional[int] = None,
    require_mostly_english: bool = True,
) -> List[Dict[str, Any]]:
    """
    Load clean unredacted prompts and aligned `pii_units` from Columbia-NLP/PUPA CSVs.
    Rows containing `<PRESIDIO_ANONYMIZED_` placeholders or zero aligned `pii_units`
    are excluded cleanly so metrics reflect raw natural prompts only.
    """
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            query = row.get("user_query", "")
            if not query.strip() or "PRESIDIO_ANONYMIZED" in query:
                continue
            if require_mostly_english:
                non_ascii = sum(1 for c in query if ord(c) > 127)
                if (non_ascii / max(len(query), 1)) >= 0.05:
                    continue
            raw_units = [u.strip() for u in row.get("pii_units", "").split("||") if u.strip()]
            aligned_units: List[str] = []
            q_low = query.lower()
            for u in raw_units:
                if len(u) >= 2 and u.lower() in q_low and u not in aligned_units:
                    aligned_units.append(u)
            if not aligned_units:
                continue
            records.append({
                "id": row.get("conversation_hash", f"PUPA_{idx}"),
                "split": f"external_{path.stem.lower()}",
                "category": row.get("predicted_category", "unknown"),
                "text": query,
                "pii_units": aligned_units,
                "redacted_query": row.get("redacted_query", ""),
            })
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def load_local_tab_json(path: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Adapt a locally downloaded TAB dataset JSON file (list of ECHR documents)
    into PromptShield generalization benchmark schema, preserving all annotators
    for faithful multi-annotator micro-averaged evaluation alongside consensus spans.
    """
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)

    records: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs):
        if max_samples is not None and i >= max_samples:
            break
        text = doc.get("text", "")
        annotations = doc.get("annotations", {})
        first_ann = next(iter(annotations.values()), {}) if isinstance(annotations, dict) else {}
        mentions = first_ann.get("entity_mentions", [])
        entities: List[Dict[str, Any]] = []
        for m in mentions:
            ident_type = m.get("identifier_type", "NO_MASK")
            expected = "MASK" if ident_type in ("DIRECT", "QUASI") else "RETAIN"
            entities.append({
                "text": m.get("span_text", text[m["start_offset"]:m["end_offset"]]),
                "start": m["start_offset"],
                "end": m["end_offset"],
                "label": m.get("entity_type", "PII_OTHER"),
                "ownership": "third_party" if expected == "MASK" else "public",
                "is_public": expected == "RETAIN",
                "task_required": expected == "RETAIN",
                "provenance": "pasted_document",
                "expected_decision": expected,
                "should_leak_to_llm": expected == "RETAIN",
            })
        records.append({
            "id": doc.get("doc_id", f"TAB_{i}"),
            "split": "external_tab",
            "experiment_group": "domain_transfer",
            "paraphrase_group": None,
            "task_type": "legal_summarization",
            "domain": "legal",
            "provenance_type": "pasted_document",
            "prompt_expected_block": False,
            "text": text,
            "entities": entities,
            "annotations": annotations,
            "notes": "Loaded from local TAB JSON export",
        })
    return records


def load_hf_dataset_if_available(
    dataset_id: str,
    split: str = "test",
    limit: int = 200,
    mapper: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Attempt to load a HuggingFace dataset when `datasets` is installed and accessible.
    Returns status dict {"available": bool, "records": list, "error": str|None}.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return {
            "available": False,
            "records": [],
            "error": "Python package 'datasets' is not installed in this environment.",
        }

    try:
        ds = load_dataset(dataset_id, split=split)
        records = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break
            records.append(mapper(row, idx) if mapper else dict(row))
        return {"available": True, "records": records, "error": None}
    except Exception as exc:
        return {
            "available": False,
            "records": [],
            "error": f"Failed loading {dataset_id} ({split}): {exc}",
        }

