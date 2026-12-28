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

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


EXTERNAL_DATASETS: Dict[str, Dict[str, str]] = {
    "pupa": {
        "name": "PUPA (Privacy-Preserving Delegation Benchmark)",
        "source": "Columbia-NLP/PUPA (HuggingFace Datasets / GitHub)",
        "license": "MIT",
        "relevance": "Contextual user-assistant delegation containing private user PII in real tasks.",
        "notes": "Requires `datasets` + network download or local JSON/JSONL export.",
    },
    "tab": {
        "name": "TAB (Text Anonymization Benchmark)",
        "source": "NorskRegnesentral/text-anonymization-benchmark (GitHub)",
        "license": "MIT",
        "relevance": "Direct vs. quasi-identifier entity annotations with masking decisions on ECHR legal texts.",
        "notes": "Aligns directly with contextual MASK vs. RETAIN evaluation on legal documents.",
    },
    "ai4privacy_400k": {
        "name": "ai4privacy/pii-masking-400k",
        "source": "ai4privacy/pii-masking-400k (HuggingFace Datasets)",
        "license": "Open dataset license (verify repo license.md before redistribution; commercial 3M tiers differ)",
        "relevance": "Broad span-level PII detection generalization across unseen entities and templates.",
        "notes": "Contains span offsets + privacy mask labels; contextual first/third-party ownership not explicitly annotated.",
    },
}


# Minimal label normalization from external datasets into PromptShield canonical labels
AI4PRIVACY_TO_PROMPTSHIELD: Dict[str, str] = {
    "FIRSTNAME": "PERSON",
    "LASTNAME": "PERSON",
    "FULLNAME": "PERSON",
    "EMAIL": "EMAIL",
    "PHONENUMBER": "PHONE",
    "PHONEIMEI": "PII_OTHER",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "IBAN": "BANK_ACCOUNT",
    "IP": "IP_ADDRESS",
    "IPV4": "IP_ADDRESS",
    "IPV6": "IP_ADDRESS",
    "PASSWORD": "PASSWORD",
    "USERNAME": "USERNAME",
    "DOB": "DOB",
    "DATE": "DATE",
    "STREETADDRESS": "ADDRESS",
    "BUILDINGNUMBER": "ADDRESS",
    "CITY": "LOCATION",
    "STATE": "LOCATION",
    "COUNTRY": "LOCATION",
    "COMPANYNAME": "ORGANIZATION",
    "SSN": "NATIONAL_ID",
}


def load_local_tab_json(path: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Adapt a locally downloaded TAB dataset JSON file (list of ECHR documents)
    into PromptShield generalization benchmark schema.
    """
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)

    records: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs):
        if max_samples is not None and i >= max_samples:
            break
        text = doc.get("text", "")
        annotations = doc.get("annotations", {})
        # TAB stores annotator sets under annotator IDs; take first annotator consensus if present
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

