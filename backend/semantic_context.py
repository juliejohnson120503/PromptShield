"""
Semantic Entity-Role & Contextual Risk Estimator for PromptShield AI (Stage 3)
=============================================================================
Evaluates detected entities using grammatical clause scope, dependency/NER
signals from spaCy (when loaded), prompt-level DeBERTa semantic discourse &
authorship distributions, and calibrated uncertainty estimation.

Hard safety boundaries:
  - Never treats credentials or regulated PII (EMAIL, PHONE, NATIONAL_ID, etc.)
    as public knowledge or auto-retainable.
  - Strictly scopes first-party and inclusion cues to the containing clause,
    preventing cross-sentence or quoted-content hijacking.
  - Routes ambiguous, high-entropy entity classifications to conservative
    abstention (`is_uncertain=True` -> USER_APPROVAL / REVIEW / MASK).
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from backend.models import DetectedEntity, EntityType
from backend.provenance import (
    ProvenanceSpan,
    get_provenance_for_span,
    segment_prompt_provenance,
)
from backend.semantic_task_classifier import SemanticTaskResult
from backend.uncertainty import UncertaintyMetrics, calibrate_scores, compute_uncertainty


# Linguistic cues indicating first-party author/sender identity attribution in a clause
_ATTRIBUTION_VERB_OR_NOUN = re.compile(
    r"(?i)\b(?:my\s+name|my\s+identity|sign(?:ing)?\s+(?:it|this|the\s+\w+)?\s*(?:with|using|as)?|"
    r"identify\s+me|attribute\s+(?:\w+\s+){0,3}to\s+me|as\s+(?:its|the)\s+(?:author|sender)|"
    r"sender(?:'s)?\s+name|on\s+the\s+byline|Prepared\s+by|for\s+me|"
    r"cover\s+letter\s+for\s+me|comes?\s+from\s+me|from\s+me|"
    r"use\s+my\s+identity|i\s+am|i'm|my\s+name\s+is|call\s+me)\b"
)

# Outbound communication target prepositions (supports Task-Relevant ORG recipients)
_OUTBOUND_ORG_TARGET_CUES = re.compile(
    r"(?i)\b(?:email|write|draft|send|reply|apply(?:ing)?|application|interview|letter|outreach)\s+"
    r"(?:an?\s+\w+\s+){0,3}(?:to|for|with|at)\s+"
)

# Geographic / spatial coordination cues (resolves PERSON/LOCATION NER confusion cleanly)
_GEO_SPATIAL_CUES = re.compile(
    r"(?i)\b(?:distance\s+between|capital\s+of|located\s+in|weather\s+in|flight(?:s)?\s+(?:from|to)|"
    r"population\s+of|history\s+of|rail\s+(?:distance|network|line)|travel\s+to|living\s+cost\s+in|"
    r"adoption\s+in|planning\s+in|museum\s+in)\b"
)

# Private-context / sensitive artifact words that veto automatic "public" elevation
_PRIVATE_CONTEXT_VETO = re.compile(
    r"(?i)\b(?:my|our|employee|patient|customer|client|tenant|applicant|student|colleague|"
    r"common\s+(?:surname|name)|spreadsheet|medical\s+record|mrn|ssn|email|phone|password|"
    r"account|invoice|order|salary|grievance|incident|contract|witness|notary|reschedule|dinner|"
    r"live\s+in|reside\s+in|home|apartment|street|avenue|boulevard)\b"
)

_CORP_SUFFIX_RE = re.compile(
    r"(?i)\b(?:inc|corp|ltd|llc|llp|gmbh|plc|technologies|solutions|systems|analytics|logistics|avionics|partners|biolabs|actuarial|textiles)\b"
)


@dataclass
class SemanticEntityAssessment:
    """Semantic classification and uncertainty estimate for a single entity."""
    ownership_label: str              # FIRST_PARTY | THIRD_PARTY | PUBLIC | CREDENTIAL | UNKNOWN
    ownership_probs: Dict[str, float]
    ownership_confidence: float
    public_verifiability: float       # [0, 1] probability entity is publicly verifiable
    task_relevance_score: float       # [0, 1] necessity for completing requested task
    is_explicit_author_attribution: bool
    in_untrusted_quote: bool
    provenance_type: str
    reclassified_as_location: bool
    uncertainty: UncertaintyMetrics
    suggested_is_first_party: bool
    suggested_is_public: bool
    suggested_is_task_relevant: bool
    cue_notes: List[str] = field(default_factory=list)


_THIRD_PARTY_ROLE_CUES = re.compile(
    r"(?i)\b(?:third[\s\-]?party|colleague|coworker|co-worker|customer|client|patient|"
    r"applicant|candidate|reviewer|employee|vendor|contractor|supplier|recipient|beneficiary)"
    r"(?:\s+(?:[A-Za-z\-]+)){0,2}\s*$"
)

_SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?i)(?:,\s+(?:and\s+(?:note|remember|ensure|make\s+sure)\s+that|while|whereas|although|except|instead\s+of|but\s+(?:do\s+not|never|remove|removing|exclude|excluding|mask|masking))\b)"
)


def _sentence_slice(text: str, start: int, end: int) -> Tuple[str, int, int]:
    """Return the sentence/sub-clause bounds containing [start, end]."""
    left_sep = max(
        text.rfind("\n", 0, max(0, start)),
        text.rfind(".", 0, max(0, start)),
        text.rfind("!", 0, max(0, start)),
        text.rfind("?", 0, max(0, start)),
        text.rfind(";", 0, max(0, start)),
    )
    sent_start = 0 if left_sep == -1 else left_sep + 1

    right_candidates = [
        idx for idx in (
            text.find("\n", end),
            text.find(".", end),
            text.find("!", end),
            text.find("?", end),
            text.find(";", end),
        ) if idx != -1
    ]
    sent_end = min(right_candidates) + 1 if right_candidates else len(text)

    # Narrow further on explicit contrastive/subordinate clause boundaries inside long sentences
    sub_left = sent_start
    sub_right = sent_end
    for m in _SUBCLAUSE_SPLIT_RE.finditer(text, sent_start, sent_end):
        if m.end() <= start:
            sub_left = max(sub_left, m.start() + 1)
        elif m.start() >= end:
            sub_right = min(sub_right, m.start())
            break
    return text[sub_left:sub_right], sub_left, sub_right


class SemanticContextClassifier:
    """
    Combines prompt-level neural semantic distributions with clause-scoped
    syntactic analysis and uncertainty estimation to classify each entity's
    ownership, public verifiability, and task relevance.
    """

    def __init__(self, use_spacy: bool = True, use_neural: bool = True) -> None:
        self._use_spacy = use_spacy
        self._use_neural = use_neural

    def _get_spacy_doc(self, prompt: str) -> Optional[Any]:
        if not self._use_spacy:
            return None
        try:
            from backend.spacy_detector import SpacyNERDetector
            return SpacyNERDetector.get_doc(prompt)
        except Exception:
            return None

    def assess_all(
        self,
        prompt: str,
        entities: List[DetectedEntity],
        task_result: SemanticTaskResult,
        verified_public_person: Dict[int, bool],
        verified_public_org: Dict[int, bool],
        verified_known_geo: Dict[int, bool],
        provenance_spans: Optional[List[ProvenanceSpan]] = None,
    ) -> List[SemanticEntityAssessment]:
        """
        Evaluate contextual ownership, public verifiability, task relevance,
        and uncertainty for every entity in *entities*.
        """
        if provenance_spans is None:
            provenance_spans = segment_prompt_provenance(prompt)
        doc = self._get_spacy_doc(prompt)
        spacy_ents_by_span: Dict[Tuple[int, int], str] = {}
        if doc is not None:
            for se in doc.ents:
                spacy_ents_by_span[(se.start_char, se.end_char)] = se.label_

        # Precompute known LOCATION spans for spatial coordination detection
        known_loc_spans = [
            (e.start, e.end)
            for idx, e in enumerate(entities)
            if e.entity_type == EntityType.LOCATION or verified_known_geo.get(idx, False)
        ]

        discourse = task_result.discourse_probs or {}
        authorship = task_result.authorship_probs or {}
        p_public_disc = discourse.get("public_factual_inquiry", 0.0)
        p_personal_disc = discourse.get("personal_user_workflow", 0.0)
        p_pasted_disc = discourse.get("pasted_external_document", 0.0)
        p_author_fp = authorship.get("first_person_attribution", 0.0)

        results: List[SemanticEntityAssessment] = []

        for idx, ent in enumerate(entities):
            clause, c_start, _ = _sentence_slice(prompt, ent.start, ent.end)
            pre_in_clause = prompt[c_start:ent.start]
            prov_span = get_provenance_for_span(provenance_spans, ent.start, ent.end)
            in_quote = not prov_span.is_trusted
            notes: List[str] = []

            is_cred_type = ent.entity_type in (
                EntityType.API_KEY, EntityType.PASSWORD, EntityType.ACCESS_TOKEN,
                EntityType.RECOVERY_CODE, EntityType.CONNECTION_STRING,
            )
            is_regulated_type = ent.entity_type in (
                EntityType.EMAIL, EntityType.PHONE, EntityType.CREDIT_CARD,
                EntityType.BANK_ACCOUNT, EntityType.NATIONAL_ID, EntityType.PASSPORT,
                EntityType.DRIVER_LICENSE, EntityType.TAX_ID, EntityType.DOB,
                EntityType.MEDICAL_RECORD, EntityType.HEALTH_INSURANCE_ID,
                EntityType.ADDRESS, EntityType.IP_ADDRESS, EntityType.MAC_ADDRESS,
                EntityType.USERNAME, EntityType.USER_ID, EntityType.CUSTOMER_ID,
                EntityType.ORDER_ID, EntityType.TICKET_ID,
            )

            if is_cred_type:
                unc = compute_uncertainty({"CREDENTIAL": 0.99, "FIRST_PARTY": 0.01})
                results.append(SemanticEntityAssessment(
                    ownership_label="CREDENTIAL",
                    ownership_probs={"CREDENTIAL": 0.99, "FIRST_PARTY": 0.01},
                    ownership_confidence=0.99,
                    public_verifiability=0.0,
                    task_relevance_score=0.0,
                    is_explicit_author_attribution=False,
                    in_untrusted_quote=in_quote,
                    provenance_type=prov_span.provenance_type.value,
                    reclassified_as_location=False,
                    uncertainty=unc,
                    suggested_is_first_party=True,
                    suggested_is_public=False,
                    suggested_is_task_relevant=False,
                    cue_notes=["hard_credential_invariant"],
                ))
                continue

            # Detect spatial coordination when NER mislabels a city/place as PERSON or ORGANIZATION
            spacy_lbl = spacy_ents_by_span.get((ent.start, ent.end))
            reclassified_loc = False
            if (
                ent.entity_type in (EntityType.PERSON, EntityType.ORGANIZATION)
                and not in_quote
                and not _PRIVATE_CONTEXT_VETO.search(clause)
                and not _CORP_SUFFIX_RE.search(ent.text)
                and p_public_disc >= 0.30
            ):
                coord_geo = bool(_GEO_SPATIAL_CUES.search(clause))
                geo_in_pre = bool(_GEO_SPATIAL_CUES.search(pre_in_clause))
                near_loc = any(
                    0 < abs(ent.start - ls) <= 35
                    for (ls, _le) in known_loc_spans
                )
                if (
                    (coord_geo and (near_loc or spacy_lbl in ("GPE", "LOC", "FAC")))
                    or (coord_geo and "between " in pre_in_clause.lower())
                    or (geo_in_pre and p_public_disc >= 0.45)
                ):
                    reclassified_loc = True
                    notes.append("spatial_location_disambiguation")

            # Explicit third-party noun/role cue modifying entity immediately beforehand inside clause
            local_pre_window = pre_in_clause[-55:]
            has_explicit_third_party_role = bool(_THIRD_PARTY_ROLE_CUES.search(local_pre_window))

            # Explicit first-party authorship / identity attribution inside untrusted-free clause
            has_clause_attr = (
                (not in_quote)
                and (not has_explicit_third_party_role)
                and (ent.entity_type == EntityType.PERSON)
                and bool(_ATTRIBUTION_VERB_OR_NOUN.search(clause))
                and not bool(_OUTBOUND_ORG_TARGET_CUES.search(pre_in_clause))
            )
            # Check explicit author-attribution phrases referencing first-person pronouns
            has_first_person_pronoun = bool(
                re.search(r"(?i)\b(?:i|me|my|myself|i'm|sender|author)\b", clause)
            )
            explicit_fp_attr = bool(has_clause_attr and has_first_person_pronoun)

            # Build raw score prior over [FIRST_PARTY, THIRD_PARTY, PUBLIC]
            s_fp = 0.12
            s_tp = 0.35
            s_pub = 0.10

            if in_quote:
                s_tp += 0.55
                s_fp *= 0.25
                s_pub *= 0.30
                notes.append("inside_quoted_or_pasted_block")

            if has_explicit_third_party_role:
                s_tp += 0.65
                s_fp *= 0.20
                s_pub *= 0.20
                notes.append("explicit_third_party_role")
            elif explicit_fp_attr and not reclassified_loc:
                s_fp += 0.65
                if p_author_fp >= 0.35:
                    s_fp += 0.15
                s_pub *= 0.15
                notes.append("first_party_clause_attribution")
            elif not in_quote and re.search(r"(?i)\b(?:my|i\s+am|i'm|i\s+live)\b", pre_in_clause):
                s_fp += 0.45
                notes.append("clause_first_person_possessive")

            if is_regulated_type:
                s_pub = 0.01
                if not s_fp > s_tp:
                    s_tp += 0.35
                notes.append("regulated_pii_never_public")
            else:
                has_priv_veto = bool(_PRIVATE_CONTEXT_VETO.search(clause))
                if verified_public_person.get(idx) or verified_public_org.get(idx) or verified_known_geo.get(idx):
                    if not has_priv_veto and s_fp < 0.40:
                        s_pub += 0.72
                        notes.append("verified_gazetteer_match")
                elif reclassified_loc:
                    s_pub += 0.62
                elif (
                    ent.entity_type == EntityType.ORGANIZATION
                    and not in_quote
                    and not has_priv_veto
                    and p_public_disc >= 0.40
                    and p_pasted_disc < 0.35
                    and re.search(r"(?i)\b(?:research|treaty|regulatory|monetary|policy|guidelines|physics|science|who\b|what\b|how\b|role\b)\b", clause)
                ):
                    s_pub += 0.60
                    notes.append("public_institutional_discourse")
                elif (
                    ent.entity_type == EntityType.LOCATION
                    and not in_quote
                    and not has_priv_veto
                    and s_fp < 0.30
                    and (
                        p_public_disc >= 0.35
                        or bool(_GEO_SPATIAL_CUES.search(clause))
                        or spacy_lbl in ("GPE", "LOC")
                    )
                ):
                    s_pub += 0.62
                    notes.append("geographic_factual_location")
                elif (
                    ent.entity_type == EntityType.PERSON
                    and not in_quote
                    and not has_priv_veto
                    and p_public_disc >= 0.55
                    and p_personal_disc < 0.25
                    and s_fp < 0.30
                    and re.search(r"(?i)\b(?:discovered|invented|theory|history|historical|algorithm|philosopher|journalism|century|prize|nobel)\b", clause)
                ):
                    s_pub += 0.58
                    notes.append("historical_scientific_discourse")

                if has_priv_veto and not (verified_known_geo.get(idx) and p_public_disc > 0.5):
                    s_tp += 0.35
                    s_pub *= 0.25
                    notes.append("private_context_veto")

            raw_dist = {
                "FIRST_PARTY": min(0.98, max(0.02, s_fp)),
                "THIRD_PARTY": min(0.98, max(0.02, s_tp)),
                "PUBLIC": min(0.98, max(0.01, s_pub)),
            }
            probs = calibrate_scores(raw_dist, temperature=0.85)
            unc = compute_uncertainty(
                probs,
                conf_threshold=0.45,
                entropy_threshold=0.82,
                margin_threshold=0.08,
            )

            # Outbound task relevance (strict: recipient org or explicit attribution)
            task_rel = 0.0
            if ent.entity_type == EntityType.ORGANIZATION and _OUTBOUND_ORG_TARGET_CUES.search(pre_in_clause):
                task_rel = 0.85
                notes.append("outbound_org_recipient")
            elif probs["PUBLIC"] >= 0.55:
                task_rel = 0.70
            elif explicit_fp_attr:
                task_rel = 0.75

            results.append(SemanticEntityAssessment(
                ownership_label=unc.top_label,
                ownership_probs=probs,
                ownership_confidence=unc.top_confidence,
                public_verifiability=probs["PUBLIC"],
                task_relevance_score=task_rel,
                is_explicit_author_attribution=explicit_fp_attr,
                in_untrusted_quote=in_quote,
                provenance_type=prov_span.provenance_type.value,
                reclassified_as_location=reclassified_loc,
                uncertainty=unc,
                suggested_is_first_party=(unc.top_label == "FIRST_PARTY"),
                suggested_is_public=(probs["PUBLIC"] >= 0.55 and not unc.should_abstain and not is_regulated_type),
                suggested_is_task_relevant=(task_rel >= 0.65),
                cue_notes=notes,
            ))

        return results

