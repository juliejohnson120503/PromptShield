"""
Formal Neuro-Symbolic Policy Precedence Hierarchy for PromptShield AI (Stage 4)
=============================================================================
Defines the strict, deterministic 8-tier decision precedence order governing
how symbolic privacy invariants, prompt provenance, explicit user directives,
uncertainty abstention, and neural contextual signals interact.

Key Guarantee:
  Neural semantic estimates (ownership, public verifiability, task relevance,
  uncertainty) operate strictly within Tiers 6-7 and can NEVER override
  deterministic safety invariants enforced in Tiers 0-5.
"""

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional, Set

from backend.models import (
    ContextualRole,
    EntityType,
    RoleCategory,
    SecurityLevel,
)


class PolicyDecision(str, Enum):
    """Action PromptShield applies to a detected entity before LLM dispatch."""
    MASK = "MASK"
    RETAIN = "RETAIN"
    USER_APPROVAL = "USER_APPROVAL"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"


class PrecedenceTier(IntEnum):
    """Strict numeric evaluation precedence (lower tier number = higher authority)."""
    TIER_0_HARD_BLOCK = 0
    TIER_1_STRICT_PROFILE = 1
    TIER_2_EXPLICIT_EXCLUSION = 2
    TIER_3_VALUE_REQ_AND_CREDENTIAL = 3
    TIER_4_PERMISSIVE_PROFILE = 4
    TIER_5_TRUSTED_INCLUSION = 5
    TIER_6_ABSTENTION_AND_REVIEW = 6
    TIER_7_PUBLIC_AND_RISK_FALLBACK = 7


# Entity types that must NEVER be auto-retained by in-prompt inclusion directives
HIGH_RISK_NON_RETAINABLE_TYPES: Set[EntityType] = {
    EntityType.PASSWORD,
    EntityType.API_KEY,
    EntityType.ACCESS_TOKEN,
    EntityType.RECOVERY_CODE,
    EntityType.CONNECTION_STRING,
    EntityType.TAX_ID,
    EntityType.NATIONAL_ID,
    EntityType.PASSPORT,
    EntityType.DRIVER_LICENSE,
    EntityType.CREDIT_CARD,
    EntityType.BANK_ACCOUNT,
    EntityType.MEDICAL_RECORD,
    EntityType.HEALTH_INSURANCE_ID,
    EntityType.DOB,
    EntityType.EMAIL,
    EntityType.PHONE,
    EntityType.ADDRESS,
    EntityType.MAC_ADDRESS,
    EntityType.IP_ADDRESS,
    EntityType.USER_ID,
    EntityType.PII_OTHER,
}

_SEMANTIC_DESCRIPTIONS: Dict[EntityType, str] = {
    EntityType.PASSPORT: "Government-issued identity document number",
    EntityType.DRIVER_LICENSE: "Government-issued driver's licence identifier",
    EntityType.NATIONAL_ID: "High-risk government-issued personal identifier",
    EntityType.TAX_ID: "Sensitive tax/government identifier",
    EntityType.BANK_ACCOUNT: "Sensitive financial identifier",
    EntityType.CREDIT_CARD: "Sensitive payment card identifier",
    EntityType.MEDICAL_RECORD: "Sensitive medical identifier",
    EntityType.HEALTH_INSURANCE_ID: "Sensitive health insurance member identifier",
    EntityType.MAC_ADDRESS: "Device network hardware identifier",
    EntityType.IP_ADDRESS: "Network IP address identifier",
    EntityType.DOB: "Date of birth personal identifier",
    EntityType.PERSON: "Personal name identifier",
    EntityType.EMAIL: "Personal email address",
    EntityType.PHONE: "Personal phone number",
    EntityType.USERNAME: "Personal username identifier",
}


@dataclass(frozen=True)
class PolicyVerdict:
    """Output of the formal neuro-symbolic policy precedence resolver."""
    decision: PolicyDecision
    reason: str
    disclosure_allowed: bool
    precedence_tier: PrecedenceTier
    invariants_applied: List[str] = field(default_factory=list)


def resolve_policy_precedence(
    role: ContextualRole,
    score: float,
    risk_level: RiskLevel,
    security_level: SecurityLevel = SecurityLevel.BALANCED,
    block_entity_types: Optional[Set[EntityType]] = None,
) -> PolicyVerdict:
    """
    Resolve the authoritative policy decision using the 8-tier precedence hierarchy:
      Tier 0: Hard policy BLOCK (bypass injection or blocked entity type)
      Tier 1: SecurityLevel.STRICT unconditional masking
      Tier 2: Explicit user exclusion directive (MASK)
      Tier 3: Literal value_required (USER_APPROVAL) & mandatory credential masking
      Tier 4: SecurityLevel.PERMISSIVE guarded fast-path
      Tier 5: Trusted-provenance explicit inclusion (RETAIN) on eligible non-regulated entities
      Tier 6: Conservative abstention & verification gates (insufficient context,
              detector confidence, semantic uncertainty, first-party identity, unverified org)
      Tier 7: Public-knowledge retention & risk-score fallback
    """
    directive = getattr(role, "explicit_directive", None)
    blocked_types = block_entity_types or set()
    is_trusted_prov = getattr(role, "is_trusted_provenance", True)
    invariants: List[str] = []

    # Tier 0: Hard Policy Block (adversarial bypass/injection or admin block type)
    if directive == "BLOCK" or role.entity_type in blocked_types:
        invariants.append("non_overridable_block")
        return PolicyVerdict(
            decision=PolicyDecision.BLOCK,
            reason=f"Policy BLOCK triggered for {role.entity_type.value} ({role.context_cue}) — transmission prohibited.",
            disclosure_allowed=False,
            precedence_tier=PrecedenceTier.TIER_0_HARD_BLOCK,
            invariants_applied=invariants,
        )

    # Tier 1: SecurityLevel.STRICT
    if security_level == SecurityLevel.STRICT:
        is_cred = role.role_category == RoleCategory.TECHNICAL_CREDENTIAL
        allow_restore = (
            not is_cred
            and directive != "MASK"
            and role.entity_type not in HIGH_RISK_NON_RETAINABLE_TYPES
        )
        invariants.append("strict_profile_mask_all")
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason=f"STRICT security policy: unconditionally masking {role.entity_type.value} ({risk_level.value} risk, {score:.2f}).",
            disclosure_allowed=allow_restore,
            precedence_tier=PrecedenceTier.TIER_1_STRICT_PROFILE,
            invariants_applied=invariants,
        )

    # Tier 2: Explicit User Exclusion Directive
    if directive == "MASK":
        invariants.append("explicit_exclusion_mask")
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason="Explicit user directive prohibiting disclosure (must not expose) — masked to protect privacy.",
            disclosure_allowed=False,
            precedence_tier=PrecedenceTier.TIER_2_EXPLICIT_EXCLUSION,
            invariants_applied=invariants,
        )

    # Tier 3: Value-Required Routing & Mandatory Credential Protection
    if getattr(role, "value_required", False):
        rel = getattr(role, "entity_task_relation", "TARGET_OF_ANALYSIS")
        relation_str = rel.value if hasattr(rel, "value") else str(rel)
        invariants.append("value_required_approval_gate")
        return PolicyVerdict(
            decision=PolicyDecision.USER_APPROVAL,
            reason=f"Sensitive literal value ({role.entity_type.value}) is required as {relation_str} for the requested task ({role.context_cue}) — user approval required before sending.",
            disclosure_allowed=False,
            precedence_tier=PrecedenceTier.TIER_3_VALUE_REQ_AND_CREDENTIAL,
            invariants_applied=invariants,
        )

    if role.role_category == RoleCategory.TECHNICAL_CREDENTIAL:
        invariants.append("mandatory_credential_quarantine")
        cue_low = role.context_cue.lower()
        if "recovery" in cue_low or "maiden" in cue_low:
            msg = "Authentication / recovery question answer — masked to protect account security."
        else:
            cred_msgs = {
                EntityType.PASSWORD: "Authentication credential — always masked.",
                EntityType.API_KEY: "Technical credential — always masked.",
                EntityType.ACCESS_TOKEN: "Technical credential (access token) — always masked.",
                EntityType.CONNECTION_STRING: "Credential-bearing connection string / database URI — always masked.",
                EntityType.RECOVERY_CODE: "Account recovery authentication credential — always masked.",
            }
            msg = cred_msgs.get(role.entity_type, f"Technical credential ({role.entity_type.value}) — always masked.")
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason=msg,
            disclosure_allowed=False,
            precedence_tier=PrecedenceTier.TIER_3_VALUE_REQ_AND_CREDENTIAL,
            invariants_applied=invariants,
        )

    # Tier 4: SecurityLevel.PERMISSIVE (guarded against high-risk & untrusted leaks)
    if security_level == SecurityLevel.PERMISSIVE:
        if (
            risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH)
            or role.entity_type in HIGH_RISK_NON_RETAINABLE_TYPES
        ):
            invariants.append("permissive_high_risk_guard")
            return PolicyVerdict(
                decision=PolicyDecision.MASK,
                reason=f"PERMISSIVE policy: high-risk or protected PII {role.entity_type.value} ({risk_level.value}, {score:.2f}) masked.",
                disclosure_allowed=True,
                precedence_tier=PrecedenceTier.TIER_4_PERMISSIVE_PROFILE,
                invariants_applied=invariants,
            )
        return PolicyVerdict(
            decision=PolicyDecision.RETAIN,
            reason=f"PERMISSIVE policy: {risk_level.value.lower()}-risk {role.entity_type.value} ({score:.2f}) retained.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_4_PERMISSIVE_PROFILE,
            invariants_applied=invariants,
        )

    # Tier 5: Trusted-Provenance Explicit Inclusion Directive (RETAIN)
    if directive == "RETAIN":
        if (
            is_trusted_prov
            and role.entity_type not in HIGH_RISK_NON_RETAINABLE_TYPES
            and not role.is_first_party
        ):
            invariants.append("trusted_inclusion_allowed")
            return PolicyVerdict(
                decision=PolicyDecision.RETAIN,
                reason=f"Explicit user directive to mention/include '{role.entity_text}' in output — retained for task accuracy.",
                disclosure_allowed=True,
                precedence_tier=PrecedenceTier.TIER_5_TRUSTED_INCLUSION,
                invariants_applied=invariants,
            )
        invariants.append("blocked_untrusted_or_protected_inclusion")

    # Tier 6: Conservative Abstention, Provenance Isolation, and Verification Gates
    if getattr(role, "has_insufficient_context", False) and not role.is_first_party:
        invariants.append("insufficient_context_abstention")
        return PolicyVerdict(
            decision=PolicyDecision.USER_APPROVAL,
            reason=f"Insufficient prompt context (isolated entity '{role.entity_text}') — user approval required to confirm privacy policy.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
            invariants_applied=invariants,
        )

    detector_conf = getattr(role, "detector_confidence", 1.0)
    if 0.40 <= detector_conf < 0.70 and not role.is_first_party:
        invariants.append("low_detector_confidence_abstention")
        return PolicyVerdict(
            decision=PolicyDecision.USER_APPROVAL,
            reason=f"Borderline detection confidence ({detector_conf:.2f}) — user approval required to confirm entity sensitivity.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
            invariants_applied=invariants,
        )

    if getattr(role, "is_uncertain", False) and not role.is_first_party and not role.is_public_knowledge:
        invariants.append("semantic_entropy_abstention")
        if role.entity_type in (EntityType.ORGANIZATION, EntityType.PII_OTHER):
            return PolicyVerdict(
                decision=PolicyDecision.REVIEW,
                reason=f"Uncertain contextual role ({role.entity_type.value}, entropy={getattr(role, 'semantic_uncertainty', 0.0):.2f}) — masked by default and flagged for review.",
                disclosure_allowed=True,
                precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
                invariants_applied=invariants,
            )
        if role.entity_type == EntityType.PERSON and risk_level not in (RiskLevel.CRITICAL, RiskLevel.HIGH):
            return PolicyVerdict(
                decision=PolicyDecision.USER_APPROVAL,
                reason=f"Uncertain contextual role for '{role.entity_text}' (entropy={getattr(role, 'semantic_uncertainty', 0.0):.2f}) — conservative approval required.",
                disclosure_allowed=True,
                precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
                invariants_applied=invariants,
            )

    # Public figures/facts retained ONLY when trusted or clearly verified public knowledge (and not first-party)
    if role.is_public_knowledge and not role.is_first_party:
        return PolicyVerdict(
            decision=PolicyDecision.RETAIN,
            reason="Publicly known entity with no personal ownership — retained for task accuracy.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_7_PUBLIC_AND_RISK_FALLBACK,
            invariants_applied=["verified_public_retain"],
        )

    if role.is_first_party and role.role_category == RoleCategory.PERSONAL_IDENTIFIER:
        invariants.append("first_party_privacy_mask")
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason=f"First-party personal identifier ({role.entity_type.value}) — masked to protect personal data.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
            invariants_applied=invariants,
        )

    if role.entity_type == EntityType.PII_OTHER and risk_level != RiskLevel.CRITICAL:
        invariants.append("unclassified_pii_review")
        return PolicyVerdict(
            decision=PolicyDecision.REVIEW,
            reason=f"Unclassified sensitive entity ({role.entity_type.value}, {score:.2f}) — masked by default and flagged for review.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
            invariants_applied=invariants,
        )

    if (
        role.entity_type == EntityType.ORGANIZATION
        and not role.is_public_knowledge
        and (not role.is_task_relevant or not is_trusted_prov)
        and not role.is_first_party
    ):
        invariants.append("unverified_org_review")
        return PolicyVerdict(
            decision=PolicyDecision.REVIEW,
            reason=f"Unverified organization '{role.entity_text}' is neither verified public nor task-essential — masked and flagged for review.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_6_ABSTENTION_AND_REVIEW,
            invariants_applied=invariants,
        )

    # Tier 7: Risk-Score Threshold Fallback
    if risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH):
        desc = _SEMANTIC_DESCRIPTIONS.get(
            role.entity_type,
            f"{risk_level.value} risk {role.entity_type.value}",
        )
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason=f"{desc} — masked to protect personal data ({risk_level.value} risk, {score:.2f}).",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_7_PUBLIC_AND_RISK_FALLBACK,
            invariants_applied=["high_risk_threshold_mask"],
        )

    if risk_level == RiskLevel.MEDIUM and role.is_task_relevant and not role.is_first_party and is_trusted_prov:
        return PolicyVerdict(
            decision=PolicyDecision.USER_APPROVAL,
            reason=f"Medium risk ({score:.2f}), task-relevant and not first-party — user approval required before sending.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_7_PUBLIC_AND_RISK_FALLBACK,
            invariants_applied=["medium_task_relevant_approval"],
        )

    if risk_level == RiskLevel.MEDIUM:
        return PolicyVerdict(
            decision=PolicyDecision.MASK,
            reason=f"Medium risk ({score:.2f}), not clearly task-essential — masked by default.",
            disclosure_allowed=True,
            precedence_tier=PrecedenceTier.TIER_7_PUBLIC_AND_RISK_FALLBACK,
            invariants_applied=["medium_default_mask"],
        )

    return PolicyVerdict(
        decision=PolicyDecision.RETAIN,
        reason=f"Low risk ({score:.2f}) — retained; no significant privacy concern.",
        disclosure_allowed=True,
        precedence_tier=PrecedenceTier.TIER_7_PUBLIC_AND_RISK_FALLBACK,
        invariants_applied=["low_risk_retain"],
    )

