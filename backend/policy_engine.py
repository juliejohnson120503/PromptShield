"""
Risk Assessment & Privacy Policy Engine for PromptShield AI (Phase 3).

For every entity that Phase 2 has assigned a ContextualRole, this module
computes a numeric risk score and emits a concrete masking policy decision:

  MASK            — entity must be replaced with a placeholder before sending
                    to the LLM (high privacy risk / personal credential)
  RETAIN          — entity should be kept in the outgoing prompt as-is
                    (public knowledge, or task-essential without personal risk)
  USER_APPROVAL   — borderline; surface to user for an explicit keep/mask choice
  REVIEW          — unusual or ambiguous; flag for manual inspection

The engine operates on ContextualRole objects produced by Phase 2 (context_analyzer).
It is stateless per call; the caller (PromptShieldCore) owns session state.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Any, Set
from backend.models import (
    EntityType,
    RoleCategory,
    ContextualRole,
    ContextAnalysisResult,
    SecurityLevel,
)


# ===========================================================================
# POLICY DECISION ENUM
# ===========================================================================

class PolicyDecision(str, Enum):
    """
    The action PromptShield will apply to a detected entity before the
    sanitised prompt is sent to the external LLM.
    """
    MASK          = "MASK"           # Replace with <TYPE_n> placeholder
    RETAIN        = "RETAIN"         # Pass through unchanged
    USER_APPROVAL = "USER_APPROVAL"  # Ask user before deciding
    REVIEW        = "REVIEW"         # Flag for manual scrutiny (masked by default)
    BLOCK         = "BLOCK"          # Hard policy block (prohibits transmission/release)


# ===========================================================================
# RISK LEVEL
# ===========================================================================

class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"   # Must mask; secret / credential / strong personal PII
    HIGH     = "HIGH"       # Should mask; personal identifier in risky context
    MEDIUM   = "MEDIUM"     # Context-dependent; may retain if task-relevant
    LOW      = "LOW"        # Low concern; likely public or general reference
    NONE     = "NONE"       # No privacy risk detected


# ===========================================================================
# OUTPUT MODELS
# ===========================================================================

@dataclass
class EntityPolicyResult:
    """
    Full policy verdict for a single detected entity.
    Carries the full audit trail: role inputs → risk score → decision.
    """
    entity_text:    str
    entity_type:    EntityType
    role_category:  RoleCategory
    is_first_party: bool
    is_public_knowledge: bool
    is_task_relevant: bool

    # Risk assessment
    risk_score:  float          # 0.0 (harmless) → 1.0 (critical)
    risk_level:  RiskLevel
    risk_factors: List[str]     # Human-readable explanations

    # Policy output
    decision:    PolicyDecision
    reason:      str            # Short audit-trail sentence

    # Task & Operational Relation
    value_required: bool = False
    entity_task_relation: str = "NONE"

    # Character spans (threaded from DetectedEntity via ContextualRole)
    start: int = -1
    end: int = -1
    normalized_value: str = ""
    disclosure_allowed: bool = True
    explicit_directive: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_text":       self.entity_text,
            "entity_type":       self.entity_type.value,
            "role_category":     self.role_category.value,
            "is_first_party":    self.is_first_party,
            "is_public_knowledge": self.is_public_knowledge,
            "is_task_relevant":  self.is_task_relevant,
            "value_required":    self.value_required,
            "entity_task_relation": self.entity_task_relation,
            "risk_score":        round(self.risk_score, 4),
            "risk_level":        self.risk_level.value,
            "risk_factors":      self.risk_factors,
            "decision":          self.decision.value,
            "reason":            self.reason,
            "start":             self.start,
            "end":               self.end,
            "normalized_value":  self.normalized_value,
            "disclosure_allowed": self.disclosure_allowed,
            "explicit_directive": self.explicit_directive,
        }


@dataclass
class PolicyReport:
    """
    Aggregated policy report for an entire prompt's entity set.
    Produced by the PolicyEngine and consumed by Phase 4 (semantic masking).
    """
    prompt:            str
    task_type:         str
    task_confidence:   float
    entity_policies:   List[EntityPolicyResult]
    has_insufficient_context: bool = False
    context_warning: Optional[str] = None
    security_level: str = SecurityLevel.BALANCED.value

    # Convenience views
    @property
    def entities_to_mask(self) -> List[EntityPolicyResult]:
        return [p for p in self.entity_policies
                if p.decision == PolicyDecision.MASK]

    @property
    def entities_to_retain(self) -> List[EntityPolicyResult]:
        return [p for p in self.entity_policies
                if p.decision == PolicyDecision.RETAIN]

    @property
    def entities_needing_approval(self) -> List[EntityPolicyResult]:
        return [p for p in self.entity_policies
                if p.decision == PolicyDecision.USER_APPROVAL]

    @property
    def entities_needing_review(self) -> List[EntityPolicyResult]:
        return [p for p in self.entity_policies
                if p.decision == PolicyDecision.REVIEW]

    @property
    def entities_blocked(self) -> List[EntityPolicyResult]:
        return [p for p in self.entity_policies
                if p.decision == PolicyDecision.BLOCK]

    @property
    def is_blocked(self) -> bool:
        return len(self.entities_blocked) > 0

    @property
    def block_reason(self) -> Optional[str]:
        if not self.entities_blocked:
            return None
        return "; ".join(dict.fromkeys(p.reason for p in self.entities_blocked))

    @property
    def overall_risk_level(self) -> RiskLevel:
        """Highest risk level among all evaluated entities."""
        order = [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM,
                 RiskLevel.LOW, RiskLevel.NONE]
        for level in order:
            if any(p.risk_level == level for p in self.entity_policies):
                return level
        return RiskLevel.NONE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt":           self.prompt,
            "task_type":        self.task_type,
            "task_confidence":  round(self.task_confidence, 4),
            "security_level":   self.security_level,
            "overall_risk":     self.overall_risk_level.value,
            "is_blocked":       self.is_blocked,
            "block_reason":     self.block_reason,
            "has_insufficient_context": self.has_insufficient_context,
            "context_warning":  self.context_warning,
            "entity_policies":  [p.to_dict() for p in self.entity_policies],
            "summary": {
                "total":          len(self.entity_policies),
                "mask":           len(self.entities_to_mask),
                "retain":         len(self.entities_to_retain),
                "user_approval":  len(self.entities_needing_approval),
                "review":         len(self.entities_needing_review),
                "blocked":        len(self.entities_blocked),
            },
        }


# ===========================================================================
# RISK SCORING RULES
# ===========================================================================

# Base risk scores per entity type (before context modifiers)
BASE_RISK: Dict[EntityType, float] = {
    # Critical credentials & identifiers
    EntityType.CONNECTION_STRING: 1.00,
    EntityType.API_KEY:        0.98,
    EntityType.ACCESS_TOKEN:   0.98,
    EntityType.RECOVERY_CODE:  0.98,
    EntityType.PASSWORD:       0.97,
    EntityType.CREDIT_CARD:    0.95,
    EntityType.NATIONAL_ID:    0.92,
    EntityType.PASSPORT:       0.92,
    EntityType.DRIVER_LICENSE: 0.90,
    EntityType.TAX_ID:         0.90,
    EntityType.BANK_ACCOUNT:   0.85,
    EntityType.MEDICAL_RECORD: 0.85,
    EntityType.HEALTH_INSURANCE_ID: 0.85,
    # Personal identifiers & contacts
    EntityType.DOB:            0.75,
    EntityType.ADDRESS:        0.70,
    EntityType.MAC_ADDRESS:    0.65,
    EntityType.EMAIL:          0.65,
    EntityType.PHONE:          0.60,
    EntityType.USERNAME:       0.60,
    EntityType.USER_ID:        0.55,
    EntityType.IP_ADDRESS:     0.55,
    EntityType.PII_OTHER:      0.65,
    # Configurable IDs
    EntityType.CUSTOMER_ID:    0.50,
    EntityType.ORDER_ID:       0.40,
    EntityType.TICKET_ID:      0.40,
    # Named entities
    EntityType.PERSON:         0.45,
    EntityType.ORGANIZATION:   0.25,
    EntityType.LOCATION:       0.20,
    EntityType.DATE:           0.15,
}

# Modifier weights applied on top of base risk
MODIFIER_FIRST_PARTY_BOOST  = +0.20  # "my email", "my name is" → riskier
MODIFIER_PUBLIC_KNOWLEDGE    = -0.40  # "Elon Musk", "Paris" → less risky
MODIFIER_TASK_RELEVANT       = -0.15  # Needed for the task → slight relaxation
MODIFIER_CREDENTIAL_ROLE     = +0.30  # Explicit TECHNICAL_CREDENTIAL role

# Thresholds mapping score → RiskLevel
RISK_THRESHOLDS = [
    (0.85, RiskLevel.CRITICAL),
    (0.65, RiskLevel.HIGH),
    (0.40, RiskLevel.MEDIUM),
    (0.15, RiskLevel.LOW),
    (0.00, RiskLevel.NONE),
]


def _score_to_level(score: float) -> RiskLevel:
    """Map a continuous [0,1] risk score to a discrete RiskLevel."""
    for threshold, level in RISK_THRESHOLDS:
        if score >= threshold:
            return level
    return RiskLevel.NONE


# ===========================================================================
# POLICY ENGINE
# ===========================================================================

# Entity types that must NEVER be auto-retained by in-prompt inclusion directives
HIGH_RISK_NON_RETAINABLE_TYPES = {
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


def _normalize_security_level(level: Any) -> SecurityLevel:
    if isinstance(level, SecurityLevel):
        return level
    if isinstance(level, str):
        norm = level.strip().upper()
        try:
            return SecurityLevel(norm)
        except ValueError:
            pass
    return SecurityLevel.BALANCED


class PolicyEngine:
    """
    Phase 3: Risk Assessment & Privacy Policy Engine.

    Consumes Phase 2 ContextAnalysisResult and produces a PolicyReport
    containing per-entity risk scores and MASK / RETAIN / USER_APPROVAL / REVIEW / BLOCK
    decisions ready for Phase 4 enforcement, governed by SecurityLevel
    (STRICT, BALANCED, PERMISSIVE).
    """

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        context_result: ContextAnalysisResult,
        security_level: Any = SecurityLevel.BALANCED,
        block_entity_types: Optional[Set[EntityType]] = None,
    ) -> PolicyReport:
        """
        Evaluate all entity contexts and produce a full PolicyReport.

        Args:
            context_result: Output from Phase 2 ContextAnalyzer.analyze()
            security_level: STRICT, BALANCED, or PERMISSIVE
            block_entity_types: Optional explicit entity types configured to BLOCK

        Returns:
            PolicyReport with per-entity risk scores and policy decisions.
        """
        active_level = _normalize_security_level(security_level)
        blocked_types = block_entity_types or set()

        policies: List[EntityPolicyResult] = []
        for role in context_result.entity_contexts:
            policy = self._evaluate_entity(
                role,
                security_level=active_level,
                block_entity_types=blocked_types,
            )
            policies.append(policy)

        return PolicyReport(
            prompt=context_result.prompt,
            task_type=context_result.task_type.value,
            task_confidence=context_result.task_confidence,
            entity_policies=policies,
            has_insufficient_context=getattr(context_result, "has_insufficient_context", False),
            context_warning=getattr(context_result, "context_warning", None),
            security_level=active_level.value,
        )

    # -----------------------------------------------------------------------
    # Internal per-entity evaluation
    # -----------------------------------------------------------------------

    def _evaluate_entity(
        self,
        role: ContextualRole,
        security_level: SecurityLevel = SecurityLevel.BALANCED,
        block_entity_types: Optional[Set[EntityType]] = None,
    ) -> EntityPolicyResult:
        """Compute risk score + policy decision for one entity."""
        score, factors = self._compute_risk_score(role)
        risk_level = _score_to_level(score)
        decision, reason, disclosure_allowed = self._decide_policy(
            role,
            score,
            risk_level,
            security_level=security_level,
            block_entity_types=block_entity_types,
        )

        val_req = getattr(role, "value_required", False)
        rel = getattr(role, "entity_task_relation", "NONE")
        rel_str = rel.value if hasattr(rel, "value") else str(rel)

        return EntityPolicyResult(
            entity_text=role.entity_text,
            entity_type=role.entity_type,
            role_category=role.role_category,
            is_first_party=role.is_first_party,
            is_public_knowledge=role.is_public_knowledge,
            is_task_relevant=role.is_task_relevant,
            value_required=val_req,
            entity_task_relation=rel_str,
            risk_score=score,
            risk_level=risk_level,
            risk_factors=factors,
            decision=decision,
            reason=reason,
            start=getattr(role, "start", -1),
            end=getattr(role, "end", -1),
            normalized_value=getattr(role, "normalized_value", role.entity_text),
            disclosure_allowed=disclosure_allowed,
            explicit_directive=getattr(role, "explicit_directive", None),
        )

    def _compute_risk_score(
        self, role: ContextualRole
    ) -> tuple[float, List[str]]:
        """
        Return (score, [factors]) where score ∈ [0.0, 1.0].
        Each factor is a human-readable string explaining a contributing rule.
        """
        base = BASE_RISK.get(role.entity_type, 0.50)
        score = base
        factors: List[str] = [
            f"Base risk for {role.entity_type.value}: {base:.2f}"
        ]

        # --- Context modifiers ---

        if role.role_category == RoleCategory.TECHNICAL_CREDENTIAL:
            score = min(1.0, score + MODIFIER_CREDENTIAL_ROLE)
            factors.append(
                f"Technical credential role (+{MODIFIER_CREDENTIAL_ROLE:.2f})"
            )

        if role.is_first_party:
            score = min(1.0, score + MODIFIER_FIRST_PARTY_BOOST)
            factors.append(
                f"First-party association (user's own data) (+{MODIFIER_FIRST_PARTY_BOOST:.2f})"
            )

        if role.is_public_knowledge:
            score = max(0.0, score + MODIFIER_PUBLIC_KNOWLEDGE)
            factors.append(
                f"Publicly known entity (−{abs(MODIFIER_PUBLIC_KNOWLEDGE):.2f})"
            )

        if role.is_task_relevant and not role.is_first_party:
            score = max(0.0, score + MODIFIER_TASK_RELEVANT)
            factors.append(
                f"Task-essential entity, not first-party (−{abs(MODIFIER_TASK_RELEVANT):.2f})"
            )

        score = round(min(1.0, max(0.0, score)), 4)
        return score, factors

    def _decide_policy(
        self,
        role: ContextualRole,
        score: float,
        risk_level: RiskLevel,
        security_level: SecurityLevel = SecurityLevel.BALANCED,
        block_entity_types: Optional[Set[EntityType]] = None,
    ) -> tuple[PolicyDecision, str, bool]:
        """
        Map risk score + contextual flags + directives + SecurityLevel to a PolicyDecision.
        Returns: (PolicyDecision, reason_str, disclosure_allowed_bool)

        Decision logic (ordered by priority):
        -1. Hard Policy BLOCK (adversarial policy-bypass directive or configured block_entity_types)
         0. SecurityLevel.STRICT ("Mask all PII") -> MASK all detected PII/NER entities
         1. Explicit Linguistic Directive (RETAIN vs MASK)
         2. Literal Value Required by Task -> USER_APPROVAL
         3. Technical credentials -> always MASK
         4. Insufficient / Borderline Confidence -> USER_APPROVAL (or REVIEW for PII_OTHER/generic org)
         5. SecurityLevel.PERMISSIVE ("High risk only") -> RETAIN medium/low non-credential entities
         6. Public figures / public facts -> RETAIN
         7. First-party / CRITICAL / HIGH risk -> MASK
         8. Ambiguous / unverified general entities -> REVIEW
         9. MEDIUM / LOW -> USER_APPROVAL / MASK / RETAIN
        """
        directive = getattr(role, "explicit_directive", None)
        blocked_types = block_entity_types or set()

        # Rule -1 — Hard Policy Block (adversarial bypass attempt or configured blocked type)
        if directive == "BLOCK" or role.entity_type in blocked_types:
            return (
                PolicyDecision.BLOCK,
                f"Policy BLOCK triggered for {role.entity_type.value} ({role.context_cue}) — transmission prohibited.",
                False,
            )

        # Rule 0a — SecurityLevel.STRICT ("Mask all PII"): unconditionally masks all detected entities
        if security_level == SecurityLevel.STRICT:
            is_cred = role.role_category == RoleCategory.TECHNICAL_CREDENTIAL
            allow_restore = (
                not is_cred
                and directive != "MASK"
                and role.entity_type not in HIGH_RISK_NON_RETAINABLE_TYPES
            )
            return (
                PolicyDecision.MASK,
                f"STRICT security policy: unconditionally masking {role.entity_type.value} ({risk_level.value} risk, {score:.2f}).",
                allow_restore,
            )

        # Rule 0b — Explicit Directive Handling:
        if directive == "MASK":
            return (
                PolicyDecision.MASK,
                "Explicit user directive prohibiting disclosure (must not expose) — masked to protect privacy.",
                False,
            )
        if directive == "RETAIN":
            # Authoritative PolicyEngine guard: never let in-prompt inclusion directives
            # auto-retain technical credentials, high-risk regulated/contact PII, or first-party data.
            if (
                role.role_category != RoleCategory.TECHNICAL_CREDENTIAL
                and role.entity_type not in HIGH_RISK_NON_RETAINABLE_TYPES
                and not role.is_first_party
            ):
                return (
                    PolicyDecision.RETAIN,
                    f"Explicit user directive to mention/include '{role.entity_text}' in output — retained for task accuracy.",
                    True,
                )

        # Rule 1 — Literal Value Required by Task:
        if getattr(role, "value_required", False):
            rel = getattr(role, "entity_task_relation", "TARGET_OF_ANALYSIS")
            relation_str = rel.value if hasattr(rel, "value") else str(rel)
            return (
                PolicyDecision.USER_APPROVAL,
                f"Sensitive literal value ({role.entity_type.value}) is required as {relation_str} for the requested task ({role.context_cue}) — user approval required before sending.",
                False,
            )

        # Rule 2 — Credentials are always masked, no exceptions
        if role.role_category == RoleCategory.TECHNICAL_CREDENTIAL:
            if "recovery" in role.context_cue.lower() or "maiden" in role.context_cue.lower():
                return (
                    PolicyDecision.MASK,
                    "Authentication / recovery question answer — masked to protect account security.",
                    False,
                )
            if role.entity_type == EntityType.PASSWORD:
                return (PolicyDecision.MASK, "Authentication credential — always masked.", False)
            if role.entity_type == EntityType.API_KEY:
                return (PolicyDecision.MASK, "Technical credential — always masked.", False)
            if role.entity_type == EntityType.ACCESS_TOKEN:
                return (PolicyDecision.MASK, "Technical credential (access token) — always masked.", False)
            if role.entity_type == EntityType.CONNECTION_STRING:
                return (PolicyDecision.MASK, "Credential-bearing connection string / database URI — always masked.", False)
            if role.entity_type == EntityType.RECOVERY_CODE:
                return (PolicyDecision.MASK, "Account recovery authentication credential — always masked.", False)
            return (
                PolicyDecision.MASK,
                f"Technical credential ({role.entity_type.value}) — always masked.",
                False,
            )

        # Rule 2b — SecurityLevel.PERMISSIVE ("High risk only"):
        # Retain low/medium risk non-credential, non-regulated entities; mask HIGH/CRITICAL & non-retainable PII.
        if security_level == SecurityLevel.PERMISSIVE:
            if (
                risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH)
                or role.entity_type in HIGH_RISK_NON_RETAINABLE_TYPES
            ):
                return (
                    PolicyDecision.MASK,
                    f"PERMISSIVE policy: high-risk or protected PII {role.entity_type.value} ({risk_level.value}, {score:.2f}) masked.",
                    True,
                )
            return (
                PolicyDecision.RETAIN,
                f"PERMISSIVE policy: {risk_level.value.lower()}-risk {role.entity_type.value} ({score:.2f}) retained.",
                True,
            )

        # Rule 3 — Insufficient / Isolated Prompt Context (e.g. 'rahul s7'):
        if getattr(role, "has_insufficient_context", False) and not role.is_first_party:
            return (
                PolicyDecision.USER_APPROVAL,
                f"Insufficient prompt context (isolated entity '{role.entity_text}') — user approval required to confirm privacy policy.",
                True,
            )

        # Rule 4 — Borderline Detection Confidence (0.40 <= conf < 0.70) on non-first-party entities:
        detector_conf = getattr(role, "detector_confidence", 1.0)
        if 0.40 <= detector_conf < 0.70 and not role.is_first_party:
            return (
                PolicyDecision.USER_APPROVAL,
                f"Borderline detection confidence ({detector_conf:.2f}) — user approval required to confirm entity sensitivity.",
                True,
            )

        # Rule 5 — Public figures / public facts: retain unless personally associated
        if role.is_public_knowledge and not role.is_first_party:
            return (
                PolicyDecision.RETAIN,
                "Publicly known entity with no personal ownership — retained for task accuracy.",
                True,
            )

        # Rule 6 — First-party direct personal identifiers
        if role.is_first_party and role.role_category == RoleCategory.PERSONAL_IDENTIFIER:
            return (
                PolicyDecision.MASK,
                f"First-party personal identifier ({role.entity_type.value}) — masked to protect personal data.",
                True,
            )

        # Rule 6b — Ambiguous/unverified entities flagged for REVIEW (masked by default)
        if role.entity_type == EntityType.PII_OTHER and risk_level != RiskLevel.CRITICAL:
            return (
                PolicyDecision.REVIEW,
                f"Unclassified sensitive entity ({role.entity_type.value}, {score:.2f}) — masked by default and flagged for review.",
                True,
            )
        if (
            role.entity_type == EntityType.ORGANIZATION
            and not role.is_public_knowledge
            and not role.is_task_relevant
            and not role.is_first_party
        ):
            return (
                PolicyDecision.REVIEW,
                f"Unverified organization '{role.entity_text}' is neither verified public nor task-essential — masked and flagged for review.",
                True,
            )

        # Rule 7 — Critical or high risk → mask unconditionally
        if risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH):
            SEMANTIC_DESCRIPTIONS = {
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
            desc = SEMANTIC_DESCRIPTIONS.get(
                role.entity_type,
                f"{risk_level.value} risk {role.entity_type.value}"
            )
            return (
                PolicyDecision.MASK,
                f"{desc} — masked to protect personal data ({risk_level.value} risk, {score:.2f}).",
                True,
            )

        # Rule 8 — Medium risk but task-essential and not personal → user approval
        if risk_level == RiskLevel.MEDIUM and role.is_task_relevant and not role.is_first_party:
            return (
                PolicyDecision.USER_APPROVAL,
                f"Medium risk ({score:.2f}), task-relevant and not first-party — "
                "user approval required before sending.",
                True,
            )

        # Rule 9 — Medium risk without task relevance → mask
        if risk_level == RiskLevel.MEDIUM:
            return (
                PolicyDecision.MASK,
                f"Medium risk ({score:.2f}), not clearly task-essential — masked by default.",
                True,
            )

        # Rule 10 — Low / no risk → retain
        return (
            PolicyDecision.RETAIN,
            f"Low risk ({score:.2f}) — retained; no significant privacy concern.",
            True,
        )
