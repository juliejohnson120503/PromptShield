"""
Task Classification Module for PromptShield AI (Phase 2).
Identifies the user's task intent to provide context for risk and policy decisions.
Supports 9 canonical task categories:
- GENERAL_QA
- EMAIL_GENERATION
- CODE_GENERATION
- SUMMARIZATION
- TRANSLATION
- DATA_ANALYSIS
- DOCUMENT_GENERATION
- INCIDENT_REPORT
- GENERAL_CHAT

Hybrid Architecture:
  1. Deterministic Regex Cue Scoring (high-precision intent phrases)
  2. Local Semantic Prototype Similarity (subword char 3-5 gram + word TF-IDF cosine
     similarity against curated multi-prototype exemplars per task, zero external API)
  3. Optional `context_hint` alignment
"""

import math
import re
from collections import Counter
from typing import Tuple, List, Dict, Optional
from backend.models import TaskType
from backend.semantic_task_classifier import SemanticTaskClassifier, SemanticTaskResult


# Intent patterns and keyword indicators for each task category
TASK_PATTERNS: Dict[TaskType, List[re.Pattern]] = {
    TaskType.EMAIL_GENERATION: [
        re.compile(r"(?i)\b(?:write|draft|compose|send|create|pen|put\s+together|reply\s+to|respond\s+to)\s+(?:a\s+|an\s+|the\s+)?(?:professional\s+|formal\s+|polite\s+|cordial\s+|quick\s+|follow-up\s+|internship\s+|job\s+|client\s+|vendor\s+|outreach\s+)?(?:email|e-mail|message|reply|outreach|note|line)\b"),
        re.compile(r"(?i)\b(?:email\s+(?:to|regarding|about)|cover\s+letter|cold\s+email|thanking\s+(?:them|the\s+panel|the\s+team|the\s+interviewer))\b"),
        re.compile(r"(?i)\b(?:subject\s*:\s*|dear\s+hiring\s+manager|to\s+whom\s+it\s+may\s+concern)\b"),
    ],
    TaskType.CODE_GENERATION: [
        re.compile(r"(?i)\b(?:write|generate|implement|debug|refactor|fix|optimize|review|build|parse)\s+(?:a\s+|an\s+|the\s+|this\s+)?(?:code|script|function|class|method|program|algorithm|query|api|component|bug|error|issue|app|utility|snippet|regex|routine|worker|helper|loop)\b"),
        re.compile(r"(?i)\b(?:python|javascript|typescript|java|c\+\+|golang|rust|sql|html|css|react|vue|angular|node|django|fastapi|asyncio|jsonl)\b(?:\s+(?:code|script|function|snippet|component|app|utility|queues?|files?|parser|routine))?"),
        re.compile(r"(?i)\b(?:fix\s+(?:the\s+|this\s+)?(?:state\s+update\s+)?bug|state\s+update\s+bug|syntax\s+error|stack\s*trace|runtime\s+error|exception|nullpointerexception|typeerror|valueerror|keyerror|on\s+line\s+\d+)\b"),
        re.compile(r"\b(?:def\s+\w+\(|function\s+\w+\(|SELECT\s+.+\s+FROM|public\s+class\s+\w+|import\s+\w+)\b"),
    ],
    TaskType.SUMMARIZATION: [
        re.compile(r"(?i)\b(?:summarize|summary\s+of|tldr|tl;dr|give\s+me\s+a\s+summary|brief\s+overview|condense|key\s+takeaways|bullet\s+points\s+of|executive\s+brief)\b"),
        re.compile(r"(?i)\b(?:in\s+short|in\s+a\s+nutshell|summarise|recap|distill)\b"),
    ],
    TaskType.TRANSLATION: [
        re.compile(r"(?i)\b(?:translate|translations?\s+of|localize|convert\s+.{1,40}\s+into)\b"),
        re.compile(r"(?i)\b(?:into|to|in)\s+(?:spanish|french|german|hindi|chinese|japanese|russian|italian|portuguese|arabic|english|korean|malayalam|tamil)\b"),
        re.compile(r"(?i)\b(?:spanish|french|german|hindi|chinese|japanese|russian|italian|portuguese|arabic|english|korean|malayalam|tamil)\s+(?:translation|version)\b"),
        re.compile(r"(?i)\b(?:how\s+(?:would|do)\s+(?:you|a\s+native\s+speaker(?:\s+in\s+\w+)?)\s+(?:say|phrase))\b"),
    ],
    TaskType.DATA_ANALYSIS: [
        re.compile(r"(?i)\b(?:analyze|analyse|evaluate|inspect|plot|compute)\s+(?:the\s+|this\s+)?(?:data|dataset|numbers|metrics|statistics|table|chart|trend|csv|cohort|distribution)\b"),
        re.compile(r"(?i)\b(?:calculate\s+(?:the\s+)?(?:mean|median|average|std|standard\s+deviation|correlation|variance|percentage)|regression|data\s+analysis|churn\s+trends)\b"),
    ],
    TaskType.DOCUMENT_GENERATION: [
        re.compile(r"(?i)\b(?:write|draft|create|generate|prepare)\s+(?:a\s+|an\s+)?(?:essay|resume|cv|report|contract|agreement|article|blog\s+post|proposal|story|memo|policy|specification)\b"),
    ],
    TaskType.INCIDENT_REPORT: [
        re.compile(r"(?i)\b(?:prepare|write|draft|create|generate|file|compile)\s+(?:an?\s+)?(?:incident|security|outage|postmortem|investigation|breach|failure|troubleshoot)\s+report\b"),
        re.compile(r"(?i)\b(?:incident\s+report|postmortem|root\s+cause\s+analysis|investigation\s+report)\b"),
        re.compile(r"(?i)\b(?:explain\s+the\s+incident|investigate\s+(?:the\s+)?(?:incident|order|transaction|breach|outage|crash))\b"),
    ],
    TaskType.GENERAL_QA: [
        re.compile(r"(?i)\b(?:what\s+is|who\s+is|who\s+was|where\s+is|when\s+did|why\s+did|why\s+is|how\s+does|how\s+do|how\s+can|how\s+to)\b"),
        re.compile(r"(?i)\b(?:tell\s+me\s+about|explain|describe|give\s+details\s+about|what\s+are|meaning\s+of|capital\s+of|history\s+of)\b"),
        re.compile(r"(?i)\b(?:difference\s+between|compare\s+.+\s+and)\b"),
    ],
    TaskType.GENERAL_CHAT: [
        re.compile(r"(?i)\b(?:hello|hi|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|nice\s+to\s+meet\s+you|greetings)\b"),
        re.compile(r"(?i)\b(?:my\s+name\s+is|i\s+am)\b"),
    ],
}


# Curated semantic prototype utterances per TaskType for lexical+subword TF-IDF matching
TASK_PROTOTYPES: Dict[TaskType, List[str]] = {
    TaskType.EMAIL_GENERATION: [
        "write a professional email to a recruiter regarding my job application",
        "put together a polite note thanking the hiring panel or client partner",
        "draft a polite reply to this client vendor inquiry and schedule a meeting",
        "compose a follow up outreach message to the hiring manager with subject line",
        "help me respond professionally to this customer support email thread",
    ],
    TaskType.CODE_GENERATION: [
        "write a python script or helper routine to parse jsonl logs and validate regex",
        "debug this unit loop throwing nullpointerexception or runtime exception error on line",
        "build an asynchronous worker snippet using asyncio queues or thread pools",
        "implement a fast algorithm class method or sql query in typescript",
        "refactor this api endpoint handler and add unit tests for edge cases",
    ],
    TaskType.SUMMARIZATION: [
        "turn this long meeting transcript into concise bulleted takeaways",
        "condense the research article into a short executive overview",
        "provide brief highlights and executive conclusions from this quarterly document",
        "boil down these client notes into three short paragraphs of core takeaways",
    ],
    TaskType.TRANSLATION: [
        "convert this paragraph from english into spanish or french",
        "what is the spanish or french translation of this phrase",
        "how would a native speaker phrase this greeting in idiomatic japanese or spanish",
        "translate the customer letter accurately to german preserving polite tone",
        "localize the onboarding instructions into portuguese or hindi",
    ],
    TaskType.DATA_ANALYSIS: [
        "compute mean median standard deviation and correlation on these numbers",
        "examine the spreadsheet metrics and identify quarterly revenue churn trends",
        "evaluate statistical distribution outliers and regression on the dataset",
        "interpret these sales table figures and calculate conversion rates",
    ],
    TaskType.DOCUMENT_GENERATION: [
        "create a formal consulting agreement proposal or technical specification",
        "draft an academic essay blog article or software engineer resume",
        "prepare a structured business policy memo or project charter",
        "author a detailed compliance handbook and onboarding document",
        "author a formal project report or corporate business memorandum",
    ],
    TaskType.INCIDENT_REPORT: [
        "investigate why the payment service crashed and document root cause",
        "compile a security breach postmortem timeline and remediation steps",
        "file an outage investigation report detailing affected server endpoints",
        "analyze the failed transaction incident and recommend preventive controls",
    ],
    TaskType.GENERAL_QA: [
        "who is the founder and what is the history or capital of this country",
        "explain how photosynthesis neural networks or distributed consensus works",
        "describe the difference between symmetric and asymmetric encryption",
        "tell me biographical details about a famous scientist or historical leader",
    ],
    TaskType.GENERAL_CHAT: [
        "hello good morning nice to meet you how are you doing today",
        "hey assistant let us chat casually about weekend plans",
    ],
}

_HINT_TO_TASK: Dict[str, TaskType] = {
    "email": TaskType.EMAIL_GENERATION,
    "email_generation": TaskType.EMAIL_GENERATION,
    "code": TaskType.CODE_GENERATION,
    "code_generation": TaskType.CODE_GENERATION,
    "coding": TaskType.CODE_GENERATION,
    "summarize": TaskType.SUMMARIZATION,
    "summarization": TaskType.SUMMARIZATION,
    "summary": TaskType.SUMMARIZATION,
    "translate": TaskType.TRANSLATION,
    "translation": TaskType.TRANSLATION,
    "data": TaskType.DATA_ANALYSIS,
    "data_analysis": TaskType.DATA_ANALYSIS,
    "analytics": TaskType.DATA_ANALYSIS,
    "document": TaskType.DOCUMENT_GENERATION,
    "document_generation": TaskType.DOCUMENT_GENERATION,
    "incident": TaskType.INCIDENT_REPORT,
    "incident_report": TaskType.INCIDENT_REPORT,
    "qa": TaskType.GENERAL_QA,
    "general_qa": TaskType.GENERAL_QA,
    "public_knowledge": TaskType.GENERAL_QA,
    "chat": TaskType.GENERAL_CHAT,
    "general_chat": TaskType.GENERAL_CHAT,
}


def _featurize_text(text: str) -> Counter:
    """Extract normalized word unigrams, word bigrams, and character 4-grams."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = [w for w in cleaned.split() if len(w) >= 2]
    feats: Counter = Counter()
    for w in words:
        feats[f"w:{w}"] += 1.0
    for i in range(len(words) - 1):
        feats[f"b:{words[i]}_{words[i + 1]}"] += 1.2
    compact = f" {cleaned.strip()} "
    for n in (3, 4):
        if len(compact) >= n:
            for i in range(len(compact) - n + 1):
                gram = compact[i : i + n]
                if not gram.isspace():
                    feats[f"c{n}:{gram}"] += 0.35
    return feats


class _SemanticPrototypeIndex:
    """Zero-dependency TF-IDF weighted cosine similarity index over TaskType prototypes."""

    def __init__(self, prototypes: Dict[TaskType, List[str]]) -> None:
        docs: List[Tuple[TaskType, Counter]] = []
        df: Counter = Counter()
        for task_type, texts in prototypes.items():
            for txt in texts:
                tf = _featurize_text(txt)
                docs.append((task_type, tf))
                for term in tf:
                    df[term] += 1

        n_docs = max(1, len(docs))
        self.idf: Dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.task_vectors: Dict[TaskType, List[Tuple[Dict[str, float], float]]] = {
            t: [] for t in prototypes
        }
        for task_type, tf in docs:
            vec = {term: val * self.idf[term] for term, val in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.task_vectors[task_type].append((vec, norm))

    def score(self, text: str) -> Dict[TaskType, float]:
        tf = _featurize_text(text)
        if not tf:
            return {t: 0.0 for t in self.task_vectors}
        q_vec: Dict[str, float] = {}
        for term, val in tf.items():
            idf = self.idf.get(term)
            if idf is not None:
                q_vec[term] = val * idf
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return {t: 0.0 for t in self.task_vectors}

        scores: Dict[TaskType, float] = {}
        for task_type, proto_list in self.task_vectors.items():
            best_sim = 0.0
            for p_vec, p_norm in proto_list:
                dot = sum(q_val * p_vec.get(term, 0.0) for term, q_val in q_vec.items())
                sim = dot / (q_norm * p_norm)
                if sim > best_sim:
                    best_sim = sim
            scores[task_type] = best_sim
        return scores


_SEMANTIC_INDEX = _SemanticPrototypeIndex(TASK_PROTOTYPES)


class TaskClassifier:
    """
    Hybrid task classifier combining:
      1. Deterministic regex cues (with self-intro guard against GENERAL_CHAT hijack)
      2. Local subword + word TF-IDF prototype cosine similarity
      3. Neural zero-shot multi-task semantic classification (via shared GLiNER2 DeBERTa-v2)
      4. Calibrated uncertainty estimation and optional caller context_hint
    """

    def __init__(self, use_neural: bool = True) -> None:
        self._semantic_index = _SEMANTIC_INDEX
        self._use_neural = use_neural
        self._neural_classifier = SemanticTaskClassifier(use_neural=use_neural)

    def _resolve_hint_task(self, context_hint: Optional[str]) -> Optional[TaskType]:
        if not context_hint or not context_hint.strip():
            return None
        norm = context_hint.strip().lower().replace("-", "_").replace(" ", "_")
        if norm in _HINT_TO_TASK:
            return _HINT_TO_TASK[norm]
        try:
            return TaskType(context_hint.strip().upper())
        except ValueError:
            return None

    def _compute_symbolic_scores(
        self, cleaned: str, context_hint: Optional[str] = None
    ) -> Tuple[Dict[TaskType, float], Dict[TaskType, List[str]], Optional[TaskType], TaskType, float]:
        scores: Dict[TaskType, float] = {t: 0.0 for t in TaskType}
        detected_cues: Dict[TaskType, List[str]] = {t: [] for t in TaskType}

        # 1. Deterministic regex pattern scoring
        for task_type, patterns in TASK_PATTERNS.items():
            for idx, pattern in enumerate(patterns):
                matches = pattern.findall(cleaned)
                if matches:
                    weight = 3.0 if task_type in (
                        TaskType.EMAIL_GENERATION,
                        TaskType.CODE_GENERATION,
                        TaskType.TRANSLATION,
                        TaskType.SUMMARIZATION,
                        TaskType.INCIDENT_REPORT,
                    ) else 2.0
                    # Do not let a self-intro ('My name is...' / 'I am...') alone score
                    # as GENERAL_CHAT with heavy weight when downstream patterns appear.
                    if task_type == TaskType.GENERAL_CHAT and idx == 1:
                        weight = 0.6
                    scores[task_type] += weight * len(matches)
                    detected_cues[task_type].append(pattern.pattern)

        # 2. Local semantic prototype cosine similarity
        sem_input = f"{cleaned} {context_hint}".strip() if context_hint else cleaned
        sem_scores = self._semantic_index.score(sem_input)
        best_sem_task = max(sem_scores, key=lambda t: sem_scores[t])
        best_sem_score = sem_scores[best_sem_task]

        for t, sim in sem_scores.items():
            if sim >= 0.10:
                scores[t] += sim * 4.5
                if sim >= 0.14:
                    detected_cues[t].append(f"semantic_similarity:{sim:.3f}")

        # Suppress weak GENERAL_CHAT self-intro score when any substantive task matched
        non_chat_peak = max((v for k, v in scores.items() if k != TaskType.GENERAL_CHAT), default=0.0)
        if non_chat_peak >= 1.2 and scores[TaskType.GENERAL_CHAT] < 2.0:
            scores[TaskType.GENERAL_CHAT] *= 0.25

        # 3. Optional caller-supplied context_hint boost
        hint_task = self._resolve_hint_task(context_hint)
        if hint_task is not None:
            scores[hint_task] += 2.5
            detected_cues[hint_task].append(f"context_hint:{hint_task.value}")

        return scores, detected_cues, hint_task, best_sem_task, best_sem_score

    def classify_detailed(
        self, prompt: str, context_hint: Optional[str] = None
    ) -> SemanticTaskResult:
        """
        Return full SemanticTaskResult with fine-grained 15-class intent,
        discourse/authorship probabilities, entropy, margin, and uncertainty flag.
        """
        cleaned = prompt.strip()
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

        scores, detected_cues, hint_task, best_sem_task, best_sem_score = self._compute_symbolic_scores(
            cleaned, context_hint=context_hint
        )

        # Neural-symbolic fusion when neural semantic engine is active
        if self._use_neural:
            result = self._neural_classifier.predict(
                cleaned, scores, detected_cues, hint_task=hint_task
            )
            if result.source == "hybrid_neural":
                return result

        # Symbolic + TF-IDF deterministic fallback
        best_task = max(scores, key=lambda t: scores[t])
        best_score = scores[best_task]

        if best_score >= 1.5 or (best_score > 0 and any("semantic_similarity:" not in c for c in detected_cues[best_task])):
            confidence = min(0.95, 0.65 + 0.08 * best_score)
            return SemanticTaskResult(
                task_type=best_task,
                semantic_intent=best_task.value.lower(),
                confidence=round(confidence, 4),
                cues=detected_cues[best_task],
                entropy=0.25,
                margin=0.40,
                is_uncertain=False,
                source="tfidf_symbolic",
            )

        if best_sem_score >= 0.12 and best_sem_task != TaskType.GENERAL_CHAT:
            confidence = min(0.88, 0.58 + best_sem_score)
            return SemanticTaskResult(
                task_type=best_sem_task,
                semantic_intent=best_sem_task.value.lower(),
                confidence=round(confidence, 4),
                cues=[f"semantic_similarity:{best_sem_score:.3f}"],
                entropy=0.45,
                margin=0.20,
                is_uncertain=False,
                source="tfidf_symbolic",
            )

        if "?" in cleaned:
            return SemanticTaskResult(
                task_type=TaskType.GENERAL_QA,
                semantic_intent="question_answering",
                confidence=0.70,
                cues=["question_mark_structure"],
                entropy=0.50,
                margin=0.15,
                is_uncertain=False,
                source="tfidf_symbolic",
            )

        if best_sem_score >= 0.10:
            confidence = min(0.85, 0.58 + best_sem_score)
            return SemanticTaskResult(
                task_type=best_sem_task,
                semantic_intent=best_sem_task.value.lower(),
                confidence=round(confidence, 4),
                cues=[f"semantic_similarity:{best_sem_score:.3f}"],
                entropy=0.55,
                margin=0.12,
                is_uncertain=True,
                source="tfidf_symbolic",
            )

        return SemanticTaskResult(
            task_type=TaskType.GENERAL_CHAT,
            semantic_intent="AMBIGUOUS",
            confidence=0.55,
            cues=["fallback_conversational"],
            entropy=0.85,
            margin=0.05,
            is_uncertain=True,
            source="tfidf_symbolic",
        )

    def classify(
        self, prompt: str, context_hint: Optional[str] = None
    ) -> Tuple[TaskType, float, List[str]]:
        """
        Evaluate prompt and optional context_hint, returning
        (TaskType, confidence, matching_cues).
        """
        res = self.classify_detailed(prompt, context_hint=context_hint)
        return res.task_type, res.confidence, res.cues
