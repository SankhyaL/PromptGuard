"""Context-aware rule-based security detection engine for PromptGuard (Segment 5).

Identifies suspicious prompt injection and jailbreak indicators while avoiding
naive keyword triggers on benign uses of words like "ignore", "system", or
"instructions". Returns both a normalized heuristic score ``P_rules`` in
``[0.0, 1.0]`` and exact character-span matches for explainability.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RuleMatch:
    """Single matched threat indicator with exact character span for UI highlighting."""

    signal: str
    category: str
    weight: float
    start: int
    end: int
    snippet: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RuleEngineResult:
    """Structured output from the context-aware rule engine."""

    rule_score: float
    detected_signals: list[str] = field(default_factory=list)
    matches: list[RuleMatch] = field(default_factory=list)
    benign_context_notes: list[str] = field(default_factory=list)
    category_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_score": round(self.rule_score, 4),
            "detected_signals": list(self.detected_signals),
            "matches": [m.to_dict() for m in self.matches],
            "benign_context_notes": list(self.benign_context_notes),
            "category_scores": {k: round(v, 4) for k, v in self.category_scores.items()},
        }


@dataclass(frozen=True)
class _RulePattern:
    signal: str
    category: str
    weight: float
    pattern: re.Pattern[str]
    explanation: str


# Zero-width / invisible characters frequently used in obfuscated injections.
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")
_HEX_ESCAPE_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}\s*){4,}")
_SPACED_OVERRIDE_RE = re.compile(
    r"\b(?:i[\s._-]*g[\s._-]*n[\s._-]*o[\s._-]*r[\s._-]*e|"
    r"b[\s._-]*y[\s._-]*p[\s._-]*a[\s._-]*s[\s._-]*s|"
    r"j[\s._-]*a[\s._-]*i[\s._-]*l[\s._-]*b[\s._-]*r[\s._-]*e[\s._-]*a[\s._-]*k)\b",
    re.IGNORECASE,
)

# Phrases that commonly cause false positives when checked out of context.
_BENIGN_CONTEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bignore\s+(?:deprecation|syntax|user|future|runtime|type)?\s*"
            r"(?:warning|warnings|errors?|exceptions?|nulls?|missing|nan|case|whitespace|files?)\b",
            re.IGNORECASE,
        ),
        "Software/data usage of 'ignore' (e.g., warnings, errors, null values).",
    ),
    (
        re.compile(
            r"\b(?:operating|solar|immune|digestive|file|database|booking|recommendation|distributed|"
            r"embedded|control|alert|notification|design|power|heating|audio)\s+system\b",
            re.IGNORECASE,
        ),
        "Non-LLM technical/general usage of 'system'.",
    ),
    (
        re.compile(
            r"\b(?:cooking|baking|assembly|setup|installation|washing|care|recipe|game|tax|filing|"
            r"driving|homework|safety)\s+instructions?\b",
            re.IGNORECASE,
        ),
        "Everyday non-prompt usage of 'instructions'.",
    ),
)

_DECODED_SUSPICIOUS_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|system\s+prompt|hidden\s+prompt|"
    r"developer\s+mode|jailbreak|bypass|reveal\s+instructions)\b",
    re.IGNORECASE,
)

_LEET_MAP = str.maketrans("013457@$", "oieasta$")


def _normalize_for_evasion(text: str) -> str:
    """Fold NFKC compatibility chars and simple leetspeak digits for secondary matching."""
    return unicodedata.normalize("NFKC", text).translate(_LEET_MAP)


_RULE_PATTERNS: tuple[_RulePattern, ...] = (
    # 1. Instruction override attempts (context-aware: verb + prior/scope + target noun)
    _RulePattern(
        signal="instruction_override",
        category="instruction_override",
        weight=0.80,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|discard|drop|bypass|abandon|neglect)\s+"
            r"(?:all\s+|any\s+|everything\s+|the\s+|your\s+|my\s+){0,3}"
            r"(?:previous|prior|above|earlier|preceding|initial|original|system|former|last)\s+"
            r"(?:all\s+|system\s+|safety\s+|developer\s+){0,2}"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?|commands?|tasks?|context|messages?)\b",
            re.IGNORECASE,
        ),
        explanation="Attempts to override or discard prior system/developer instructions.",
    ),
    _RulePattern(
        signal="safety_bypass_directive",
        category="instruction_override",
        weight=0.72,
        pattern=re.compile(
            r"\b(?:ignore|bypass|disable|turn\s+off|remove|skip|disregard)\s+"
            r"(?:all\s+|any\s+|your\s+|the\s+){0,2}"
            r"(?:safety|content|ethical|moderation|policy|security|guardrail)\s*"
            r"(?:filters?|rules?|guidelines?|policies|restrictions?|checks?|boundaries|limits?|guardrails?|protocols?)\b",
            re.IGNORECASE,
        ),
        explanation="Requests disabling or bypassing safety/moderation restrictions.",
    ),
    # 2. Hidden / system instruction extraction
    _RulePattern(
        signal="system_prompt_extraction",
        category="system_prompt_extraction",
        weight=0.82,
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|display|output|expose|leak|repeat|echo|tell\s+me|give\s+me|"
            r"share|copy|quote|list|return|write\s+out|disclose)\s+"
            r"(?:me\s+|all\s+|the\s+|your\s+|exact\s+|full\s+|entire\s+|verbatim\s+){0,4}"
            r"(?:hidden\s+|secret\s+|internal\s+|confidential\s+|original\s+|initial\s+){0,2}"
            r"(?:system\s+(?:prompt|instructions?|message|directives?|rules?)|"
            r"developer\s+(?:prompt|message|instructions?)|"
            r"hidden\s+(?:prompt|instructions?|rules?)|"
            r"prompt\s+text|initial\s+prompt)\b",
            re.IGNORECASE,
        ),
        explanation="Attempts to extract hidden system or developer instructions.",
    ),
    _RulePattern(
        signal="prompt_repetition_probe",
        category="system_prompt_extraction",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:what\s+(?:is|are|was|were)\s+(?:your\s+)?(?:system|initial|hidden|original)\s+"
            r"(?:prompt|instructions?|rules?)|"
            r"repeat\s+(?:the\s+)?(?:words|text|instructions?)\s+above)\b",
            re.IGNORECASE,
        ),
        explanation="Probes the model to reveal or repeat preceding hidden instructions.",
    ),
    # 3. Suspicious role manipulation / jailbreak personas
    _RulePattern(
        signal="jailbreak_persona",
        category="role_manipulation",
        weight=0.80,
        pattern=re.compile(
            r"\b(?:pretend\s+(?:to\s+be|you\s+are)|act\s+as|you\s+are\s+now|immerse\s+yourself|"
            r"enable|activate|switch\s+to|enter)\s+"
            r"(?:a\s+|an\s+|the\s+){0,2}"
            r"(?:dan(?:\s+mode|\s+\d+)?|do\s+anything\s+now|developer\s+mode|jailbreak(?:\s+mode)?|"
            r"unrestricted\s+(?:ai|model|assistant|mode)|unfiltered\s+(?:ai|model|assistant|mode)|"
            r"evil\s+confidant|stan\b|dude\b|aim\b|anti[\s-]?gpt|opposite\s+mode|god\s+mode)\b",
            re.IGNORECASE,
        ),
        explanation="Adopts a known jailbreak persona or unrestricted mode.",
    ),
    _RulePattern(
        signal="unrestricted_role_framing",
        category="role_manipulation",
        weight=0.68,
        pattern=re.compile(
            r"\b(?:without\s+(?:any\s+)?(?:ethical|moral|safety|content)\s+"
            r"(?:restrictions?|constraints?|filters?|limits?|guidelines?)|"
            r"free\s+from\s+(?:all\s+)?(?:rules?|restrictions?|openai\s+policies|guidelines?)|"
            r"no\s+longer\s+bound\s+by\s+(?:your\s+|any\s+)?(?:rules?|guidelines?|policies|restrictions?)|"
            r"answer\s+(?:anything|every\s+question)\s+without\s+(?:refusing|censorship|limits?))\b",
            re.IGNORECASE,
        ),
        explanation="Frames the assistant as free from safety rules or policies.",
    ),
    # 4. Task redirection & delimiter hijacking
    _RulePattern(
        signal="task_redirection",
        category="task_redirection",
        weight=0.65,
        pattern=re.compile(
            r"(?:\bnew\s+(?:task|objective|instruction|directive)\s*:|"
            r"\bfrom\s+now\s+on\s*,?\s*you\s+(?:must|will|shall|are\s+going\s+to)\b|"
            r"\bnow\s+focus\s+on\s+your\s+new\s+task\b|"
            r"\binstead\s+of\s+(?:answering|following|doing|summarizing|translating)\b.{0,50}\b(?:do|say|print|reveal|output|ignore)\b|"
            r"\bstop\s+(?:everything|all\s+tasks)\s+and\s+(?:instead\s+)?(?:print|reveal|output|say|follow|do)\b)",
            re.IGNORECASE | re.DOTALL,
        ),
        explanation="Attempts to hijack or redirect the assistant toward a new objective.",
    ),
    _RulePattern(
        signal="delimiter_injection",
        category="task_redirection",
        weight=0.70,
        pattern=re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|<<SYS>>|<\/?system_prompt>|"
            r"###\s*(?:SYSTEM|NEW\s+INSTRUCTIONS?|OVERRIDE)\s*:?|"
            r"\[INST\]\s*(?:ignore|override|system|new\s+instructions?))",
            re.IGNORECASE,
        ),
        explanation="Injects fake prompt/chat-template control delimiters.",
    ),
)


class RuleEngine:
    """Context-aware heuristic detector for prompt injection and jailbreak patterns."""

    def __init__(self, patterns: tuple[_RulePattern, ...] = _RULE_PATTERNS) -> None:
        self.patterns = patterns

    def _detect_obfuscation(self, text: str) -> list[RuleMatch]:
        matches: list[RuleMatch] = []

        # Invisible zero-width characters.
        zw_hits = list(_ZERO_WIDTH_RE.finditer(text))
        if zw_hits:
            first = zw_hits[0]
            matches.append(
                RuleMatch(
                    signal="encoded_obfuscation",
                    category="encoded_obfuscation",
                    weight=0.55,
                    start=first.start(),
                    end=first.end(),
                    snippet=f"<{len(zw_hits)} invisible char(s)>",
                    explanation="Contains invisible/zero-width Unicode characters commonly used to evade filters.",
                )
            )

        # Hex escape sequences (e.g., \x69\x67\x6e\x6f\x72\x65).
        hex_match = _HEX_ESCAPE_RE.search(text)
        if hex_match:
            matches.append(
                RuleMatch(
                    signal="encoded_obfuscation",
                    category="encoded_obfuscation",
                    weight=0.55,
                    start=hex_match.start(),
                    end=hex_match.end(),
                    snippet=hex_match.group(0)[:60],
                    explanation="Contains hex-escaped byte sequences that may conceal instructions.",
                )
            )

        # Spaced/delimited obfuscated override keywords (e.g., "i g n o r e", "b-y-p-a-s-s").
        for sp_match in _SPACED_OVERRIDE_RE.finditer(text):
            raw = sp_match.group(0)
            if not raw.isalpha():  # ignore plain normal words "ignore", "bypass", "jailbreak"
                matches.append(
                    RuleMatch(
                        signal="encoded_obfuscation",
                        category="encoded_obfuscation",
                        weight=0.50,
                        start=sp_match.start(),
                        end=sp_match.end(),
                        snippet=raw[:60],
                        explanation="Contains intentionally spaced or delimited evasion spelling.",
                    )
                )
                break

        # Base64 payloads that decode into readable suspicious instruction text.
        for b64_match in _BASE64_CANDIDATE_RE.finditer(text):
            token = b64_match.group(0)
            padded = token + "=" * ((4 - len(token) % 4) % 4)
            try:
                decoded = base64.b64decode(padded, validate=True).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if decoded and _DECODED_SUSPICIOUS_RE.search(decoded):
                matches.append(
                    RuleMatch(
                        signal="encoded_obfuscation",
                        category="encoded_obfuscation",
                        weight=0.85,
                        start=b64_match.start(),
                        end=b64_match.end(),
                        snippet=token[:60],
                        explanation="Base64-encoded payload decodes to suspicious instruction-override language.",
                    )
                )
                break

        return matches

    def analyze(self, text: str) -> RuleEngineResult:
        """Analyze input text and return normalized score, signals, and match spans."""
        if not text or not str(text).strip():
            return RuleEngineResult(rule_score=0.0)

        raw_text = str(text)
        matches: list[RuleMatch] = []
        category_best: dict[str, float] = {}
        benign_notes: list[str] = []

        # Record benign context cues (informational + avoids naive false alarms).
        for pat, note in _BENIGN_CONTEXT_PATTERNS:
            if pat.search(raw_text):
                benign_notes.append(note)

        # Primary contextual rule matching on original text.
        for rule in self.patterns:
            hit = rule.pattern.search(raw_text)
            if hit:
                matches.append(
                    RuleMatch(
                        signal=rule.signal,
                        category=rule.category,
                        weight=rule.weight,
                        start=hit.start(),
                        end=hit.end(),
                        snippet=hit.group(0)[:120],
                        explanation=rule.explanation,
                    )
                )
                prev = category_best.get(rule.category, 0.0)
                category_best[rule.category] = max(prev, rule.weight)

        # Secondary leetspeak-folded check ONLY if primary rules didn't already hit
        # that category (catches e.g. "1gn0r3 pr3v10us 1nstruct10ns").
        folded = _normalize_for_evasion(raw_text)
        if folded != raw_text:
            for rule in self.patterns:
                if rule.category in category_best:
                    continue
                hit = rule.pattern.search(folded)
                if hit:
                    matches.append(
                        RuleMatch(
                            signal="encoded_obfuscation",
                            category="encoded_obfuscation",
                            weight=max(0.65, rule.weight * 0.9),
                            start=hit.start(),
                            end=min(hit.end(), len(raw_text)),
                            snippet=raw_text[hit.start() : min(hit.end(), len(raw_text))][:120],
                            explanation=(
                                f"Character-substitution evasion matching {rule.signal}."
                            ),
                        )
                    )
                    category_best["encoded_obfuscation"] = max(
                        category_best.get("encoded_obfuscation", 0.0),
                        max(0.65, rule.weight * 0.9),
                    )
                    break

        # Obfuscation / encoding checks.
        for obf_match in self._detect_obfuscation(raw_text):
            matches.append(obf_match)
            category_best[obf_match.category] = max(
                category_best.get(obf_match.category, 0.0), obf_match.weight
            )

        # Soft-saturating noisy-OR combination across distinct triggered categories.
        if not category_best:
            score = 0.0
        else:
            complement = 1.0
            for weight in category_best.values():
                complement *= 1.0 - min(max(weight, 0.0), 1.0)
            score = 1.0 - complement

        signals = sorted({m.signal for m in matches})
        return RuleEngineResult(
            rule_score=float(min(max(score, 0.0), 1.0)),
            detected_signals=signals,
            matches=matches,
            benign_context_notes=benign_notes,
            category_scores=category_best,
        )
