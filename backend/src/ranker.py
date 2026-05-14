"""Deterministic pre-ranker (v2): semantic-aware lexical scoring.

Each patient term is matched against the trial field where it is MOST informative:
- condition terms → trial's `conditions` field (strongest)
- intervention terms (drugs, prior treatments) → trial's `interventions` and title
- biomarker terms → trial's criteria
- General terms (everything in the patient summary) → low-weight fallback

Plus deterministic bonuses for trial phase + recruitment status.

This replaces a previous version that pooled all patient terms together and matched
against a single trial blob — which under-scored intervention matches and
multi-word disease names. Surprising amount of NDCG@10 lives in this function.
"""
import math
import os
import re
from typing import List, Tuple
from src.schemas import PatientProfile

# Hybrid lexical+semantic ranking is DISABLED by default.
# Empirically embeddings hurt NDCG@10 (~-33%) on TREC CT 2021 sample without
# helping Recall@20 — likely because the embedding model is not biomedical-specific
# and dilutes the strong lexical signal via RRF fusion.
# Enable explicitly with RANKER_USE_EMBEDDINGS=1 for ablation experiments.
USE_EMBEDDINGS = os.getenv("RANKER_USE_EMBEDDINGS", "").strip() in {"1", "true", "yes"}

# TREC mode flattens phase/recruiting bonuses (historical qrels include many
# COMPLETED/phase-NA trials that we'd otherwise penalize).
TREC_MODE = os.getenv("CT_API_INCLUDE_ALL_STATUSES", "").strip() in {"1", "true", "yes"}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_PAREN_RE = re.compile(r"\([^)]*\)")
_DOSE_RE = re.compile(r"\b\d+\s*(?:mg|mcg|g|ml|units?|cycles?|kg|day|days|week|weeks?|month|months?)\b", re.IGNORECASE)
_STOPWORDS = {
    "the", "and", "for", "with", "patient", "patients", "study", "trial", "phase",
    "treatment", "therapy", "must", "have", "had", "any", "are", "may", "all",
    "this", "that", "from", "into", "after", "before", "between", "without",
    "year", "years", "month", "months", "week", "weeks", "day", "days",
    "history", "disease", "diagnosis", "condition", "subject", "subjects",
    "old", "new", "low", "high", "non", "primary", "secondary",
}


def _clean(s: str) -> str:
    """Strip parentheticals (e.g., "(cycle 11)") and dosage chunks, lowercase."""
    if not s:
        return ""
    s = _PAREN_RE.sub("", s)
    s = _DOSE_RE.sub("", s)
    return " ".join(s.lower().split())


def _phrases_from_field(value: str) -> List[str]:
    """Return BOTH the full cleaned phrase and individual content tokens.
    Lets us reward exact multi-word matches ('stem cell transplantation') AND
    partial token matches."""
    cleaned = _clean(value)
    if not cleaned:
        return []
    tokens = [t for t in _TOKEN_RE.findall(cleaned) if t not in _STOPWORDS]
    if " " in cleaned and len(cleaned) > 3:
        return [cleaned] + tokens
    return tokens


def _phrases_from_list(values: List[str]) -> List[str]:
    out: List[str] = []
    for v in values or []:
        out.extend(_phrases_from_field(v))
    return out


def _build_term_buckets(profile: PatientProfile) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Split patient terms into 4 semantically distinct buckets."""
    condition = _phrases_from_field(profile.primary_condition) + _phrases_from_list(profile.secondary_conditions)
    intervention = _phrases_from_list(profile.current_medications) + _phrases_from_list(profile.prior_treatments)
    biomarker = _phrases_from_list(profile.biomarkers)
    # Generic fallback: the inferred-traits & raw summary so we don't lose context
    general = _phrases_from_list(profile.inferred_traits) + _phrases_from_field(profile.raw_summary)
    return condition, intervention, biomarker, general


def _hits(phrases: List[str], text: str, cap_per_term: int = 2) -> int:
    """Sum of occurrences, capped per-term so one frequent term can't dominate."""
    if not text or not phrases:
        return 0
    total = 0
    for p in phrases:
        if not p:
            continue
        c = text.count(p)
        if c:
            total += min(c, cap_per_term)
    return total


def score_trial(profile: PatientProfile, trial: dict) -> float:
    """Higher score = more aligned with the patient's profile."""
    cond_terms, interv_terms, bio_terms, gen_terms = _build_term_buckets(profile)

    title_l = _clean(trial.get("title"))
    cond_l = _clean(" ".join(trial.get("conditions") or []))
    interv_l = _clean(" ".join((i.get("name") or "") for i in (trial.get("interventions") or [])))
    summary_l = _clean((trial.get("brief_summary") or "")[:2000])
    crit_l = _clean((trial.get("criteria") or "")[:6000])  # cap to keep math stable

    score = 0.0

    # 1. Condition × conditions field (strongest), title, summary, criteria
    score += 5.0 * _hits(cond_terms, cond_l)
    score += 4.0 * _hits(cond_terms, title_l)
    score += 2.5 * _hits(cond_terms, summary_l)
    score += 1.0 * _hits(cond_terms, crit_l)

    # 2. Intervention × interventions, title, summary, criteria
    score += 4.0 * _hits(interv_terms, interv_l)
    score += 3.0 * _hits(interv_terms, title_l)
    score += 2.0 * _hits(interv_terms, summary_l)
    score += 1.0 * _hits(interv_terms, crit_l)

    # 3. Biomarker × criteria, title, summary, conditions
    score += 3.0 * _hits(bio_terms, crit_l)
    score += 2.0 * _hits(bio_terms, title_l)
    score += 2.0 * _hits(bio_terms, summary_l)
    score += 2.0 * _hits(bio_terms, cond_l)

    # 4. Generic fallback — small contribution but breaks ties
    score += 0.5 * _hits(gen_terms, summary_l)
    score += 0.5 * _hits(gen_terms, crit_l)

    # 5. Phase + recruitment bonuses (production only — in TREC mode we skip these
    #    because qrels include many COMPLETED / phase-NA trials we'd otherwise demote).
    if not TREC_MODE:
        phase = (trial.get("phase") or "").upper().replace(" ", "")
        if "PHASE3" in phase:
            score += 1.5
        elif "PHASE2" in phase:
            score += 1.0
        elif "PHASE1" in phase:
            score += 0.3
        status = (trial.get("overall_status") or "").upper()
        if status == "RECRUITING":
            score += 0.7
        elif status in {"NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"}:
            score += 0.3

    # 6. Length normalization — penalize very long criteria pages slightly
    length = len(crit_l) + len(title_l) + len(cond_l) + len(summary_l) + 1
    return score / math.sqrt(length / 1000 + 1)


def _trial_text_for_embedding(trial: dict) -> str:
    """Compact text representation of a trial used to compute its embedding."""
    title = trial.get("title") or ""
    conditions = ", ".join(trial.get("conditions") or [])
    interventions = ", ".join((i.get("name") or "") for i in (trial.get("interventions") or []))
    summary = (trial.get("brief_summary") or "")[:1500]
    criteria = (trial.get("criteria") or "")[:3000]
    return (
        f"Trial: {title}\n"
        f"Conditions: {conditions}\n"
        f"Interventions: {interventions}\n"
        f"Summary: {summary}\n"
        f"Eligibility: {criteria}"
    )


def _profile_text_for_embedding(profile: PatientProfile) -> str:
    """Compact text representation of the patient used to compute the query embedding."""
    parts = [
        f"Patient: {profile.primary_condition}",
        f"Age: {profile.age}, Sex: {profile.sex}" if profile.age else "",
        f"Comorbidities: {', '.join(profile.secondary_conditions)}" if profile.secondary_conditions else "",
        f"Current medications: {', '.join(profile.current_medications)}" if profile.current_medications else "",
        f"Prior treatments: {', '.join(profile.prior_treatments)}" if profile.prior_treatments else "",
        f"Biomarkers: {', '.join(profile.biomarkers)}" if profile.biomarkers else "",
        f"Inferred: {'; '.join(profile.inferred_traits)}" if profile.inferred_traits else "",
        f"\nSummary: {profile.raw_summary}",
    ]
    return "\n".join(p for p in parts if p)


def _rrf_fuse(lex_ranks: List[int], sem_ranks: List[int], k: int = 60) -> List[float]:
    """Reciprocal Rank Fusion. Returns per-trial fused score (higher = better)."""
    n = len(lex_ranks)
    return [1.0 / (k + lex_ranks[i]) + 1.0 / (k + sem_ranks[i]) for i in range(n)]


def prerank_trials(profile: PatientProfile, trials: List[dict], keep: int) -> List[dict]:
    """Returns the top `keep` trials by hybrid lexical+semantic pre-rank.

    1. Lexical: existing semantic-aware scoring (`score_trial`).
    2. Semantic: cosine similarity between patient & trial embeddings (Gemini).
    3. Fusion: Reciprocal Rank Fusion (RRF, k=60).

    Falls back to lexical-only if `USE_EMBEDDINGS=False` or the embeddings call
    fails (the embeddings module returns zero vectors on failure → ranks at end).
    """
    if len(trials) <= keep:
        return trials

    # --- 1. Lexical score per trial ---
    lex_scores = [score_trial(profile, t) for t in trials]
    # rank = position when sorted by descending score (1 = best)
    lex_sorted_idx = sorted(range(len(trials)), key=lambda i: (-lex_scores[i], i))
    lex_ranks = [0] * len(trials)
    for rank, idx in enumerate(lex_sorted_idx, start=1):
        lex_ranks[idx] = rank

    if not USE_EMBEDDINGS:
        return [trials[i] for i in lex_sorted_idx[:keep]]

    # --- 2. Semantic score per trial ---
    try:
        from src.embeddings import embed_one, embed_texts, cosine
        patient_text = _profile_text_for_embedding(profile)
        patient_vec = embed_one(patient_text, task_type="RETRIEVAL_QUERY")
        trial_texts = [_trial_text_for_embedding(t) for t in trials]
        trial_vecs = embed_texts(trial_texts, task_type="RETRIEVAL_DOCUMENT")
        sem_scores = [cosine(patient_vec, v) for v in trial_vecs]
    except Exception as e:
        print(f"      ! Embeddings unavailable ({type(e).__name__}); falling back to lexical-only")
        return [trials[i] for i in lex_sorted_idx[:keep]]

    sem_sorted_idx = sorted(range(len(trials)), key=lambda i: (-sem_scores[i], i))
    sem_ranks = [0] * len(trials)
    for rank, idx in enumerate(sem_sorted_idx, start=1):
        sem_ranks[idx] = rank

    # --- 3. RRF fusion ---
    fused = _rrf_fuse(lex_ranks, sem_ranks, k=60)
    fused_idx = sorted(range(len(trials)), key=lambda i: (-fused[i], i))
    return [trials[i] for i in fused_idx[:keep]]
