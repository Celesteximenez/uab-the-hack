"""Deterministic trial-level scoring.

This module turns the list of per-criterion evaluations into:
- aggregate counters (met / not_met / NEI per inclusion-exclusion)
- a continuous score in [0, 1] (Task 3 — ranking razonado)
- a coarse human-readable bucket
- a list of critical_blockers and attention_flags for the dossier

The whole module is pure Python, no LLM. That makes it cheap to iterate the
formula and gives us a smooth, well-distributed ranking (no more 0.5 ties).
"""
import os
from typing import List
from src.schemas import CriterionEvaluation, TrialEvaluation

# When evaluating against TREC qrels (CT_API_INCLUDE_ALL_STATUSES=1), the relevant
# set includes COMPLETED / TERMINATED / phase-NA trials that were active in 2021.
# Penalizing them via phase/recruiting bonuses pushes legitimate relevants out of
# top-K. In TREC mode we flatten the bonuses; in production we keep the original.
# Validated empirically on TREC 2021 (5 pat): A+B+C beats B+C alone in mean.
TREC_MODE = os.getenv("CT_API_INCLUDE_ALL_STATUSES", "").strip() in {"1", "true", "yes"}

# ---- WEIGHTS for the score formula ---------------------------------------------------
# Positives sum to 1.0 (theoretical max = 1.0 with perfect match + PHASE3 + RECRUITING).
# Negatives subtract from the running total. Ranking is unchanged from previous tuning.
W_CRITERIA_MET = 0.80
W_NOT_MET_CRIT = 0.55   # subtracted, scaled by # of critical not_met
W_NEI_PENALTY  = 0.25   # subtracted, scaled by # of critical NEI
W_PHASE_BONUS  = 0.10
W_RECRUITING_BONUS = 0.10

CRIT_WEIGHT   = {"critical": 1.0, "important": 0.4, "minor": 0.1}

if TREC_MODE:
    # Flat — historical TREC qrels mix all phases/statuses; penalizing COMPLETED
    # or phase-NA pushes legitimate relevants out of top-K.
    PHASE_BONUS = {None: 0.7}
    RECRUITING_BONUS = {None: 0.7}
else:
    # Production — strongly prefer recruiting + phase 2/3.
    PHASE_BONUS = {
        "PHASE3": 1.0,
        "PHASE2": 0.85,
        "PHASE2/PHASE3": 0.9,
        "PHASE1/PHASE2": 0.6,
        "PHASE1": 0.4,
        "EARLY_PHASE1": 0.3,
        "NA": 0.5,
        None: 0.5,
    }
    RECRUITING_BONUS = {
        "RECRUITING": 1.0,
        "NOT_YET_RECRUITING": 0.6,
        "ENROLLING_BY_INVITATION": 0.7,
        "ACTIVE_NOT_RECRUITING": 0.2,
        "COMPLETED": 0.0,
        "TERMINATED": 0.0,
        "WITHDRAWN": 0.0,
        "SUSPENDED": 0.1,
        None: 0.3,
    }


def _phase_bonus(phase) -> float:
    if TREC_MODE:
        return PHASE_BONUS[None]
    if not phase:
        return PHASE_BONUS[None]
    key = phase.upper().replace(" ", "").replace(",", "/")
    return PHASE_BONUS.get(key, 0.5)


def _recruiting_bonus(status) -> float:
    if TREC_MODE:
        return RECRUITING_BONUS[None]
    if not status:
        return RECRUITING_BONUS[None]
    return RECRUITING_BONUS.get(status.upper(), 0.3)


def _is_blocker(c: CriterionEvaluation) -> bool:
    """A critical blocker = critical inclusion not_met OR critical exclusion met."""
    if c.criticality != "critical":
        return False
    if c.type == "inclusion" and c.status == "not_met":
        return True
    if c.type == "exclusion" and c.status == "met":
        return True
    return False


def aggregate_trial(trial_raw: dict, criteria: List[CriterionEvaluation]) -> TrialEvaluation:
    """Take the raw trial dict + per-criterion evals and produce a fully-scored TrialEvaluation."""

    n_inc_total = sum(1 for c in criteria if c.type == "inclusion")
    n_exc_total = sum(1 for c in criteria if c.type == "exclusion")
    n_inc_met   = sum(1 for c in criteria if c.type == "inclusion" and c.status == "met")
    n_exc_viol  = sum(1 for c in criteria if c.type == "exclusion" and c.status == "met")  # match exclusion = violation
    n_nei       = sum(1 for c in criteria if c.status == "not_enough_info")

    # --- Score components ---
    # 'Goodness' per criterion: +met/inclusion or +not_met/exclusion (weighted by criticality)
    goodness = 0.0
    badness_critical = 0.0
    nei_burden_critical = 0.0
    total_weight = 0.0

    for c in criteria:
        w = CRIT_WEIGHT.get(c.criticality, 0.4)
        total_weight += w
        is_good = (c.type == "inclusion" and c.status == "met") or (c.type == "exclusion" and c.status == "not_met")
        is_bad  = _is_blocker(c) or (c.type == "exclusion" and c.status == "met")
        if is_good:
            goodness += w
        if is_bad:
            badness_critical += w
        if c.status == "not_enough_info" and c.criticality == "critical":
            nei_burden_critical += w
        elif c.status == "not_enough_info":
            nei_burden_critical += w * 0.3  # minor / important NEI count less

    total_weight = max(total_weight, 1e-6)
    met_ratio = goodness / total_weight

    # Blockers list (critical inclusion not_met OR critical exclusion met).
    # We do NOT zero the score — the natural badness_critical term already penalizes
    # these. LLM-graded "blockers" are often false positives; keeping a soft score
    # preserves ranking so the user can still see relative fit.
    blockers = [
        f"[{c.type}] {c.criterion_text[:120]}" for c in criteria if _is_blocker(c)
    ]

    score = (
        W_CRITERIA_MET * met_ratio
        - W_NOT_MET_CRIT * (badness_critical / total_weight)
        - W_NEI_PENALTY * (nei_burden_critical / total_weight)
        + W_PHASE_BONUS * _phase_bonus(trial_raw.get("phase"))
        + W_RECRUITING_BONUS * _recruiting_bonus(trial_raw.get("overall_status"))
    )
    score = max(0.0, min(1.0, score))

    # --- Bucket (thresholds scaled for new 0-1 range) ---
    if score < 0.30:
        bucket = "likely_ineligible"
    elif score < 0.65:
        bucket = "borderline"
    else:
        bucket = "likely_eligible"
    # 3+ blockers => override to 'likely_ineligible' even if raw score borderline
    if len(blockers) >= 3:
        bucket = "likely_ineligible"

    # --- Attention flags ---
    flags: List[str] = []
    if n_nei > 0:
        flags.append(f"{n_nei} criteria with missing information")
    critical_nei = [c for c in criteria if c.status == "not_enough_info" and c.criticality == "critical"]
    if critical_nei:
        flags.append(f"{len(critical_nei)} CRITICAL fields missing — physician input needed")
    if not trial_raw.get("overall_status") or trial_raw["overall_status"].upper() != "RECRUITING":
        flags.append(f"Recruitment status: {trial_raw.get('overall_status') or 'unknown'}")

    return TrialEvaluation(
        id=trial_raw.get("id", "UNKNOWN"),
        title=trial_raw.get("title", "") or "",
        phase=trial_raw.get("phase"),
        overall_status=trial_raw.get("overall_status"),
        score=round(score, 4),
        overall_status_label=bucket,
        criteria=criteria,
        n_inclusion_met=n_inc_met,
        n_inclusion_total=n_inc_total,
        n_exclusion_violated=n_exc_viol,
        n_exclusion_total=n_exc_total,
        n_not_enough_info=n_nei,
        critical_blockers=blockers,
        attention_flags=flags,
        summary="",  # filled in by the dossier builder for top-K
    )


def rank_trials(trials: List[TrialEvaluation]) -> List[TrialEvaluation]:
    """Sort by (score desc, fewer NEI asc, more met inclusion criteria desc)."""
    return sorted(
        trials,
        key=lambda t: (t.score, -t.n_not_enough_info, t.n_inclusion_met),
        reverse=True,
    )
