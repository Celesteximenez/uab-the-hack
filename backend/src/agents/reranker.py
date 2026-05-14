"""LLM cross-encoder re-ranker.

After deterministic scoring produces an initial top-K ranking, this module asks
the LLM to look at the top-N candidates AS A SET and reorder them based on the
holistic clinical fit. This is the final ranking pass and only affects positions
that matter for NDCG@10.

Why this exists:
- Deterministic scoring sees each trial in isolation (per-criterion sums).
- Cross-encoder reranking sees all top-N trials TOGETHER → can compare them.
- One LLM call per patient — cheap.
"""
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from src.llm import llm, call_with_retry
from src.schemas import TrialEvaluation, PatientProfile

RERANK_TOP_N = 15   # how many positions we ask the LLM to re-order


class RankedList(BaseModel):
    ranked_nct_ids: List[str] = Field(description="Trial NCT IDs in order from most to least relevant for this patient")


parser = JsonOutputParser(pydantic_object=RankedList)


SYSTEM = """You are a senior clinical investigator reviewing the TOP candidate
clinical trials for one patient. You have already received per-criterion eligibility
analysis for each trial; your job is to RE-RANK these candidates from MOST to
LEAST clinically relevant for this specific patient.

CONSIDER (in this order of importance):
1. Disease-target fit: does the trial target the patient's primary condition (or a closely
   matching indication)? An exact-target trial beats a broader one.
2. Inclusion alignment: how many critical inclusion criteria already match? Few blockers?
3. Therapeutic relevance: does the trial intervention address the patient's clinical need
   (treatment-naïve vs heavily pretreated; recurrent vs newly diagnosed)?
4. Practicality / quality signals: phase, recruitment status, study type.
5. Critical exclusion blockers should heavily demote a trial.

IMPORTANT — output ONLY the ordered list of NCT IDs from input. Do NOT invent IDs.
Do NOT drop any. Same set, new order.

{format_instructions}
"""


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", """PATIENT PROFILE:
{patient_summary}
Primary condition: {primary_condition}
Medications: {meds}
Prior treatments: {prior}
Biomarkers: {biomarkers}

CANDIDATE TRIALS:
{candidate_block}

Re-rank ALL {n} of them from most to least relevant. Return STRICT JSON."""),
])


def _format_candidate(idx: int, t: TrialEvaluation) -> str:
    blockers = t.critical_blockers[0][:120] if t.critical_blockers else "—"
    return (
        f"{idx+1}. {t.id} | {(t.title or '')[:120]}\n"
        f"   phase={t.phase or 'NA'}  status={t.overall_status or '?'}  "
        f"score={t.score:.2f}  bucket={t.overall_status_label}\n"
        f"   inc_met={t.n_inclusion_met}/{t.n_inclusion_total}  "
        f"exc_violated={t.n_exclusion_violated}/{t.n_exclusion_total}  "
        f"NEI={t.n_not_enough_info}  blockers={len(t.critical_blockers)}\n"
        f"   blocker_example: {blockers}"
    )


def rerank_with_llm(profile: PatientProfile, trials: List[TrialEvaluation]) -> List[TrialEvaluation]:
    """Re-rank the top RERANK_TOP_N trials with one LLM call. Trials beyond that
    keep their deterministic position. Returns the full list with the new order
    applied to the top slice."""
    if len(trials) <= 2:
        return trials

    top = trials[:RERANK_TOP_N]
    tail = trials[RERANK_TOP_N:]
    candidate_block = "\n".join(_format_candidate(i, t) for i, t in enumerate(top))

    chain = prompt | llm | parser
    try:
        raw = call_with_retry(lambda: chain.invoke({
            "patient_summary": profile.raw_summary[:600],
            "primary_condition": profile.primary_condition,
            "meds": ", ".join(profile.current_medications) or "none",
            "prior": ", ".join(profile.prior_treatments) or "none",
            "biomarkers": ", ".join(profile.biomarkers) or "none",
            "candidate_block": candidate_block,
            "n": len(top),
            "format_instructions": parser.get_format_instructions(),
        }))
    except Exception as e:
        print(f"   ! Rerank LLM call failed ({type(e).__name__}); keeping deterministic order")
        return trials

    new_ids = raw.get("ranked_nct_ids", []) if isinstance(raw, dict) else []
    if not new_ids:
        print(f"   ! Rerank produced empty list; keeping deterministic order")
        return trials

    # Build new top order using LLM's ranking, but only over IDs we actually sent.
    # Any IDs the LLM hallucinated or dropped: append leftover trials in their original order.
    by_id = {t.id: t for t in top}
    new_top: List[TrialEvaluation] = []
    seen: set = set()
    for nct in new_ids:
        t = by_id.get(nct)
        if t is not None and nct not in seen:
            new_top.append(t)
            seen.add(nct)
    # Any candidates the LLM forgot, append in their original order at the end of the top slice
    for t in top:
        if t.id not in seen:
            new_top.append(t)

    print(f"   ✓ Reranked top-{len(top)} with LLM (changes: {sum(1 for a, b in zip(top, new_top) if a.id != b.id)} positions moved)")
    return new_top + tail
