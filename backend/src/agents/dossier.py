"""Dossier builder.

For each Top-K trial, produces a pre-screening dossier (Task 5).
- Most fields are deterministic (no LLM).
- The narrative `summary` is a single LLM call per dossier (cheap, ~K=5 trials max).
"""
from typing import List
from langchain_core.prompts import ChatPromptTemplate

from src.llm import llm, call_with_retry
from src.schemas import TrialEvaluation, TrialDossier, PatientProfile


SUMMARY_SYSTEM = """You are writing a 3-4 sentence pre-screening summary for a
physician reviewing one clinical trial for one patient.

INCLUDE:
- Why this patient looks like a fit (1 sentence).
- Most important MET criteria (1 sentence).
- Critical missing information or borderline criteria (1 sentence).
- Recruitment status / phase context (1 sentence).

Be terse, professional, no markdown, no bullet points. English."""


summary_prompt = ChatPromptTemplate.from_messages([
    ("system", SUMMARY_SYSTEM),
    ("human", """Patient summary: {patient_summary}

Trial: {trial_id} — {trial_title}
Phase: {phase}    Status: {status}
Score: {score:.2f}    Bucket: {bucket}

Criteria stats:
- inclusion met: {inc_met}/{inc_total}
- exclusion violated: {exc_v}/{exc_total}
- NEI: {nei}
- critical blockers: {blockers}

Write the 3-4 sentence summary."""),
])


def _summarize(trial: TrialEvaluation, profile: PatientProfile) -> str:
    chain = summary_prompt | llm
    try:
        res = call_with_retry(lambda: chain.invoke({
            "patient_summary": profile.raw_summary[:400],
            "trial_id": trial.id,
            "trial_title": (trial.title or "")[:160],
            "phase": trial.phase or "N/A",
            "status": trial.overall_status or "N/A",
            "score": trial.score,
            "bucket": trial.overall_status_label,
            "inc_met": trial.n_inclusion_met,
            "inc_total": trial.n_inclusion_total,
            "exc_v": trial.n_exclusion_violated,
            "exc_total": trial.n_exclusion_total,
            "nei": trial.n_not_enough_info,
            "blockers": ", ".join(trial.critical_blockers) or "none",
        }))
        return getattr(res, "content", str(res)).strip()
    except Exception as e:
        print(f"   ! Dossier summary failed for {trial.id}: {e}")
        return (
            f"Trial scored {trial.score:.2f} ({trial.overall_status_label}). "
            f"Inclusion met {trial.n_inclusion_met}/{trial.n_inclusion_total}. "
            f"NEI: {trial.n_not_enough_info}."
        )


def build_dossiers(trials: List[TrialEvaluation], profile: PatientProfile, top_k: int = 5) -> List[TrialDossier]:
    out: List[TrialDossier] = []
    for trial in trials[:top_k]:
        if trial.score == 0.0 and trial.critical_blockers:
            # Skip dossier for fully vetoed trials, but still include a deterministic one
            summary = (
                f"Patient ineligible: {len(trial.critical_blockers)} critical blocker(s) — "
                f"{trial.critical_blockers[0][:200]}."
            )
        else:
            summary = _summarize(trial, profile)
            trial.summary = summary
        # Only surface questions for clinically relevant criteria.
        # Skip 'minor' (consent, contraception, COVID, willingness) so the dossier
        # focuses the physician on what actually changes eligibility.
        questions = [
            c.missing_question for c in trial.criteria
            if c.missing_question and c.criticality in ("critical", "important")
        ]
        out.append(TrialDossier(
            id=trial.id,
            title=trial.title,
            score=trial.score,
            overall_status_label=trial.overall_status_label,
            phase=trial.phase,
            recruitment_status=trial.overall_status,
            summary=summary,
            criteria_table=trial.criteria,
            attention_flags=trial.attention_flags,
            critical_blockers=trial.critical_blockers,
            questions_for_physician=questions,
        ))
    return out
