"""LangGraph pipeline for clinical-trial matching.

START → normalize_patient → plan_queries → retrieve_trials → prefilter
      → evaluate_trials (sequential, rate-limited) → score_trials (no LLM)
      → refine_questions (top-K) → build_dossier → END
"""
from typing import TypedDict, List, Tuple
from langgraph.graph import StateGraph, START, END

from src.schemas import PatientProfile, TrialEvaluation, TrialDossier
from src.agents.patient_normalizer import normalize_patient
from src.agents.query_planner import plan_queries
from src.tools.ct_api import search_clinical_trials, prefilter_trials
from src.agents.evaluator import evaluate_trial_for_patient
from src.scoring import aggregate_trial, rank_trials
from src.agents.questioner import refine_questions_for_trial
from src.agents.dossier import build_dossiers
from src.agents.reranker import rerank_with_llm
from src.ranker import prerank_trials


# Default tuning
MAX_PER_QUERY = 80              # 4 queries × 80 = 320 raw, dedupe to ~250 unique
TOTAL_RETRIEVED_CAP = 260       # candidate pool cap
PRERANK_KEEP = 25               # how many trials the pre-ranker passes to the LLM
TOP_K_DOSSIER = 5
TOP_K_QUESTIONS = 5
MAX_EVAL_TRIALS = PRERANK_KEEP  # hard cap on LLM calls per patient


class PatientState(TypedDict, total=False):
    patient_id: str
    patient_text: str
    # outputs
    profile: PatientProfile
    queries: List[Tuple[str, str]]          # (condition, extra_term)
    raw_trials: List[dict]
    prefiltered_trials: List[dict]
    trial_evaluations: List[TrialEvaluation]
    dossiers: List[TrialDossier]


# ----------------------------------------------------------------------- NODES

def n_normalize(state: PatientState):
    print("🧠 [1/7] Normalizing patient profile...")
    profile = normalize_patient(state["patient_text"])
    print(f"   -> {profile.primary_condition}  | age={profile.age}  sex={profile.sex}  "
          f"meds={len(profile.current_medications)}  inferred={len(profile.inferred_traits)}")
    return {"profile": profile}


def n_plan(state: PatientState):
    print("🗺️  [2/7] Planning search queries...")
    queries = plan_queries(state["profile"])
    print(f"   -> {len(queries)} queries:")
    for c, t in queries:
        print(f"      • cond='{c}'  term='{t}'")
    return {"queries": queries}


def n_retrieve(state: PatientState):
    print("🌐 [3/7] Retrieving from ClinicalTrials.gov...")
    queries = state["queries"]
    conditions = [c for c, _ in queries]
    terms = [t for _, t in queries]
    trials = search_clinical_trials(
        conditions,
        max_per_query=MAX_PER_QUERY,
        total_cap=TOTAL_RETRIEVED_CAP,
        extra_terms=terms,
    )
    print(f"   -> {len(trials)} unique trials retrieved")
    return {"raw_trials": trials}


def n_prefilter(state: PatientState):
    print("🧹 [4/7] Pre-filtering by demographics + lexical pre-ranking...")
    profile = state["profile"]
    # 1. Drop trials clearly incompatible by age/sex (deterministic, no LLM).
    after_demo = prefilter_trials(state["raw_trials"], profile.age, profile.sex)
    dropped_demo = len(state["raw_trials"]) - len(after_demo)
    # 2. Lexical pre-ranker keeps the top-N most relevant for LLM eval.
    kept = prerank_trials(profile, after_demo, keep=PRERANK_KEEP)
    print(f"   -> demo-dropped {dropped_demo}; pre-rank kept {len(kept)}/{len(after_demo)}")
    return {"prefiltered_trials": kept}


def n_evaluate(state: PatientState):
    profile = state["profile"]
    trials = state["prefiltered_trials"]
    print(f"⚖️  [5/7] Evaluating {len(trials)} trials criterion-by-criterion...")
    evaluations: List[TrialEvaluation] = []
    for i, trial in enumerate(trials, 1):
        print(f"   [{i}/{len(trials)}] {trial['id']} — {(trial.get('title') or '')[:80]}")
        criteria = evaluate_trial_for_patient(profile, trial)
        agg = aggregate_trial(trial, criteria)
        print(f"      score={agg.score:.3f}  bucket={agg.overall_status_label}  "
              f"inc={agg.n_inclusion_met}/{agg.n_inclusion_total}  "
              f"NEI={agg.n_not_enough_info}  blockers={len(agg.critical_blockers)}")
        evaluations.append(agg)
    return {"trial_evaluations": evaluations}


def n_rank_and_refine(state: PatientState):
    print("🏆 [6/7] Ranking + LLM cross-encoder rerank + refining questions for Top-K...")
    # 1. Deterministic ranking from scoring formula
    ranked = rank_trials(state["trial_evaluations"])
    # 2. LLM cross-encoder rerank — one extra LLM call that looks at top candidates
    #    holistically and re-orders them based on full clinical context.
    ranked = rerank_with_llm(state["profile"], ranked)
    # 3. Refine questions only for top-K with NEI
    for trial in ranked[:TOP_K_QUESTIONS]:
        if trial.n_not_enough_info > 0 and trial.score > 0:
            refine_questions_for_trial(trial, only_critical=True, max_questions=4)
    return {"trial_evaluations": ranked}


def n_dossier(state: PatientState):
    print("📄 [7/7] Building dossiers for top trials...")
    dossiers = build_dossiers(state["trial_evaluations"], state["profile"], top_k=TOP_K_DOSSIER)
    print(f"   -> {len(dossiers)} dossiers")
    return {"dossiers": dossiers}


# --------------------------------------------------------------------- COMPILE

workflow = StateGraph(PatientState)
workflow.add_node("normalize", n_normalize)
workflow.add_node("plan", n_plan)
workflow.add_node("retrieve", n_retrieve)
workflow.add_node("prefilter", n_prefilter)
workflow.add_node("evaluate", n_evaluate)
workflow.add_node("rank_refine", n_rank_and_refine)
workflow.add_node("dossier", n_dossier)

workflow.add_edge(START, "normalize")
workflow.add_edge("normalize", "plan")
workflow.add_edge("plan", "retrieve")
workflow.add_edge("retrieve", "prefilter")
workflow.add_edge("prefilter", "evaluate")
workflow.add_edge("evaluate", "rank_refine")
workflow.add_edge("rank_refine", "dossier")
workflow.add_edge("dossier", END)

app = workflow.compile()


# ------------------------------------------------------------------------ MAIN

if __name__ == "__main__":
    from src.data_loader import load_trec_topics
    from pathlib import Path

    arxiu = Path(__file__).parent.parent / "data" / "topics2021.xml"
    pacients = load_trec_topics(arxiu)
    pid = "1"
    text = pacients.get(pid, "")

    print("\n🚀 Running improved agent\n")
    result = app.invoke({"patient_id": pid, "patient_text": text})

    print("\n========== FINAL RANKING ==========\n")
    for r in result["trial_evaluations"]:
        print(f"[{r.score:.3f}] {r.id} | {r.overall_status_label} | "
              f"inc={r.n_inclusion_met}/{r.n_inclusion_total} NEI={r.n_not_enough_info} | "
              f"{(r.title or '')[:80]}")

    print("\n========== TOP DOSSIERS ==========\n")
    for d in result["dossiers"]:
        print(f"--- {d.id}  score={d.score:.3f}  [{d.overall_status_label}] ---")
        print(d.summary)
        if d.questions_for_physician:
            print("Questions:")
            for q in d.questions_for_physician:
                print(f"  ? {q}")
        print()
