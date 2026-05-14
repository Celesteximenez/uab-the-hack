"""Query Planner agent.

Given the Patient Profile, produce 2-3 ClinicalTrials.gov queries to expand
retrieval beyond the primary condition. Boosts Recall@20.
"""
from typing import List, Tuple
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from src.llm import llm, call_with_retry
from src.schemas import PatientProfile


class PlannedQuery(BaseModel):
    condition: str = Field(description="Canonical condition term for the `query.cond` API parameter")
    extra_term: str = Field(default="", description="Optional free-text term to AND-search (intervention, biomarker, line of therapy). Empty if none.")
    rationale: str = Field(default="", description="One short sentence on why this query")


class QueryPlan(BaseModel):
    queries: List[PlannedQuery]


parser = JsonOutputParser(pydantic_object=QueryPlan)

SYSTEM = """You are a clinical-trial search strategist.
Given a structured Patient Profile, propose EXACTLY 3 complementary ClinicalTrials.gov queries
to MAXIMIZE recall — the goal is to capture every plausibly-relevant trial in the pool.

PRINCIPLES:
1. Query 1 — NARROW: the primary condition with its specific canonical name.
   e.g. 'Anaplastic Astrocytoma', 'Glioblastoma Multiforme'.

2. Query 2 — BROAD MeSH parent: the next-broader umbrella term for the same disease.
   This is the KEY query for Recall@20. Examples:
   - Anaplastic Astrocytoma -> 'Glioma' or 'Brain Neoplasms'
   - Triple-negative breast cancer -> 'Breast Neoplasms'
   - Non-small cell lung cancer -> 'Lung Neoplasms' or 'Carcinoma, Non-Small-Cell Lung'
   - Atrial fibrillation -> 'Arrhythmias, Cardiac'
   Pick the next-broader MeSH term, NOT the root of the tree.

3. Query 3 — INTERVENTION/CONTEXT: same disease + an intervention OR biomarker
   relevant to the patient (e.g. 'Bevacizumab', 'EGFR mutation', 'Recurrent', 'Refractory').
   Use the `extra_term` field for that intervention/biomarker.

Use English MeSH-style terms. Do NOT include age/sex in queries (the API filters those poorly).
Return STRICT JSON matching the schema.
{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", """Patient profile:
Primary condition: {primary}
Secondary: {secondary}
Medications: {meds}
Prior treatments: {prior}
Biomarkers: {biomarkers}
Inferred traits: {inferred}

Propose the query plan."""),
])


def plan_queries(profile: PatientProfile) -> List[Tuple[str, str]]:
    """Returns list of (condition, extra_term) tuples."""
    chain = prompt | llm | parser
    try:
        raw = call_with_retry(lambda: chain.invoke({
            "primary": profile.primary_condition,
            "secondary": ", ".join(profile.secondary_conditions) or "none",
            "meds": ", ".join(profile.current_medications) or "none",
            "prior": ", ".join(profile.prior_treatments) or "none",
            "biomarkers": ", ".join(profile.biomarkers) or "none",
            "inferred": "; ".join(profile.inferred_traits) or "none",
            "format_instructions": parser.get_format_instructions(),
        }))
    except Exception as e:
        print(f"   ! Query planner failed ({e}); falling back to primary condition.")
        return [(profile.primary_condition, "")]

    out: List[Tuple[str, str]] = []
    for q in raw.get("queries", []):
        cond = (q.get("condition") or "").strip()
        term = (q.get("extra_term") or "").strip()
        if cond:
            out.append((cond, term))
    # Always make sure the primary condition is queried
    if not any(c.lower() == profile.primary_condition.lower() for c, _ in out):
        out.insert(0, (profile.primary_condition, ""))
    # Cap to 5 (we usually ask for 4, leave headroom for the prefix-inserted primary)
    return out[:5]
