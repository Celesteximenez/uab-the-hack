"""Refines `missing_question` text for CRITICAL not_enough_info criteria.

Only runs on the Top-K trials → cheap and high signal (Task 4 — calidad preguntas).
The questioner takes a list of (criterion_text, draft_question) pairs and
returns clinician-grade questions in one LLM call.
"""
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from src.llm import llm, call_with_retry
from src.schemas import TrialEvaluation


class RefinedQuestion(BaseModel):
    criterion: str = Field(description="The original criterion this question addresses")
    question: str = Field(description="The polished clinical question (English, terminologically correct)")
    expected_type: str = Field(default="text", description="boolean | numeric | categorical | text")
    rationale: str = Field(default="", description="Why this question resolves the criterion")


class RefinedList(BaseModel):
    questions: List[RefinedQuestion]


parser = JsonOutputParser(pydantic_object=RefinedList)


SYSTEM = """You are a senior clinical research nurse. You will be given a list
of trial-eligibility criteria where the patient's record had MISSING data.

For EACH item produce a precise, single-sentence clinical question that, when
answered, resolves whether the patient meets the criterion.

GUIDELINES:
- Use correct medical terminology.
- If a numeric value is needed, ask for it with units (e.g. "What is the patient's most recent serum creatinine (mg/dL)?").
- If a yes/no fact is enough, phrase as a closed question.
- Avoid hedging language. Be direct.

Return STRICT JSON: {{"questions": [ ... ]}}
{format_instructions}
"""


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Resolve the following criteria:\n\n{block}"),
])


def refine_questions_for_trial(trial: TrialEvaluation, only_critical: bool = True, max_questions: int = 6) -> List[RefinedQuestion]:
    """Returns a list of polished questions; also updates trial.criteria[i].missing_question in place."""
    target = [c for c in trial.criteria if c.status == "not_enough_info"]
    if only_critical:
        critical_first = [c for c in target if c.criticality == "critical"]
        others = [c for c in target if c.criticality != "critical"]
        target = (critical_first + others)[:max_questions]
    else:
        target = target[:max_questions]

    if not target:
        return []

    block = "\n".join(
        f"{i+1}. [{c.criticality}] {c.type} criterion: {c.criterion_text[:200]} | draft: {c.missing_question or 'n/a'}"
        for i, c in enumerate(target)
    )

    chain = prompt | llm | parser
    try:
        raw = call_with_retry(lambda: chain.invoke({
            "block": block,
            "format_instructions": parser.get_format_instructions(),
        }))
    except Exception as e:
        print(f"   ! Questioner failed: {e}")
        return []

    out = []
    items = raw.get("questions", []) if isinstance(raw, dict) else []
    for i, item in enumerate(items):
        try:
            rq = RefinedQuestion(**item)
        except Exception:
            continue
        out.append(rq)
        # write back into trial.criteria so the dossier inherits the refined question
        if i < len(target):
            target[i].missing_question = rq.question
    return out
