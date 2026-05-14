"""Per-criterion eligibility evaluator.

One LLM call per trial. The call returns a structured list of per-criterion
evaluations (one entry per inclusion AND exclusion criterion). The trial-level
aggregation and scoring happens in `src.scoring`, NOT here.

Design choices:
- The prompt authorizes conservative clinical inference (so the agent stops
  defaulting to 'not_enough_info' for everything).
- Explicit rules for negations and temporal windows.
- 3 few-shot examples covering the common failure modes.
"""
import json
import re
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from src.llm import llm, call_with_retry
from src.schemas import CriterionEvaluation, PatientProfile
from src.agents.patient_normalizer import profile_to_eval_context
from src.tools.ct_api import split_eligibility
from src import cache


# ----- robust JSON extraction (fallback when JsonOutputParser fails) ------

_FENCE_RE = re.compile(r"```(?:json)?\s*|\s*```", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Best-effort JSON extraction from a model response.

    Handles: bare JSON, markdown code fences, JSON wrapped in prose.
    """
    if not text or not text.strip():
        raise ValueError("model returned empty text")
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(cleaned)
    if not m:
        raise ValueError("no JSON object found in model output")
    return json.loads(m.group(0))

# Bump this whenever the SYSTEM prompt / few-shot / output schema changes.
# Old cache entries become invisible (effectively invalidated) for the new version.
EVALUATOR_PROMPT_VERSION = "v2"


class CriteriaEvalList(BaseModel):
    criteria: List[CriterionEvaluation] = Field(default_factory=list)


parser = JsonOutputParser(pydantic_object=CriteriaEvalList)


SYSTEM = """You are a senior clinical research investigator deciding patient
eligibility for a clinical trial. You will receive:
1. A structured Patient Profile (including the verified `INFERRED TRAITS`).
2. The trial's INCLUSION criteria (numbered list).
3. The trial's EXCLUSION criteria (numbered list).

For EACH criterion you MUST return one object with:
- criterion_text  : the criterion verbatim (you may trim long ones to ~200 chars)
- type            : 'inclusion' or 'exclusion'
- status          : 'met' | 'not_met' | 'not_enough_info'
- criticality     : 'critical' | 'important' | 'minor'
- evidence        : a short quote/paraphrase from the profile that justified your call
- reasoning       : one sentence
- missing_question: ONLY if status='not_enough_info', the exact clinical question to ask

DECISION RULES — read carefully:

A. CONSERVATIVE INFERENCE IS ALLOWED AND ENCOURAGED.
   The INFERRED TRAITS in the profile have already been validated.
   Examples of valid inference:
   - 'Patient on temozolomide x11 cycles' => prior chemotherapy YES, oncology pt YES.
   - 'Lisinopril 10mg daily' => hypertension YES.
   - 'On insulin' => insulin-treated diabetes YES.
   - Adult patient with no pediatric history => age >= 18 YES (only if no explicit age).
   Use these freely. Only fall back to 'not_enough_info' when no defensible inference exists.

B. CRITICALITY RUBRIC — be CONSERVATIVE with 'critical'.
   DEFAULT to 'important'. Use 'critical' SPARINGLY — at most 1-2 criteria per trial.
   - 'critical' : ONLY when the criterion is the trial's defining diagnostic gate
                  (e.g. 'histologically confirmed GBM' for a GBM trial) OR a hard
                  safety exclusion that would disqualify any patient who matches it
                  (e.g. 'active second malignancy', 'pregnancy', 'HIV positive').
                  Do NOT mark age, sex, ECOG, lab values, or treatment history as 'critical'.
   - 'important': DEFAULT. Most age/sex/disease-stage/lab-value/treatment-history/biomarker criteria.
   - 'minor'    : ECOG, distance to site, ability to consent, contraception, willingness to comply.

   When in doubt → 'important'.

C. NEGATIONS.
   'No history of X' / 'Without Y' / 'Patient must not have Z'.
   The patient meets the criterion when X/Y/Z is ABSENT from the profile.
   If the profile is silent and the condition is uncommon, MARK 'met' with minor criticality.
   If the profile is silent and the condition is plausible given the case, MARK 'not_enough_info'.

D. TEMPORAL LOGIC.
   'Within last N months/years' / 'In prior 6 months'.
   If the profile lacks dates, infer from context where possible
   (e.g. 'on temozolomide currently' => 'received chemo within last 6 months' => met).
   When you cannot infer, mark 'not_enough_info'.

E. THRESHOLDS.
   If a numeric threshold appears (HbA1c < 8, eGFR > 60, ECOG <= 2):
   - If the profile gives the value, decide deterministically.
   - If the profile is silent BUT the threshold is one that is typically normal in this population, lean 'met' (criticality='minor', flag 'lab value not in record').
   - If the threshold is decisive (e.g. ANC for oncology trials), use 'not_enough_info' (criticality='critical').

F. EXCLUSION criteria.
   The patient is fine when status='not_met' (the patient does NOT match the exclusion).
   The patient is excluded when status='met' (the patient matches the exclusion).
   Keep this semantic — do NOT invert.

OUTPUT: STRICT JSON object with key 'criteria' (a list). No prose. No markdown.
{format_instructions}
"""

FEW_SHOT = """### EXAMPLE A — inference from medication

PATIENT:
PRIMARY CONDITION: Glioblastoma
CURRENT MEDICATIONS: temozolomide (cycle 11)
INFERRED TRAITS: oncology patient with prior chemotherapy

CRITERION (inclusion): "Histologically confirmed glioblastoma multiforme"
GOOD OUTPUT: status='met', criticality='critical',
  evidence='primary condition = Glioblastoma; on temozolomide cycle 11',
  reasoning='Active temozolomide treatment confirms histologic diagnosis.'

### EXAMPLE B — negation, silent profile

PATIENT:
PRIMARY CONDITION: Type 2 Diabetes
(no mention of cancer)

CRITERION (exclusion): "Active malignancy in the last 5 years"
GOOD OUTPUT: status='not_met', criticality='important',
  evidence='no oncologic diagnosis or treatment listed in profile',
  reasoning='Absent in history; reasonable to assume no active malignancy.'

### EXAMPLE C — temporal logic with current treatment

PATIENT:
CURRENT MEDICATIONS: paclitaxel (3rd line, started 2 months ago)

CRITERION (exclusion): "Chemotherapy within the last 4 weeks"
GOOD OUTPUT: status='met' (i.e. EXCLUDED), criticality='critical',
  evidence='paclitaxel started 2 months ago and ongoing',
  reasoning='Ongoing chemo within the last 4 weeks meets this exclusion.'
"""


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM + "\n\n" + FEW_SHOT),
    ("human", """PATIENT PROFILE:
{patient_context}

TRIAL: {trial_id} — {trial_title}
PHASE: {phase}    STATUS: {overall_status}

INCLUSION CRITERIA:
{inclusion_block}

EXCLUSION CRITERIA:
{exclusion_block}

Evaluate every criterion above. Return ONE JSON object: {{"criteria": [ ... ]}}"""),
])


def _format_criteria_block(items: List[str]) -> str:
    if not items:
        return "(none specified)"
    return "\n".join(f"{i+1}. {c}" for i, c in enumerate(items))


def evaluate_trial_for_patient(profile: PatientProfile, trial: dict) -> List[CriterionEvaluation]:
    """Returns the per-criterion evaluations for one trial. Trial-level aggregation
    happens in `scoring.aggregate_trial`."""
    criteria_text = trial.get("criteria", "") or ""
    trial_id = trial.get("id", "?")

    # ---- disk cache (free iteration on the scoring formula) ----
    cached = cache.get(profile.raw_summary, trial_id, criteria_text, EVALUATOR_PROMPT_VERSION)
    if cached is not None:
        print(f"      (cached)")
        out: List[CriterionEvaluation] = []
        for c in cached:
            try:
                out.append(CriterionEvaluation(**c))
            except Exception:
                continue
        if out:
            return out

    splits = split_eligibility(criteria_text)
    inclusion = splits["inclusion"]
    exclusion = splits["exclusion"]

    if not inclusion and not exclusion:
        # Nothing to evaluate — return one synthetic NEI so scorer can demote it.
        return [CriterionEvaluation(
            criterion_text="(no parseable criteria)",
            type="inclusion",
            status="not_enough_info",
            criticality="minor",
            evidence="",
            reasoning="Eligibility text could not be split into discrete criteria.",
        )]

    chain = prompt | llm | parser
    raw_chain = prompt | llm  # no parser → returns the model's raw message
    patient_ctx = profile_to_eval_context(profile)

    def _build_vars(inc: List[str], exc: List[str]) -> dict:
        return {
            "patient_context": patient_ctx,
            "trial_id": trial.get("id", "?"),
            "trial_title": (trial.get("title") or "")[:200],
            "phase": trial.get("phase") or "N/A",
            "overall_status": trial.get("overall_status") or "N/A",
            "inclusion_block": _format_criteria_block(inc),
            "exclusion_block": _format_criteria_block(exc),
            "format_instructions": parser.get_format_instructions(),
        }

    def _one_call(inc: List[str], exc: List[str]) -> dict:
        """Run one parser-protected LLM call with manual-JSON fallback."""
        v = _build_vars(inc, exc)
        try:
            return call_with_retry(lambda: chain.invoke(v))
        except Exception:
            msg = call_with_retry(lambda: raw_chain.invoke(v))
            text = getattr(msg, "content", None) or str(msg)
            return _extract_json_object(text)

    # Primary path: one call with all criteria.
    # If parsing/extraction fails (typically because the JSON output got truncated
    # for long criteria lists), retry by splitting into inclusion + exclusion as
    # two separate calls and merging the results.
    raw = None
    try:
        raw = _one_call(inclusion, exclusion)
    except Exception as first_err:
        print(f"      ! Single-call parse failed for {trial.get('id')} ({type(first_err).__name__}); retrying with split (inc/exc separately)...")
        merged: list = []
        ok_any = False
        if inclusion:
            try:
                part = _one_call(inclusion, [])
                merged.extend(part.get("criteria", []) if isinstance(part, dict) else [])
                ok_any = True
            except Exception as e:
                print(f"      ! Inclusion-only call failed: {e}")
        if exclusion:
            try:
                part = _one_call([], exclusion)
                merged.extend(part.get("criteria", []) if isinstance(part, dict) else [])
                ok_any = True
            except Exception as e:
                print(f"      ! Exclusion-only call failed: {e}")
        if ok_any:
            print(f"      ✓ Recovered via split-call fallback ({len(merged)} criteria).")
            raw = {"criteria": merged}
        else:
            return [CriterionEvaluation(
                criterion_text="(evaluator error)",
                type="inclusion",
                status="not_enough_info",
                criticality="minor",
                reasoning=f"Model error: {type(first_err).__name__}",
            )]

    items = raw.get("criteria", []) if isinstance(raw, dict) else []
    out: List[CriterionEvaluation] = []
    for it in items:
        try:
            # defensive defaulting
            it.setdefault("type", "inclusion")
            it.setdefault("status", "not_enough_info")
            it.setdefault("criticality", "important")
            it.setdefault("evidence", "")
            it.setdefault("reasoning", "")
            # normalize status synonyms
            s = str(it["status"]).lower().replace(" ", "_").replace("-", "_")
            if s in {"unknown", "nei", "insufficient", "indeterminate"}:
                s = "not_enough_info"
            it["status"] = s if s in {"met", "not_met", "not_enough_info"} else "not_enough_info"
            out.append(CriterionEvaluation(**it))
        except Exception as ex:
            print(f"      ! Skipped malformed criterion: {ex}")
            continue

    if not out:
        out.append(CriterionEvaluation(
            criterion_text="(empty model output)",
            type="inclusion",
            status="not_enough_info",
            criticality="minor",
            reasoning="Model returned no parseable criteria.",
        ))
    else:
        # Persist a successful evaluation so re-runs are free
        try:
            cache.put(
                profile.raw_summary, trial_id, criteria_text, EVALUATOR_PROMPT_VERSION,
                [c.model_dump() for c in out],
            )
        except Exception as ex:
            print(f"      ! Cache write failed: {ex}")
    return out
