"""Patient Normalizer agent.

One LLM call per patient. Extracts a structured Patient Card from the free-text
TREC history so that downstream nodes (planner, evaluator) can do conservative
clinical inference (e.g. 'on temozolomide => oncology pt with prior chemo').
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from src.llm import llm, call_with_retry
from src.schemas import PatientProfile

parser = JsonOutputParser(pydantic_object=PatientProfile)

SYSTEM = """You are a clinical research assistant. Read the free-text patient
history and produce a structured Patient Card.

REQUIREMENTS:
1. Translate everything to English.
2. Use canonical medical terms (e.g. 'Glioblastoma' not 'GBM'; 'Type 2 Diabetes Mellitus' not 'T2DM').
3. `inferred_traits`: list conservative inferences the history licenses.
   Examples:
   - 'patient on temozolomide for >6 cycles' => 'oncology patient with prior chemotherapy'
   - 'lisinopril + metformin' => 'hypertension + diabetes treated, likely cardiometabolic risk'
   - 'on tamoxifen' => 'hormone-receptor-positive breast cancer history'
   Do NOT invent diagnoses with no evidence. Inferences must be defensible.
4. `biomarkers`: extract genetic/molecular markers if present (e.g. 'MGMT methylated', 'EGFR mutation', 'KRAS wildtype').
5. `raw_summary`: 2-3 sentences capturing the case.
6. If the patient sex is not stated, return 'unknown'. Same for age if absent.

OUTPUT: STRICT JSON matching the schema. No prose, no markdown.
{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Patient history:\n\n{patient_text}\n\nReturn the structured Patient Card."),
])


def normalize_patient(patient_text: str) -> PatientProfile:
    chain = prompt | llm | parser
    raw = call_with_retry(lambda: chain.invoke({
        "patient_text": patient_text,
        "format_instructions": parser.get_format_instructions(),
    }))
    # Light defaulting in case the model omits optional fields
    raw.setdefault("secondary_conditions", [])
    raw.setdefault("current_medications", [])
    raw.setdefault("prior_treatments", [])
    raw.setdefault("lab_values", [])
    raw.setdefault("inferred_traits", [])
    raw.setdefault("biomarkers", [])
    raw.setdefault("sex", "unknown")
    raw.setdefault("raw_summary", patient_text[:300])
    return PatientProfile(**raw)


def profile_to_eval_context(profile: PatientProfile) -> str:
    """Render the profile as a compact text block that the evaluator can quote from."""
    lines = [
        f"AGE: {profile.age if profile.age is not None else 'unknown'}",
        f"SEX: {profile.sex}",
        f"PRIMARY CONDITION: {profile.primary_condition}",
    ]
    if profile.secondary_conditions:
        lines.append(f"COMORBIDITIES: {', '.join(profile.secondary_conditions)}")
    if profile.current_medications:
        lines.append(f"CURRENT MEDICATIONS: {', '.join(profile.current_medications)}")
    if profile.prior_treatments:
        lines.append(f"PRIOR TREATMENTS: {', '.join(profile.prior_treatments)}")
    if profile.biomarkers:
        lines.append(f"BIOMARKERS: {', '.join(profile.biomarkers)}")
    if profile.lab_values:
        lines.append(f"LAB VALUES: {', '.join(profile.lab_values)}")
    if profile.ecog_or_performance:
        lines.append(f"PERFORMANCE STATUS: {profile.ecog_or_performance}")
    if profile.inferred_traits:
        lines.append("INFERRED TRAITS (conservative): " + "; ".join(profile.inferred_traits))
    lines.append(f"\nSUMMARY: {profile.raw_summary}")
    return "\n".join(lines)
