from pydantic import BaseModel, Field
from typing import List, Optional, Literal

# -----------------------------------------------------------------------------
# PATIENT PROFILE (normalized from free-text history)
# -----------------------------------------------------------------------------

class PatientProfile(BaseModel):
    """Structured patient card extracted from free-text history.
    Drives downstream search and per-criterion evaluation."""
    age: Optional[int] = Field(default=None, description="Age in years, integer")
    sex: Optional[Literal["male", "female", "unknown"]] = Field(default="unknown")
    primary_condition: str = Field(..., description="Main disease (English, MeSH-ish term)")
    secondary_conditions: List[str] = Field(default_factory=list, description="Comorbidities")
    current_medications: List[str] = Field(default_factory=list, description="Generic drug names")
    prior_treatments: List[str] = Field(default_factory=list, description="Prior therapies / lines of treatment")
    lab_values: List[str] = Field(default_factory=list, description="Notable labs with values, e.g. 'HbA1c 7.2%'")
    ecog_or_performance: Optional[str] = Field(default=None, description="ECOG / performance status if mentioned or inferable")
    inferred_traits: List[str] = Field(default_factory=list, description="Conservative clinical inferences, e.g. 'on temozolomide => oncology pt with prior chemotherapy'")
    biomarkers: List[str] = Field(default_factory=list, description="Genetic / molecular markers, e.g. 'MGMT methylated', 'EGFR mutation'")
    raw_summary: str = Field(..., description="One-paragraph clinical summary in English")


# -----------------------------------------------------------------------------
# PER-CRITERION EVALUATION
# -----------------------------------------------------------------------------

CriterionStatus = Literal["met", "not_met", "not_enough_info"]
CriterionType = Literal["inclusion", "exclusion"]
Criticality = Literal["critical", "important", "minor"]


class CriterionEvaluation(BaseModel):
    """Evaluation of a single inclusion or exclusion criterion."""
    criterion_text: str = Field(..., description="The criterion verbatim (trimmed)")
    type: CriterionType = Field(..., description="inclusion or exclusion")
    status: CriterionStatus = Field(..., description="met, not_met or not_enough_info")
    criticality: Criticality = Field(default="important", description="How decisive this criterion is for eligibility")
    evidence: str = Field(default="", description="Quote or paraphrase from patient profile supporting the decision")
    reasoning: str = Field(default="", description="One short sentence justifying the decision (may cite an inference)")
    missing_question: Optional[str] = Field(
        default=None,
        description="Only if status='not_enough_info'. The exact clinical question to ask the physician."
    )


class TrialEvaluation(BaseModel):
    """Aggregated evaluation of one clinical trial for one patient."""
    id: str = Field(..., description="NCT ID")
    title: str = Field(..., description="Brief title")
    phase: Optional[str] = Field(default=None, description="Trial phase, e.g. 'PHASE2'")
    overall_status: Optional[str] = Field(default=None, description="Recruitment status")
    score: float = Field(default=0.0, description="Final ranking score in [0, 1]. Computed deterministically.")
    overall_status_label: Literal["likely_eligible", "borderline", "likely_ineligible", "ineligible"] = Field(
        default="borderline",
        description="Coarse human-readable bucket derived from criteria stats"
    )
    criteria: List[CriterionEvaluation] = Field(
        default_factory=list,
        description="Per-criterion evaluations"
    )
    n_inclusion_met: int = 0
    n_inclusion_total: int = 0
    n_exclusion_violated: int = 0
    n_exclusion_total: int = 0
    n_not_enough_info: int = 0
    critical_blockers: List[str] = Field(
        default_factory=list,
        description="Critical criteria where status is not_met (inclusion) or met (exclusion). Hard reasons to exclude."
    )
    attention_flags: List[str] = Field(
        default_factory=list,
        description="Short notes for the reviewing physician (e.g. 'lab value missing', 'age borderline')"
    )
    summary: str = Field(default="", description="One-paragraph synthesis for the dossier")


# -----------------------------------------------------------------------------
# DOSSIER (for the frontend / physician review)
# -----------------------------------------------------------------------------

class TrialDossier(BaseModel):
    """Pre-screening dossier for one trial."""
    id: str
    title: str
    score: float
    overall_status_label: str
    phase: Optional[str] = None
    recruitment_status: Optional[str] = None
    summary: str
    criteria_table: List[CriterionEvaluation]
    attention_flags: List[str]
    critical_blockers: List[str]
    questions_for_physician: List[str] = Field(default_factory=list)


class PatientMatchResponse(BaseModel):
    """Top-level response for FastAPI."""
    patient_id: str
    patient_profile: PatientProfile
    search_queries: List[str]
    n_trials_retrieved: int
    n_trials_evaluated: int
    trials: List[TrialEvaluation]
    dossiers: List[TrialDossier] = Field(default_factory=list, description="Detailed dossiers for top-K")
