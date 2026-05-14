from pydantic import BaseModel, Field
from typing import List

class TrialEvaluation(BaseModel):
    """Avaluació estricta d'un assaig clínic per a un pacient."""
    id: str = Field(..., description="ID de l'assaig a ClinicalTrials.gov (copia'l exactament)")
    title: str = Field(..., description="Títol de l'assaig (copia'l exactament)")
    score: float = Field(default=0.0, description="Puntuació per defecte. NO ho modifiquis, deixa-ho a 0.0")
    status: str = Field(..., description="Estat exacte de l'elegibilitat: 'met', 'not met' o 'not enough info'")
    missing_info: List[str] = Field(
        default_factory=list, 
        description="Preguntes clíniques per al metge si l'estat és 'not enough info'. Llista buida si no en falten."
    )
    summary: str = Field(..., description="Justificació de per què compleix o no els criteris")

class PatientMatchResponse(BaseModel):
    # (Això deixa-ho igual que ho tenies)
    patient_id: str = Field(..., description="ID del pacient processat")
    patient_summary: str = Field(..., description="Resum clínic generat per l'agent a partir del text original")
    trials: List[TrialEvaluation] = Field(..., description="Llista d'assajos avaluats i ordenats")