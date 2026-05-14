import os
from typing import List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError

from src.schemas import TrialEvaluation

# Carreguem la clau d'API del fitxer .env
load_dotenv()

# Inicialitzem el model Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.1, 
    max_tokens=1000
)

# AQUESTA ÉS LA SOLUCIÓ MÀGICA: Configurem el parser
parser = JsonOutputParser(pydantic_object=TrialEvaluation)

def evaluate_patient_for_trial(patient_text: str, trial_data: dict) -> TrialEvaluation:
    """
    Compara el text clínic del pacient amb els criteris d'un assaig.
    """
    
    # Construïm el prompt, injectant les instruccions del parser directament
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Ets un expert investigador clínic.
        La teva tasca és avaluar si el pacient és elegible per a l'assaig clínic proporcionat.
        
        CRITERIS D'AVALUACIÓ:
        - Analitza CADA criteri d'inclusió i exclusió.
        - Has de determinar l'estat ('status'): 'met', 'not met' o 'not enough info'.
        - Genera un breu 'summary' justificant la decisió.
        - Si l'estat és 'not enough info', afegeix preguntes exactes a 'missing_info'.
        
        INSTRUCCIONS DE FORMAT OBLIGATORIES:
        {format_instructions}
        """),
        ("human", """
        ID: {trial_id}
        Títol: {trial_title}
        Criteris: {trial_criteria}
        
        Pacient: {patient_text}
        """)
    ])

    # Connectem el prompt, l'LLM i el parser
    chain = prompt | llm | parser

    try:
        # Passem les dades i les instruccions de format
        raw_result = chain.invoke({
            "trial_title": trial_data.get("title", "Sense títol"),
            "trial_id": trial_data.get("id", "Sense ID"),
            "trial_criteria": trial_data.get("criteria", "Sense criteris"),
            "patient_text": patient_text,
            "format_instructions": parser.get_format_instructions()
        })
        
        # El parser ens retorna un diccionari, el convertim al nostre objecte Pydantic
        # Així validem que tot estigui al seu lloc.
        # Afegim valors per defecte "dummy" si el model tossut no els ha posat
        
        if 'status' not in raw_result: raw_result['status'] = 'not enough info'
        if 'summary' not in raw_result: raw_result['summary'] = 'Avaluació fallida pel model.'
        if 'score' not in raw_result: raw_result['score'] = 0.0
        if 'missing_info' not in raw_result: raw_result['missing_info'] = []
        
        return TrialEvaluation(**raw_result)

    except Exception as e:
        print(f"      ⚠️ Avís: El model ha fallat al generar el JSON per a l'assaig {trial_data.get('id')}. Motiu: {e}")
        # Retornem un objecte per defecte perquè el LangGraph no peti i continuï amb els següents assajos
        return TrialEvaluation(
            id=trial_data.get("id", "Error"),
            title=trial_data.get("title", "Error"),
            score=0.0,
            status="not met",
            missing_info=[],
            summary="El model ha fallat al processar aquest assaig."
        )

# --- BLOC DE PROVA ---
if __name__ == "__main__":
    # Dades de prova (Simulant el que ens donaria l'API de ClinicalTrials)
    pacient_mock = "Patient is a 45-year-old man with hypertension and type 2 diabetes. HbA1c is 7.2%."
    assaig_mock = {
        "id": "NCT999",
        "title": "Estudi d'hipertensió",
        "criteria": "Inclusió: Homes entre 40-50 anys. Diagnòstic d'hipertensió. Exclusió: Diabetis tipus 1 o HbA1c superior a 8%."
    }
    
    print("Avaluant el pacient... (Això consumeix tokens de l'API!)")
    try:
        avaluacio = evaluate_patient_for_trial(pacient_mock, assaig_mock)
        print("\nResultat de l'avaluació:")
        print(f"Estat: {avaluacio.status}")
        print(f"Resum: {avaluacio.summary}")
        if avaluacio.missing_info:
            print(f"Preguntes: {avaluacio.missing_info}")
    except Exception as e:
        print(f"Error: {e}")