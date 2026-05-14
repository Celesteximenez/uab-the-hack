from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# Importem les eines que ja hem creat
from src.schemas import TrialEvaluation
from src.tools.ct_api import search_clinical_trials
from src.agents.evaluator import evaluate_patient_for_trial

# --- 1. DEFINICIÓ DE L'ESTAT (STATE) ---
# Aquesta és la memòria del nostre agent. S'anirà omplint a cada pas.
class PatientState(TypedDict):
    patient_id: str
    patient_text: str
    search_query: str          # La malaltia traduïda/normalitzada per cercar
    raw_trials: List[dict]     # Assajos bruts de l'API
    evaluations: List[TrialEvaluation] # Avaluacions fetes per l'LLM
    final_ranking: List[TrialEvaluation] # Resultat final ordenat

# --- MODEL DE DADES PER AL NODE 1 ---
class SearchQuery(BaseModel):
    condition: str = Field(description="La condició mèdica principal del pacient en anglès (ex: Asthma, Hypertension, Diabetes).")

# Inicialitzem el model (Fem servir Flash per velocitat)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- 2. DEFINICIÓ DELS NODES ---

def extract_condition(state: PatientState):
    """NODE 1: Llegeix l'historial i extreu la malaltia a buscar."""
    print("🧠 [Node 1] Analitzant pacient i extraient patologia...")
    structured_llm = llm.with_structured_output(SearchQuery)
    # L'API de ClinicalTrials funciona millor en anglès, l'LLM ho tradueix sol
    res = structured_llm.invoke(f"Extreu la malaltia principal d'aquest pacient per buscar-la a ClinicalTrials.gov: {state['patient_text']}")
    print(f"   -> Condició trobada: {res.condition}")
    return {"search_query": res.condition}

def retrieve_trials(state: PatientState):
    """NODE 2: Cerca a l'API governamental."""
    print(f"🌐 [Node 2] Buscant assajos per '{state['search_query']}' a l'API...")
    # Limitem a 10 per la hackathon per no trigar minuts, però a producció serien 20-30
    trials = search_clinical_trials(state['search_query'], max_results=10)
    print(f"   -> S'han descarregat {len(trials)} assajos bruts.")
    return {"raw_trials": trials}

def evaluate_trials(state: PatientState):
    """NODE 3: Avalua cada assaig contra el perfil del pacient."""
    print("⚖️  [Node 3] Avaluant assajos (això pot trigar una mica)...")
    evaluations = []
    # Iterem sobre els assajos bruts
    for i, trial in enumerate(state['raw_trials'], 1):
        print(f"   -> Avaluant assaig {i}/{len(state['raw_trials'])}: {trial['id']}...")
        eval_res = evaluate_patient_for_trial(state['patient_text'], trial)
        evaluations.append(eval_res)
    return {"evaluations": evaluations}

def rank_results(state: PatientState):
    print("🏆 [Node 4] Creant el rànquing final i refinant preguntes...")
    
    ranked = sorted(state['evaluations'], key=lambda x: x.score, reverse=True)
    
    # Millora: Refinem les preguntes per a cada assaig del Top 5
    for trial in ranked[:5]:
        if trial.status == 'not enough info' and trial.missing_info:
            # Cridem al nou agent questioner
            refined = refine_missing_info_questions(trial.missing_info)
            # Substituïm les preguntes brutes per les refinades (només el text)
            trial.missing_info = [q['refined_question'] for q in refined]
            
    return {"final_ranking": ranked}


# --- 3. CONSTRUCCIÓ DEL GRAF ---
workflow = StateGraph(PatientState)

# Afegim els nodes
workflow.add_node("extract_condition", extract_condition)
workflow.add_node("retrieve_trials", retrieve_trials)
workflow.add_node("evaluate_trials", evaluate_trials)
workflow.add_node("rank_results", rank_results)

# Connectem els nodes (El flux de treball lineal)
workflow.add_edge(START, "extract_condition")
workflow.add_edge("extract_condition", "retrieve_trials")
workflow.add_edge("retrieve_trials", "evaluate_trials")
workflow.add_edge("evaluate_trials", "rank_results")
workflow.add_edge("rank_results", END)

# Compilem el graf
app = workflow.compile()

# --- BLOC DE PROVA ---
if __name__ == "__main__":
    from src.data_loader import load_trec_topics
    from pathlib import Path
    
    # Carreguem UN sol pacient real de les dades per provar
    arxiu_dades = Path(__file__).parent.parent / "data" / "topics2021.xml"
    pacients = load_trec_topics(arxiu_dades)
    
    # Agafem el pacient "1"
    text_pacient = pacients.get("1", "")
    
    print("\n🚀 INICIANT L'AGENT LANGGRAPH 🚀\n")
    
    # Executem el graf
    resultat = app.invoke({
        "patient_id": "1",
        "patient_text": text_pacient
    })
    
    print("\n✅ PROCÉS COMPLETAT. RESULTAT FINAL:\n")
    for r in resultat['final_ranking']:
        print(f"[{r.score}] {r.id} ({r.status.upper()})")
        if r.missing_info:
            print(f"    ❓ Preguntes pendents: {len(r.missing_info)}")