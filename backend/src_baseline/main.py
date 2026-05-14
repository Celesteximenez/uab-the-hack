from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

# Importem els nostres models i eines
from src.schemas import PatientMatchResponse, TrialEvaluation
from src.data_loader import load_trec_topics
from src.graph import app as langgraph_app  # Importem el nostre agent orquestrador!

# Inicialitzem l'aplicació FastAPI
app = FastAPI(title="Clinical Trials Matchmaker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carreguem els pacients a la memòria un cop quan s'engega el servidor
DATA_PATH = Path(__file__).parent.parent / "data" / "topics2021.xml"
try:
    patients_data = load_trec_topics(DATA_PATH)
    print(f"✅ Dades carregades: {len(patients_data)} pacients a punt.")
except Exception as e:
    print(f"❌ Error carregant dades: {e}")
    patients_data = {}

@app.get("/")
def read_root():
    return {"message": "API del Clinical Trials Matchmaker funcionant correctament!"}

@app.get("/api/match/{patient_id}", response_model=PatientMatchResponse)
def get_patient_matches(patient_id: str):
    """
    Endpoint real: Rep un ID, busca el text del pacient, llança l'agent de LangGraph
    i retorna el JSON estructurat per al frontend.
    """
    if patient_id not in patients_data:
        raise HTTPException(status_code=404, detail=f"Pacient amb ID {patient_id} no trobat.")

    patient_text = patients_data[patient_id]

    print(f"\n--- Processant petició per al Pacient {patient_id} ---")
    
    try:
        # 1. LLANCEM EL GRAF!
        resultat_graf = langgraph_app.invoke({
            "patient_id": patient_id,
            "patient_text": patient_text
        })
        
        # 2. Construïm la resposta formatada per al frontend
        response = PatientMatchResponse(
            patient_id=patient_id,
            patient_summary=f"Patologia extreta per cerca: {resultat_graf.get('search_query', 'Desconeguda')}",
            trials=resultat_graf.get('final_ranking', [])
        )
        
        print(f"--- Petició completada amb èxit ---")
        return response

    except Exception as e:
        print(f"Error durant l'execució del graf: {e}")
        raise HTTPException(status_code=500, detail="Error intern processant l'agent d'IA.")