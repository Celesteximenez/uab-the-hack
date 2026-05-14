import requests
from typing import List

def search_clinical_trials(condition: str, max_results: int = 3) -> List[dict]:
    """
    Cerca assajos clínics actius a ClinicalTrials.gov (API v2).
    Aplica filtres per descarregar només els camps estrictament necessaris
    i estalviar tokens de l'LLM.
    """
    base_url = "https://clinicaltrials.gov/api/v2/studies"
    
    # Paràmetres estratègics per a la cerca
    params = {
        "query.cond": condition, # Condició mèdica (ex: "Asthma", "Diabetes")
        "pageSize": max_results,
        # DEMANEM NOMÉS ALLÒ QUE NECESSITEM:
        "fields": "NCTId,BriefTitle,EligibilityCriteria", 
        "filter.overallStatus": "RECRUITING" # Només assajos que accepten pacients ara
    }
    
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()
        
        trials = []
        for study in data.get("studies", []):
            # L'API v2 té una estructura molt anidada, hem de navegar-hi
            protocol = study.get("protocolSection", {})
            ident = protocol.get("identificationModule", {})
            eligibility = protocol.get("eligibilityModule", {})
            
            nct_id = ident.get("nctId", "Sense ID")
            title = ident.get("briefTitle", "Sense Títol")
            criteria = eligibility.get("eligibilityCriteria", "Criteris no especificats")
            
            # Només afegim si realment hi ha criteris a avaluar
            if criteria != "Criteris no especificats":
                trials.append({
                    "id": nct_id,
                    "title": title,
                    "criteria": criteria
                })
                
        return trials

    except requests.exceptions.RequestException as e:
        print(f"Error connectant a l'API de ClinicalTrials: {e}")
        return []

# --- BLOC DE PROVA ---
if __name__ == "__main__":
    malaltia_prova = "Asthma"
    print(f"Buscant els {3} millors assajos per a '{malaltia_prova}'...")
    
    assajos = search_clinical_trials(malaltia_prova, max_results=3)
    
    if assajos:
        print(f"\nÈxit! S'han trobat {len(assajos)} assajos.")
        for t in assajos:
            print(f"\nID: {t['id']}")
            print(f"Títol: {t['title']}")
            # Imprimim només els primers 150 caràcters dels criteris per no omplir la pantalla
            print(f"Criteris (inici): {t['criteria'][:150]}...")
    else:
        print("No s'han trobat resultats.")