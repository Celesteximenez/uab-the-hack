import xml.etree.ElementTree as ET
from pathlib import Path

def load_trec_topics(file_path: str) -> dict:
    """
    Llegeix l'arxiu XML de TREC i retorna un diccionari on la clau és el número 
    de pacient (topic number) i el valor és la seva història clínica en text lliure.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No s'ha trobat l'arxiu a la ruta: {file_path}")
        
    tree = ET.parse(path)
    root = tree.getroot()
    
    patients = {}
    for topic in root.findall('topic'):
        patient_id = topic.get('number')
        if patient_id and topic.text:
            # Extraiem el text i eliminem salts de línia estranys per no confondre l'LLM
            clinical_text = topic.text.strip().replace('\n', ' ')
            # Neteja d'espais dobles
            clinical_text = ' '.join(clinical_text.split())
            patients[patient_id] = clinical_text
            
    return patients

# --- BLOC DE PROVA ---
# Aquest bloc només s'executarà si corres aquest arxiu directament.
# Serveix per comprovar que tot funciona abans de passar a FastAPI.
if __name__ == "__main__":
    # Com que estem a la carpeta /src, la carpeta /data està un nivell per sobre
    arxiu_prova = Path(__file__).parent.parent / "data" / "topics2021.xml"
    
    try:
        pacients = load_trec_topics(arxiu_prova)
        print(f"Èxit! S'han carregat {len(pacients)} pacients.")
        
        # Mostrem una petita previsualització del primer pacient
        primer_id = list(pacients.keys())[0]
        print(f"\n--- Previsualització Pacient {primer_id} ---")
        print(f"{pacients[primer_id][:250]}...")
        
    except Exception as e:
        print(f"Hi ha hagut un error: {e}")