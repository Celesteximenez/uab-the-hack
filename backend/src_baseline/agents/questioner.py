import os
from typing import List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# Carreguem configuració
load_dotenv()

# Model de dades per a la sortida estructurada
class ClinicalQuestion(BaseModel):
    original_gap: str = Field(description="El buit d'informació original.")
    refined_question: str = Field(description="La pregunta clínica refinada i professional per al metge.")
    expected_data_type: str = Field(description="Tipus de dada esperada: 'boolean', 'numeric', o 'text'.")

class QuestionList(BaseModel):
    questions: List[ClinicalQuestion]

# Inicialitzem el model Flash per a més rapidesa
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
parser = JsonOutputParser(pydantic_object=QuestionList)

def refine_missing_info_questions(missing_info_list: List[str]) -> List[dict]:
    """
    Agafa una llista de dubtes o buits d'informació i els converteix en 
    preguntes clíniques formals i estructurades.
    """
    if not missing_info_list:
        return []

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Ets un assistent de recerca clínica expert. 
        La teva missió és transformar buits d'informació en preguntes mèdiques precises.
        
        REGLERES:
        1. Les preguntes han de ser directes (ex: 'Quin és el valor de Creatinina?' en lloc de 'Necessitem saber la creatinina').
        2. Sigues professional i utilitza terminologia mèdica correcta.
        3. Identifica si la resposta hauria de ser un Sí/No (boolean), un número (numeric) o una explicació (text).
        
        INSTRUCCIONS DE FORMAT:
        {format_instructions}
        """),
        ("human", "Aquí tens els buits d'informació trobats: {gaps}")
    ])

    chain = prompt | llm | parser

    try:
        result = chain.invoke({
            "gaps": ", ".join(missing_info_list),
            "format_instructions": parser.get_format_instructions()
        })
        return result.get("questions", [])
    except Exception as e:
        print(f"Error refinant preguntes: {e}")
        return [{"original_gap": g, "refined_question": g, "expected_data_type": "text"} for g in missing_info_list]

# --- BLOC DE PROVA ---
if __name__ == "__main__":
    test_gaps = [
        "No se sabe si tiene problemas de riñón",
        "Valor de la hemoglobina glicosilada",
        "¿Ha tomado esteroides antes?"
    ]
    print("Refinant preguntes clíniques...")
    preguntes = refine_missing_info_questions(test_gaps)
    for p in preguntes:
        print(f"\n- [{p['expected_data_type'].upper()}] {p['refined_question']}")