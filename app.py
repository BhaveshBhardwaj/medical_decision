import numpy as np
import xgboost as xgb
import joblib
import json
import os
from scipy.sparse import hstack, csr_matrix

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_FILE = "ddx_model_robust.json"
ENCODER_SYMPTOMS = "encoder_symptoms.pkl"
DECODER_PATHOLOGY = "decoder_pathology.pkl"
EVIDENCES_JSON = "data/release_evidences.json"

# 1. TRIAGE KNOWLEDGE BASE
TRIAGE_MAP = {
    'Red': [
        'Anaphylaxis', 'Acute pulmonary edema', 'Pulmonary embolism', 'Myocarditis', 
        'Sepsis', 'Spontaneous pneumothorax', 'Possible NSTEMI / STEMI', 'Unstable angina', 
        'Boerhaave', 'Guillain-Barré syndrome', 'Myasthenia gravis', 'Ebola', 'Panic attack'
    ],
    'Yellow': [
        'Pneumonia', 'HIV (initial infection)', 'Chagas', 'Tuberculosis', 'Influenza', 
        'Bronchitis', 'Cluster headache', 'Anemia', 'Sarcoidosis', 'Pericarditis', 
        'Atrial fibrillation', 'Pancreatic neoplasm', 'Acute otitis media', 'Appendicitis'
    ]
}

# 2. KEYWORD DICTIONARY (The Fix)
# Maps simple English terms -> The specific DDXPlus Codes
# This prevents "Unknown Symptom" errors.
KEYWORD_MAP = {
    "fever": "E_91",
    "high fever": "E_91",
    "cough": "E_201",
    "chest pain": "E_55",      # General pain
    "chest pain at rest": "E_14", # Specific dangerous pain
    "pain chest": "E_55",
    "shortness of breath": "E_66",
    "breathless": "E_66",
    "sweating": "E_50",
    "sweat": "E_50",
    "palpitations": "E_155",
    "heart racing": "E_155",
    "runny nose": "E_181",
    "congestion": "E_181",
    "sore throat": "E_97",
    "pain swallowing": "E_97",
    "vomiting": "E_211",
    "nausea": "E_148",
    "diarrhea": "E_51",
    "dizziness": "E_82",
    "lightheaded": "E_82",
    "rash": "E_129",
    "skin lesion": "E_129"
}

class TriageAI:
    def __init__(self):
        print("Loading AI Brain...")
        self.model = xgb.Booster()
        self.model.load_model(MODEL_FILE)
        
        self.mlb = joblib.load(ENCODER_SYMPTOMS)
        self.le_pathology = joblib.load(DECODER_PATHOLOGY)
        
        # Load the raw JSON just in case we need fallback lookups
        with open(EVIDENCES_JSON, 'r') as f:
            self.evidence_db = json.load(f)
            
        print("System Ready.")

    def get_symptom_code(self, user_text):
        user_text = user_text.lower().strip()
        
        # 1. Check the Manual Keyword Map (Fast & Accurate)
        if user_text in KEYWORD_MAP:
            return KEYWORD_MAP[user_text]
            
        # 2. Deep Search in the JSON Database
        # Checks if user text is inside the Question (e.g. "Do you have...")
        for code, data in self.evidence_db.items():
            question = data.get('question_en', '').lower()
            if user_text in question:
                return code
                
        return None

    def predict(self, symptoms_list, age, sex):
        active_codes = []
        print(f"\n--- Processing Patient (Age: {age}, Sex: {sex}) ---")
        
        for s in symptoms_list:
            code = self.get_symptom_code(s)
            if code:
                active_codes.append(code)
                print(f"   Mapped '{s}' -> {code}")
            else:
                print(f"   WARNING: Unknown symptom '{s}' (ignored)")

        if not active_codes:
            return "Error", "No valid symptoms found."

        # Vectorize
        x_symptoms = self.mlb.transform([active_codes])
        sex_val = 1 if sex == 'M' else 0
        age_norm = age / 100.0
        x_final = hstack([x_symptoms, csr_matrix([[sex_val]]), csr_matrix([[age_norm]])])
        
        # Predict
        dtest = xgb.DMatrix(x_final)
        probs = self.model.predict(dtest)[0] 
        
        # Decode
        top3_indices = probs.argsort()[-3:][::-1]
        
        final_triage = "Green"
        primary_reason = ""
        
        print("\n--- AI Diagnosis ---")
        for i, idx in enumerate(top3_indices):
            disease = self.le_pathology.inverse_transform([idx])[0]
            confidence = probs[idx] * 100
            
            color = "Green"
            if disease in TRIAGE_MAP['Red']: color = "Red"
            elif disease in TRIAGE_MAP['Yellow']: color = "Yellow"
            
            print(f"   {i+1}. {disease} ({confidence:.1f}%) -> {color}")
            
            # Logic for Primary Reason (What to show the user)
            if i == 0: 
                primary_reason = f"Suspected {disease}"
            
            # Triage Logic (The Safety Net)
            if color == "Red" and confidence > 1.0: # STRICT: If 1% chance of Emergency, flag it
                final_triage = "Red"
                primary_reason = f"Possible {disease} (Emergency)"
            elif color == "Yellow" and final_triage != "Red" and confidence > 15.0:
                final_triage = "Yellow"

        return final_triage, primary_reason

if __name__ == "__main__":
    bot = TriageAI()
    
    # CASE 1: Heart Attack (Now using mapped keywords)
    triage, reason = bot.predict(
        symptoms_list=["chest pain at rest", "palpitations", "sweating"], 
        age=65, 
        sex='M'
    )
    print(f"RESULT: {triage.upper()} -> {reason}")
    
    # CASE 2: Flu
    triage, reason = bot.predict(
        symptoms_list=["cough", "runny nose", "sore throat", "fever"], 
        age=25, 
        sex='F'
    )
    print(f"RESULT: {triage.upper()} -> {reason}")