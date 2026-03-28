import pandas as pd
import numpy as np
import ast
from sklearn.preprocessing import MultiLabelBinarizer

# ==========================================
# 1. TRIAGE MAPPING (The Medical Logic)
# ==========================================
# I have mapped the top DDXPlus pathologies to Triage Levels based on general medical guidelines.
# You (or a doctor) should review this list.
TRIAGE_MAP = {
    # --- RED (Emergency: Hospital NOW) ---
    'Anaphylaxis': 'Red',
    'Acute pulmonary edema': 'Red',
    'Pulmonary embolism': 'Red',
    'Myocarditis': 'Red',
    'Sepsis': 'Red',  # Assuming it exists or similar severe infections
    'Spontaneous pneumothorax': 'Red',
    'Acute otitis media': 'Yellow', # Can be painful but usually not fatal immediately, debatably Green/Yellow

    # --- YELLOW (Urgent: 24 Hours) ---
    'Pneumonia': 'Yellow',
    'HIV (initial infection)': 'Yellow',
    'Chagas': 'Yellow',
    'Tuberculosis': 'Yellow',
    'Influenza': 'Yellow',
    'Bronchitis': 'Yellow',
    'Cluster headache': 'Yellow', # Severe pain
    'Anemia': 'Yellow', 

    # --- GREEN (Routine: Self-care/GP 3 days) ---
    'URTI': 'Green',
    'Viral pharyngitis': 'Green',
    'Allergic sinusitis': 'Green',
    'Localized edema': 'Green',
    'Larygospasm': 'Green', # Transient
    'Gastroesophageal reflux': 'Green',
    'Inguinal hernia': 'Green',
    # Add other 40 diseases here...
}

def load_and_process(file_path, sample_size=50000):
    print(f"Loading {sample_size} rows from {file_path}...")
    
    # 1. Load Data (Sampling to save RAM)
    df = pd.read_csv(file_path).sample(n=sample_size, random_state=42)
    
    # 2. Map Target (Pathology -> Triage)
    print("Mapping Pathologies to Triage Labels...")
    df['TRIAGE'] = df['PATHOLOGY'].map(TRIAGE_MAP)
    
    # Fill unknown diseases with 'Green' (Safe default for dataset, NOT for real life) 
    # or drop them. Here we mark them as 'Unknown' to see what we missed.
    df['TRIAGE'] = df['TRIAGE'].fillna('Check_Mapping')
    
    # Show us what diseases we missed in the map
    missed = df[df['TRIAGE'] == 'Check_Mapping']['PATHOLOGY'].unique()
    if len(missed) > 0:
        print(f"WARNING: The following diseases need to be added to TRIAGE_MAP: {missed[:5]}...")

    # 3. Process Evidences (The hard part)
    # Convert string "['E_1', 'E_2']" -> Actual List ['E_1', 'E_2']
    print("Parsing Evidence codes...")
    df['EVIDENCES_LIST'] = df['EVIDENCES'].apply(ast.literal_eval)
    
    # 4. One-Hot Encoding (Creating the Training Matrix)
    print("Binarizing features (Creating 1/0 columns)...")
    mlb = MultiLabelBinarizer(sparse_output=True) # Sparse saves RAM
    evidence_matrix = mlb.fit_transform(df['EVIDENCES_LIST'])
    
    # Get feature names (E_48, E_50...)
    feature_names = mlb.classes_
    
    # Convert back to a DataFrame (Dense) for XGBoost
    # Note: For 50k rows this is fine. For 1M rows, keep it sparse.
    features_df = pd.DataFrame.sparse.from_spmatrix(evidence_matrix, columns=feature_names)
    
    # 5. Combine and Save
    final_df = pd.concat([df[['AGE', 'SEX', 'PATHOLOGY', 'TRIAGE']].reset_index(drop=True), features_df], axis=1)
    
    print(f"\nSuccess! Processed data shape: {final_df.shape}")
    print("First 5 rows of Triage labels:")
    print(final_df['TRIAGE'].value_counts())
    
    return final_df

# ==========================================
# EXECUTION
# ==========================================
file_path = "train.csv"  # Your file

# Run processing
df_ready = load_and_process(file_path, sample_size=50000)

# Save for training
df_ready.to_csv("triage_training_data.csv", index=False)
print("Saved to 'triage_training_data.csv'")