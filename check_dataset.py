import pandas as pd
import os

def inspect_dataset(file_path):
    print(f"--- INSPECTING: {os.path.basename(file_path)} ---")
    
    # 1. Load the Data
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            df = pd.read_json(file_path)
        elif file_path.endswith('.parquet'):
            df = pd.read_parquet(file_path)
        else:
            print("Error: Unsupported file format. Please use CSV, JSON, or PARQUET.")
            return
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # 2. Structure & Types
    print("\n[1] DATA STRUCTURE")
    print(f"Rows (Patients/Cases): {df.shape[0]}")
    print(f"Columns (Features):    {df.shape[1]}")
    print("\n--- Column Types ---")
    print(df.dtypes)

    # 3. Preview Data
    print("\n[2] DATA PREVIEW (First 3 Rows)")
    print(df.head(3))

    # 4. Missing Value Check (Critical for Medical Data)
    print("\n[3] MISSING VALUES")
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    if missing_data.empty:
        print("Great! No missing values found.")
    else:
        print("Warning! Missing values detected:")
        print(missing_data.sort_values(ascending=False))

    # 5. Unique Values (Cardionality)
    # This helps identify which columns are categorical (e.g., 'Sex', 'Pathology')
    # and which are continuous (e.g., 'Age', 'Temperature').
    print("\n[4] UNIQUE VALUE COUNTS (Top 10 columns with fewest unique values)")
    unique_counts = df.nunique().sort_values()
    print(unique_counts.head(10))

    # 6. Target Distribution Analysis (If applicable)
    # We look for columns that might be your 'Target' (Diagnosis/Triage)
    print("\n[5] POTENTIAL TARGET ANALYSIS")
    potential_targets = [col for col in df.columns if 'pathology' in col.lower() or 'diagnosis' in col.lower() or 'triage' in col.lower() or 'target' in col.lower()]
    
    if potential_targets:
        for target in potential_targets:
            print(f"\nDistribution for '{target}':")
            print(df[target].value_counts(normalize=True).head(5)) # Show percentages of top 5 classes
            print("... (showing top 5 only)")
    else:
        print("No obvious target column found (looked for 'pathology', 'diagnosis', 'triage').")

    return df

# ==========================================
# CHANGE THIS PATH TO YOUR FILE LOCATION
# ==========================================
file_path = "data/train.csv"  # Example: "data/release_train_patients.csv"

# Run the inspection
if __name__ == "__main__":
    df = inspect_dataset(file_path)