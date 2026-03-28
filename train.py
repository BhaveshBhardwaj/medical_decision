import pandas as pd
import numpy as np
import ast
import xgboost as xgb
import joblib
import json
import os
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.metrics import accuracy_score, log_loss

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "validate.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
CONDITIONS_PATH = os.path.join(DATA_DIR, "release_conditions.json")
MODEL_FILE = "ddx_model_robust.json"

def get_all_diseases():
    """Reads the JSON to find the exact list of 49 possible diseases (Ground Truth)."""
    with open(CONDITIONS_PATH, 'r') as f:
        data = json.load(f)
    return list(data.keys())

def load_and_vectorize(csv_path, mlb_encoder=None, fit=False, label_encoder=None):
    print(f"   Reading {csv_path}...")
    df = pd.read_csv(csv_path, usecols=['AGE', 'SEX', 'PATHOLOGY', 'EVIDENCES'])
    
    # 1. Parse Symptoms (String -> List)
    df['EVIDENCES_LIST'] = df['EVIDENCES'].apply(ast.literal_eval)
    
    # 2. Vectorize Symptoms (Sparse Matrix)
    if fit:
        mlb = MultiLabelBinarizer(sparse_output=True)
        X_symptoms = mlb.fit_transform(df['EVIDENCES_LIST'])
        joblib.dump(mlb, 'encoder_symptoms.pkl')
    else:
        # FIX: Assign mlb so the return statement doesn't crash
        mlb = mlb_encoder 
        # Note: The warning "unknown class(es)" is normal here. 
        # It just means the validation set has a rare symptom combination not seen in training.
        # Scikit-learn ignores it safely.
        X_symptoms = mlb_encoder.transform(df['EVIDENCES_LIST'])

    # 3. Process Demographics
    sex_binary = df['SEX'].map({'F': 0, 'M': 1}).values.reshape(-1, 1)
    age_norm = (df['AGE'] / 100.0).values.reshape(-1, 1)
    
    # 4. Combine Features
    from scipy.sparse import hstack, csr_matrix
    X = hstack([X_symptoms, csr_matrix(sex_binary), csr_matrix(age_norm)])
    
    # 5. Encode Target (Disease)
    y = label_encoder.transform(df['PATHOLOGY'])
        
    return X, y, mlb

def train_pipeline():
    print("--- 1. INITIALIZATION ---")
    all_diseases = get_all_diseases()
    le_pathology = LabelEncoder()
    le_pathology.fit(all_diseases)
    joblib.dump(le_pathology, 'decoder_pathology.pkl')
    print(f"   Registered {len(le_pathology.classes_)} unique diseases from JSON.")

    print("\n--- 2. PREPARING DATA ---")
    # Load TRAIN
    X_train, y_train, mlb = load_and_vectorize(TRAIN_PATH, fit=True, label_encoder=le_pathology)
    print(f"   Train Data: {X_train.shape} (Features: {X_train.shape[1]})")

    # Load VALIDATE (Now safely uses the 'mlb' from training)
    X_val, y_val, _ = load_and_vectorize(VAL_PATH, mlb_encoder=mlb, label_encoder=le_pathology)
    print(f"   Val Data:   {X_val.shape}")

    print("\n--- 3. TRAINING XGBOOST (ROBUST MODE) ---")
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        'objective': 'multi:softprob',
        'num_class': len(le_pathology.classes_),
        'eta': 0.05,             
        'max_depth': 8,          
        'subsample': 0.8,        
        'colsample_bytree': 0.8, 
        'lambda': 1.0,           
        'alpha': 0.1,            
        'device': 'cuda',
        'tree_method': 'hist',
        'eval_metric': ['mlogloss', 'merror']
    }

    watchlist = [(dtrain, 'train'), (dval, 'validate')]
    
    model = xgb.train(
        params, 
        dtrain, 
        num_boost_round=1000, 
        evals=watchlist, 
        early_stopping_rounds=20, 
        verbose_eval=10
    )
    
    print("   Training complete.")

    print("\n--- 4. FINAL TEST ---")
    X_test, y_test, _ = load_and_vectorize(TEST_PATH, mlb_encoder=mlb, label_encoder=le_pathology)
    dtest = xgb.DMatrix(X_test, label=y_test)
    
    # Predict
    y_prob = model.predict(dtest) 
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_prob, labels=list(range(len(le_pathology.classes_))))
    
    print(f"   TEST ACCURACY: {acc * 100:.2f}%")
    print(f"   TEST LOG LOSS: {loss:.4f}")
    
    # Top-3 Accuracy Check
    top3_idx = np.argsort(y_prob, axis=1)[:, -3:]
    top3_acc = np.mean([1 if y_test[i] in top3_idx[i] else 0 for i in range(len(y_test))])
    print(f"   TOP-3 ACCURACY: {top3_acc * 100:.2f}%")

    print("\n--- 5. SAVING ---")
    model.save_model(MODEL_FILE)
    print(f"   Saved to {MODEL_FILE}")

if __name__ == "__main__":
    train_pipeline()