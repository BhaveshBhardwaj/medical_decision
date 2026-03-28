# Medical Decision

A machine learning project for medical decision support using diagnostic evidence and conditions.

## Project Structure

- `app.py` - Main application file
- `train.py` - Model training script
- `preprocessing.py` - Data preprocessing utilities
- `check_dataset.py` - Dataset validation and inspection
- `ddx_model_robust.json` - Trained model file
- `data/` - Data directory containing training, validation, and test datasets
  - `train.csv` - Training data
  - `validate.csv` - Validation data
  - `test.csv` - Test data
  - `release_conditions.json` - Medical conditions reference
  - `release_evidences.json` - Medical evidences reference

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   python app.py
   ```

3. Train the model:
   ```bash
   python train.py
   ```

## Data

The project uses medical diagnostic data including:
- Conditions: Medical conditions from `release_conditions.json`
- Evidences: Medical evidences from `release_evidences.json`
- Datasets: Training, validation, and test splits

## License

This project is provided as-is.
