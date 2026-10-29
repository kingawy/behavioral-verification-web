import pandas as pd
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
THRESHOLDS_PATH = PROJECT_DIR / "model" / "saved_model" / "thresholds.json"

if not CSV_PATH.exists():
    print(f"Nie znaleziono pliku CSV z danymi: {CSV_PATH}")
    exit()

df = pd.read_csv(CSV_PATH)

normal_sessions = df[df['label'] == 'owner_normal']['session_id'].unique()
validation_sessions = normal_sessions[70:]  # 30% sesji do walidacji

validation_df = df[(df['session_id'].isin(validation_sessions)) & (df['reconstruction_loss'].notna())]
validation_losses = validation_df['reconstruction_loss']

print(f"Liczba okien walidacyjnych: {len(validation_losses)}")

if validation_losses.empty:
    print("Brak danych walidacyjnych do obliczenia progów.")
    exit()

#obliczenie kwantyli dla tetha_low
q95 = validation_losses.quantile(0.95)
q99 = validation_losses.quantile(0.99)

print(f"95. percentyl: {q95}")
print(f"99. percentyl: {q99}")

#sprawdzenie rozkładu dla rush i fatigue
rush_losses = df[(df['label'] == 'owner_rush') & (df['reconstruction_loss'].notna())]['reconstruction_loss']
fatigue_losses = df[(df['label'] == 'owner_fatigue') & (df['reconstruction_loss'].notna())]['reconstruction_loss']

print(f"Rozkład dla stanów zaburzonych:")
if not rush_losses.empty:
    print(f"owner_rush - p90: {rush_losses.quantile(0.90)} , max: {rush_losses.max()}")
    print(f'owner_rush - p95: {rush_losses.quantile(0.95)}')
if not fatigue_losses.empty:
    print(f"owner_fatigue - p90: {fatigue_losses.quantile(0.90)} , max: {fatigue_losses.max()}")
    print(f"owner_fatigue - p95: {fatigue_losses.quantile(0.95)}")


    #zapis progó do pliku JSON
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "THRESHOLD_WARNING": q95,
        "THRESHOLD_HIGH_RISK": q99
    }

    with THRESHOLDS_PATH.open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=4)
    print(f"Zapisano progi do pliku JSON: {THRESHOLDS_PATH}")