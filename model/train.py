import sys
import joblib 
import pandas as pd
import torch
from pathlib import Path
from huggingface_hub import snapshot_download
from sklearn.preprocessing import StandardScaler

repo_dir = snapshot_download(repo_id='amaye15/autoencoder', repo_type='model')
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "mouse_distance_avg",
    "click_counts",
]

def train():
    """Główna funkcja wykonująca proces uczenia maszynowego."""

    if not CSV_PATH.exists():
        print(f"Nie znaleziono pliku CSV z danymi: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)

    #filtrowanie danych treningowych  / wybieram te rekordy które mają etykietę 'normal' i odrzuca NULLE
    clean_df = df[(df['label'] == 'owner_normal')].dropna(subset=FEATURES).copy()

    print(f"Liczba okien z bazy: {len(df)}")
    print(f"Liczba okien bez NULL dla 'owner_normal': {len(clean_df)}")

    if len(clean_df) == 0:
        print("Brak danych do treningu. Upewnij się, że dane są poprawnie zapisane w bazie danych.")
        return

    X = clean_df[FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    cfg = ClassicAutoencoderConfig(input_dim=6, latent_dim=3)
    model = AutoencoderForReconstruction(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  #lr - szybkość uczenia
    inputs = torch.tensor(X_scaled, dtype=torch.float32)
    model.train()

    for epoch in range(100):
        optimizer.zero_grad()
        outputs = model(input_values=inputs, return_dict=True)
        loss = torch.nn.functional.mse_loss(outputs.reconstructed, inputs)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoka [{epoch + 1}/100], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), SAVE_DIR / "autoencoder_weights.pt")
    joblib.dump(scaler, SAVE_DIR / "scaler.pkl")

    print(f"Zapisano model i scaler w katalogu: {SAVE_DIR}")

if __name__ == "__main__":
    train()