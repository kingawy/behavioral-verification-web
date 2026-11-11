import sys
import joblib 
import pandas as pd
import torch
import numpy as np
from pathlib import Path
from huggingface_hub import snapshot_download
from sklearn.preprocessing import StandardScaler

repo_dir = snapshot_download(
    repo_id='amaye15/autoencoder', 
    repo_type='model',
    allow_patterns=["*.py", "config.json", "*.safetensors"]
)
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"
SCORED_CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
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
    """Główna funkcja wykonująca proces uczenia maszynowego i przeliczania błędó MSE."""

    if not CSV_PATH.exists():
        print(f"Nie znaleziono pliku CSV z danymi: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)

    torch.manual_seed(42)
    np.random.seed(42)

    #podział na poziomie sesji 
    normal_sessions = df[df['label'] == 'owner_normal']['session_id'].unique()

    train_sessions = normal_sessions[:88]  # 80% sesji do treningu

    train_df = df[(df['label'] == 'owner_normal') & (df['session_id'].isin(train_sessions))].copy()
    clean_train_df = train_df.dropna(subset=FEATURES).copy()  

    print(f"Liczba kompletnych okien w zbiorze treningowym: {len(clean_train_df)}")

    if len(clean_train_df) == 0:
        print("Brak danych do treningu. Upewnij się, że dane są poprawnie zapisane.")
        return

    #dopasowanie skalera do zbioru treningowego owner_normal
    X_train = clean_train_df[FEATURES].values
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)


    #inicjalizacja modelu z huggingface
    cfg = ClassicAutoencoderConfig(input_dim=6, latent_dim=3)
    model = AutoencoderForReconstruction(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  #lr - szybkość uczenia
    inputs = torch.tensor(X_train_scaled, dtype=torch.float32)
    model.train()

    #trening 100 epok
    print("Rozpoczęcie treningu autoenkodera:")
    for epoch in range(100):
        optimizer.zero_grad()
        outputs = model(input_values=inputs, return_dict=True)
        loss = torch.nn.functional.mse_loss(outputs.reconstructed, inputs)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoka [{epoch + 1}/100], Loss: {loss.item():.4f}")

    #zapis modelu i skalera

    torch.save(model.state_dict(), SAVE_DIR / "autoencoder_weights.pt")
    joblib.dump(scaler, SAVE_DIR / "scaler.pkl")

    print(f"Zapisano model i scaler w katalogu: {SAVE_DIR}")


    #przelicznie błędów MSE dla wszystkich okien w zbiorze danych
    print("Przeliczanie błędów MSE dla wszystkich okien w zbiorze danych...")
    model.eval()

    mse_losses = []
    for idx, row in df.iterrows():
        vector = row[FEATURES].values
        if any(pd.isna(v) for v in vector):
            mse_losses.append(np.nan)  # pomijamy okna z brakującymi danymi
        else:
            vector_scaled = scaler.transform([vector])
            vector_tensor = torch.tensor(vector_scaled, dtype=torch.float32)
            with torch.no_grad():
                outputs = model(input_values=vector_tensor, return_dict=True)
                loss = torch.nn.functional.mse_loss(outputs.reconstructed, vector_tensor).item()
                mse_losses.append(loss)

    df['reconstruction_loss'] = mse_losses
    df.to_csv(SCORED_CSV_PATH, index=False)
    print(f"Zapisano dane z błędami MSE: {SCORED_CSV_PATH}")

    #podsumowanie 
    print("Podsumowanie błędów MSE:")
    stats = df.groupby('label')['reconstruction_loss'].agg(['count','mean', 'std', 'min', 'max'])
    print(stats)

if __name__ == "__main__":
    train()