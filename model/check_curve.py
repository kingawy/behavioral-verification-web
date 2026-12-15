import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.preprocessing import StandardScaler

repo_dir = snapshot_download(
    repo_id="amaye15/autoencoder",
    repo_type="model",
    allow_patterns=["*.py", "config.json"],
)
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"
LOG_CSV_PATH = PROJECT_DIR / "data" / "learning_curve_log.csv"
PLOT_PATH = PROJECT_DIR / "data" / "learning_curve.png"

FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "mouse_distance_avg",
    "click_counts",
]

EPOCHS = 500

def main():
    if not CSV_PATH.exists():
        print(f"Nie znaleziono pliku CSV z danymi: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    torch.manual_seed(42)
    np.random.seed(42)

    normal_sessions = df[df["label"] == "owner_normal"]["session_id"].unique()
    split_idx = int(len(normal_sessions) * 0.8)
    train_sessions = normal_sessions[:split_idx]
    val_sessions = normal_sessions[split_idx:]

    train_df = df[
        (df["label"] == "owner_normal") & (df["session_id"].isin(train_sessions))
    ].dropna(subset=FEATURES)
    val_df = df[
        (df["label"] == "owner_normal") & (df["session_id"].isin(val_sessions))
    ].dropna(subset=FEATURES)

    print(f"Okna treningowe: {len(train_df)} | Okna walidacyjne: {len(val_df)}")

    scaler = StandardScaler()
    X_train = torch.tensor(scaler.fit_transform(train_df[FEATURES].values), dtype=torch.float32)
    X_val = torch.tensor(scaler.transform(val_df[FEATURES].values), dtype=torch.float32)

    cfg = ClassicAutoencoderConfig(input_dim=6, latent_dim=3)
    model = AutoencoderForReconstruction(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = []
    print("\nEpoka | Train MSE | Val MSE")
    print("-" * 30)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out_train = model(input_values=X_train, return_dict=True)
        train_loss = torch.nn.functional.mse_loss(out_train.reconstructed, X_train)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_val = model(input_values=X_val, return_dict=True)
            val_loss = torch.nn.functional.mse_loss(out_val.reconstructed, X_val).item()

        history.append({"epoch": epoch, "train_mse": train_loss.item(), "val_mse": val_loss})

        if epoch in {1, 10, 25, 50, 75, 100} or epoch % 50 == 0:
            print(f"{epoch:5d} | {train_loss.item():9.4f} | {val_loss:7.4f}")

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(LOG_CSV_PATH, index=False)

    best_row = hist_df.loc[hist_df["val_mse"].idxmin()]
    print("\nPodsumowanie:")
    print(f"Najniższy Val MSE: {best_row['val_mse']:.4f} w epoce {int(best_row['epoch'])}")
    print(f"Zapisano pełną tabelę epok do: {LOG_CSV_PATH}")

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.5))
        plt.plot(hist_df["epoch"], hist_df["train_mse"], label="Train MSE (trening)")
        plt.plot(hist_df["epoch"], hist_df["val_mse"], label="Val MSE (walidacja)")
        plt.axvline(100, color="gray", linestyle="--", label="Aktualna granica (100 epok)")
        plt.xlabel("Epoka")
        plt.ylabel("Błąd rekonstrukcji (MSE)")
        plt.title("Krzywa uczenia autoenkodera (500 epok)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_PATH, dpi=200)
        print(f"Zapisano wykres do: {PLOT_PATH}")
    except ImportError:
        print("Brak biblioteki matplotlib. Nie zapisano wykresu krzywej uczenia.")


if __name__ == "__main__":
    main()