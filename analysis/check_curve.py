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
    revision="0fa67db3688eba6a331057498a08ab90d3762f3f",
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
    print("\nEpoka | Train MSE (eval) | Val MSE (eval)")
    print("-" * 44)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out_train = model(input_values=X_train, return_dict=True)
        train_loss = torch.nn.functional.mse_loss(out_train.reconstructed, X_train)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_train_eval = model(input_values=X_train, return_dict=True)
            train_eval_loss = torch.nn.functional.mse_loss(out_train_eval.reconstructed, X_train).item()

            out_val = model(input_values=X_val, return_dict=True)
            val_loss = torch.nn.functional.mse_loss(out_val.reconstructed, X_val).item()

        history.append({"epoch": epoch, "train_mse": train_eval_loss, "val_mse": val_loss})

        if epoch in {1, 10, 25, 50, 75, 100} or epoch % 50 == 0:
            print(f"{epoch:5d} | {train_eval_loss:16.4f} | {val_loss:14.4f}")

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(LOG_CSV_PATH, index=False)

    max_train = hist_df.loc[hist_df["train_mse"].idxmax()]
    max_val = hist_df.loc[hist_df["val_mse"].idxmax()]
    best_val = hist_df.loc[hist_df["val_mse"].idxmin()]
    ep100 = hist_df.loc[hist_df["epoch"] == 100].iloc[0]
    ep500 = hist_df.loc[hist_df["epoch"] == 500].iloc[0]

    print("\nPodsumowanie:")
    print(f"Maks. Train MSE (eval): {max_train['train_mse']:.4f} w epoce {int(max_train['epoch'])}")
    print(f"Maks. Val MSE (eval):   {max_val['val_mse']:.4f} w epoce {int(max_val['epoch'])}")
    print(f"Epoka 100 -> Train: {ep100['train_mse']:.4f} | Val: {ep100['val_mse']:.4f}")
    print(f"Najniższy Val MSE:      {best_val['val_mse']:.4f} w epoce {int(best_val['epoch'])}")
    print(f"Epoka 500 -> Train: {ep500['train_mse']:.4f} | Val: {ep500['val_mse']:.4f}")
    print(f"Zapisano pełną tabelę epok do: {LOG_CSV_PATH}")

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.5))
        plt.plot(hist_df["epoch"], hist_df["train_mse"], label="Błąd treningowy")
        plt.plot(hist_df["epoch"], hist_df["val_mse"], label="Błąd walidacyjny")
        plt.axvline(100, color="gray", linestyle="--", label="Wybrana liczba epok (100)")
        plt.xlabel("Epoka")
        plt.ylabel("Błąd rekonstrukcji (MSE)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_PATH, dpi=300)
        print(f"Zapisano wykres do: {PLOT_PATH}")
    except ImportError:
        print("Brak biblioteki matplotlib. Nie zapisano wykresu krzywej uczenia.")


if __name__ == "__main__":
    main()