"""
Predykcja pojedynczego okna behawioralnego.

Model, scaler i thresholds.json muszą pochodzić z tego samego treningu.
W tej aplikacji predykcja jest prototypem wykrywania nietypowego zachowania,
a nie samodzielnym dowodem, że użytkownik jest lub nie jest właścicielem konta.
"""

import sys
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from huggingface_hub import snapshot_download

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
METADATA_PATH = SAVE_DIR / "model_metadata.json"

repo_dir = snapshot_download(
    repo_id="amaye15/autoencoder",
    repo_type="model",
    allow_patterns=["*.py", "config.json", "*.safetensors"],
)
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig


class BehaviorEvaluator:
    """Skaluje wektor cech, oblicza błąd rekonstrukcji i zwraca decyzję."""

    def __init__(self):
        self.features = [
            "dwell_time_avg",
            "flight_time_avg",
            "mouse_velocity_avg",
            "click_interval_avg",
            "mouse_distance_avg",
            "click_counts",
        ]

        self.scaler_path = SAVE_DIR / "scaler.pkl"
        self.weights_path = SAVE_DIR / "autoencoder_weights.pt"
        self.thresholds_path = SAVE_DIR / "thresholds.json"
        self.metadata_path = METADATA_PATH

        self.THRESHOLD_WARNING = None
        self.THRESHOLD_HIGH_RISK = None
        self.is_ready = False
        self.load_model()

    def load_model(self):
        """Ładuje wyłącznie komplet artefaktów z tego samego eksperymentu."""
        paths = [
            self.scaler_path, self.weights_path, self.thresholds_path,
            self.metadata_path,
        ]
        if not all(path.exists() for path in paths):
            print("Brakuje artefaktów modelu. Uruchom train.py, a następnie calculate_thresholds.py.")
            return

        try:
            with self.metadata_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
            with self.thresholds_path.open("r", encoding="utf-8") as f:
                thresholds = json.load(f)

            model_run_id = metadata.get("model_run_id")
            if not model_run_id or thresholds.get("model_run_id") != model_run_id:
                raise ValueError("Wagi/model_metadata.json i thresholds.json pochodzą z różnych eksperymentów.")

            warning_threshold = float(thresholds["THRESHOLD_WARNING"])
            high_risk_threshold = float(thresholds["THRESHOLD_HIGH_RISK"])
            if (
                not np.isfinite(warning_threshold)
                or not np.isfinite(high_risk_threshold)
                or warning_threshold >= high_risk_threshold
            ):
                raise ValueError("Wartości progów są nieprawidłowe.")

            if metadata.get("features") != self.features:
                raise ValueError("Lista cech w metadanych nie zgadza się z predict.py.")

            self.scaler = joblib.load(self.scaler_path)
            cfg = ClassicAutoencoderConfig(input_dim=len(self.features), latent_dim=3)
            self.model = AutoencoderForReconstruction(cfg)
            self.model.load_state_dict(
                torch.load(self.weights_path, map_location=torch.device("cpu"))
            )
            self.model.eval()

            self.THRESHOLD_WARNING = warning_threshold
            self.THRESHOLD_HIGH_RISK = high_risk_threshold
            self.model_run_id = model_run_id
            self.is_ready = True
            print(f"Załadowano model eksperymentu: {model_run_id}")
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            print(f"Nie udało się wczytać spójnego zestawu artefaktów modelu: {error}")
            self.is_ready = False

    def predict_window(self, data_dict):
        """Zwraca (MSE, decyzja); niekompletne okna są pomijane."""
        if not self.is_ready:
            return None, "model_not_trained"

        vector = []
        for feature in self.features:
            value = data_dict.get(feature)
            if value is None:
                return None, "skipped_incomplete_window"
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None, "skipped_incomplete_window"
            if not np.isfinite(value):
                return None, "skipped_incomplete_window"
            vector.append(value)

        # W czasie predykcji scaler jest tylko transformowany, nigdy dopasowywany ponownie.
        vector_scaled = self.scaler.transform([vector])
        inputs = torch.tensor(vector_scaled, dtype=torch.float32)

        with torch.no_grad():
            outputs = self.model(input_values=inputs, return_dict=True)
            loss = torch.nn.functional.mse_loss(outputs.reconstructed, inputs).item()

        if loss < self.THRESHOLD_WARNING:
            decision = "normal"
        elif loss < self.THRESHOLD_HIGH_RISK:
            decision = "observation"
        else:
            decision = "risk"

        return float(loss), decision
