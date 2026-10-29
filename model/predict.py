import sys
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from huggingface_hub import snapshot_download

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"

repo_dir = snapshot_download(
    repo_id='amaye15/autoencoder', 
    repo_type='model',
    allow_patterns=["*.py", "config.json", "*.safetensors"]
)
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig

class BehaviorEvaluator:
    """Klasa przetwarzająca wektory behawioralne na żywo."""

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
 
        #wstępne progi błędu klasyfikujące stopnień ryzyka
        self.THRESHOLD_WARNING = None
        self.THRESHOLD_HIGH_RISK = None

        self.is_ready = False
        self.load_model()

    def load_model(self):
        """Ładuje model autoenkodera i skalera z pamięci."""
        if not (self.scaler_path.exists() and self.weights_path.exists() and self.thresholds_path.exists()):
            print("Nie znaleziono plików modelu lub skalera. Uruchom najpierw proces treningu.")
            return

        try:
            with open(self.thresholds_path, "r", encoding="utf-8") as f:
                thresholds = json.load(f)

            warning_threshold = float(thresholds.get("THRESHOLD_WARNING"))
            high_risk_threshold = float(thresholds.get("THRESHOLD_HIGH_RISK"))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            print(f"Nie udało się wczytać progów: {error}")
            return

        if (
            not np.isfinite(warning_threshold) or
            not np.isfinite(high_risk_threshold) or
            warning_threshold >= high_risk_threshold
        ):
            print("Nieprawidłowe wartości progów w pliku JSON.")
            return

        self.scaler = joblib.load(self.scaler_path)
        cfg = ClassicAutoencoderConfig(input_dim=6, latent_dim=3)
        self.model = AutoencoderForReconstruction(cfg)
        self.model.load_state_dict(torch.load(self.weights_path, map_location=torch.device('cpu')))
        self.model.eval()

        self.THRESHOLD_WARNING = warning_threshold
        self.THRESHOLD_HIGH_RISK = high_risk_threshold
        self.is_ready = True

    def predict_window(self, data_dict):
        """Metoda dokonująca oceny pojedyńczego okna behawioralnego. Zwraca słownik z wynikami."""

        if not self.is_ready:
            return None, 'model_not_trained'
        vector =[]
        for feat in self.features:
            val = data_dict.get(feat)   

            #odrzucanie niepełnych okien
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return None, 'skipped_incomplete_window'  
                
            vector.append(float(val))

        #skalowanie
        vector_scaled = self.scaler.transform([vector])
        inputs = torch.tensor(vector_scaled, dtype=torch.float32)

        #wyznaczanie MSE
        with torch.no_grad():
            outputs = self.model(input_values=inputs, return_dict=True)
            loss = torch.nn.functional.mse_loss(outputs.reconstructed, inputs).item()

        # klasyfikacja na podstawie progów
        if loss < self.THRESHOLD_WARNING:
            decision = "normal"
        elif loss < self.THRESHOLD_HIGH_RISK:
            decision = "observation"
        else:
            decision = "risk"

        return float(loss), decision