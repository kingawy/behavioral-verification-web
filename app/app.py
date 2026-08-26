import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import sqlite3
from flask import Flask, render_template, request, jsonify

from database import (
    create_session,
    end_session,
    initialize_database,
    save_behavior_window,
)

from model.predict import BehaviorEvaluator

app = Flask(__name__,
            static_folder='static',
            template_folder='templates')

evaluator = BehaviorEvaluator()  # Inicjalizacja klasy BehaviorEvaluator
initialize_database()  #tworzy tabele w bazie danych, jeśli nie istnieją podczas uruchamiania aplikacji

@app.route('/')
def index():
    return render_template('index.html')


@app.post('/api/sessions') #endpoint do rozpoczęcia sesji użytkownika
def start_session():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Brak danych JSON"}), 400

    required_fields = ["session_id", "user_id", "started_at"]

    missing_fields = [field for field in required_fields if not data.get(field)]
    if missing_fields:
        return jsonify({"error": f"Brakujące pola: {', '.join(missing_fields)}"}), 400
    try:
        create_session(data) #jeśli czegoś brakuje nie zapisujemy sesji tylko przekazujemt dane do database.py
    except sqlite3.IntegrityError:
        return jsonify({"error": "Sesja o podanym ID już istnieje"}), 400
    except Exception:
        app.logger.exception("Błąd podczas tworzenia sesji"
        )
        return jsonify({"error": "Nie udało się utowrzyć sesji"}), 500
    return jsonify({"message": "Sesja rozpoczęta pomyślnie"}), 201

@app.post('/api/behavior/windows') #endpoint do zapisywania wektorów cech behawioralnych
def save_window():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Brak danych JSON"}), 400

    required_fields = [
        "session_id",
        "window_index",
        "window_started_at",
        "window_ended_at",
    ]

    missing_fields = [field for field in required_fields if data.get(field) is None]
    if missing_fields:
        return jsonify({"error": f"Brakujące pola: {', '.join(missing_fields)}"}), 400
    data["dwell_samples_count"] = data.get("dwell_samples_count", 0)
    data["flight_samples_count"] = data.get("flight_samples_count", 0)
    data["mouse_samples_count"] = data.get("mouse_samples_count", 0)
    try:

        data["dwell_samples_count"] = int(data["dwell_samples_count"])
        data["flight_samples_count"] = int(data["flight_samples_count"])
        data["mouse_samples_count"] = int(data["mouse_samples_count"])
        if (data["dwell_samples_count"] < 0 or
            data["flight_samples_count"] < 0 or
            data["mouse_samples_count"] < 0):
            return jsonify({"error": "Liczba próbek nie może być ujemna"}), 400
        loss, decision = evaluator.predict_window(data)  # Wywołanie metody predict_window z klasy BehaviorEvaluator
        data['reconstruction_loss'] = loss
        data['analysis_decision'] = decision
        save_behavior_window(data) #jeśli czegoś brakuje nie zapisujemy sesji tylko przekazujemt dane do database.py
    except (TypeError, ValueError):
        return jsonify({"error": "Nieprawidłowy format liczników próbek"}), 400
    except sqlite3.IntegrityError:
        return jsonify({"error": "Nie można zapisać okna."}), 409
    except Exception:
        app.logger.exception("Błąd podczas zapisywania okna.")
        return jsonify({"error": "Nie udało się zapisać okna."}), 500
    return jsonify({"message": "Okno zapisane pomyślnie", "reconstruction_loss": loss, "analysis_decision": decision}), 201

@app.patch('/api/sessions/<session_id>') #endpoint do zakończenia sesji użytkownika
def finish_session(session_id: str):

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Brak danych JSON"}), 400
    ended_at = data.get("ended_at")
    duration_ms = data.get("duration_ms")

    if ended_at is None or duration_ms is None:
        return jsonify({"error": "Brakujące pola: ended_at, duration_ms"}), 400
    try:
        end_session(
            session_id=session_id,
            ended_at=ended_at,
            duration_ms=float(duration_ms),
        )
    except (TypeError, ValueError):
        return jsonify({"error": "Nieprawidłowy format danych"}), 400
    except Exception:
        app.logger.exception("Błąd podczas kończenia sesji.")
        return jsonify({"error": "Nie udało się zakończyć sesji."}), 500
    return jsonify({"message": "Sesja zakończona pomyślnie"}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

    