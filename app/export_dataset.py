'''Eksport danych z SQLite do pliku CSV.'''

import csv
import sqlite3
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_DIR / "data" / "behavioral_data.db"
OUTPUT_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"

def main():
    if not DATABASE_PATH.exists():
        print(f"Nie znaleziono bazy danych: {DATABASE_PATH}")
        return
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT
                sessions.session_id,
                sessions.user_id,
                sessions.label,
                sessions.started_at,
                sessions.ended_at,
                sessions.duration_ms,

                behavior_windows.window_index,
                behavior_windows.window_started_at,
                behavior_windows.window_ended_at,

                behavior_windows.dwell_time_avg,
                behavior_windows.flight_time_avg,
                behavior_windows.mouse_velocity_avg,
                behavior_windows.click_interval_avg,
                behavior_windows.mouse_distance_avg,
                behavior_windows.click_counts,

                behavior_windows.dwell_samples_count,
                behavior_windows.flight_samples_count,
                behavior_windows.mouse_samples_count
            
            FROM behavior_windows
            INNER JOIN sessions
                ON behavior_windows.session_id = sessions.session_id
            ORDER BY sessions.started_at, behavior_windows.window_index
            """
        ).fetchall()
        if not rows:
            print("Brak danych do eksportu.")
            return

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        column_names = rows[0].keys()
        with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=column_names)
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))
        print(f"Wyeksportowano dane do pliku CSV: {OUTPUT_PATH}")
    finally:
        connection.close()

if __name__ == "__main__":
    main()