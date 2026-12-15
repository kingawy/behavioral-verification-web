from pathlib import Path 
import sqlite3 
from typing import Any 

APP_DIR = Path(__file__).resolve().parent 
PROJECT_DIR = APP_DIR.parent 
DATABASE_PATH = PROJECT_DIR / "data" / "behavioral_data.db" 
SCHEMA_PATH = APP_DIR / "schema.sql" 

def get_connection() -> sqlite3.Connection:
    """Tworzy i zwraca połączenie z bazą SQLite"""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH) 
    connection.row_factory = sqlite3.Row 
    connection.execute("PRAGMA foreign_keys = ON") #włącza obsługę kluczy obcych
    return connection

def initialize_database() -> None:
    """Tworzy tabele w bazie danych, jeśli nie istnieją"""

    schema = SCHEMA_PATH.read_text(encoding="utf-8") 
    with get_connection() as connection:
        connection.executescript(schema) 

def create_session(data: dict[str, Any]) -> None:
    """ Zapisuje rozpoczęcie nowej sesji użytkownika.
    data to słownik otrzymany z JSON wysłanego przez JavaScript. """

    with get_connection() as connection:
        connection.execute(
            """ 
            INSERT INTO sessions (
                session_id, 
                user_id, 
                label, 
                started_at
            ) 
            VALUES (?, ?, ?, ?) 
            """,
            (
                data["session_id"],
                data["user_id"],
                data.get("label", "owner_normal"),  
                data["started_at"],
            ),
        )

def save_behavior_window(data: dict[str, Any]) -> None:
    """ Zapisuje jeden wektor cech behawioralnych.
    Jeden rekord to jedno okno czasowe, np. 15 sekund aktywności użytkownika."""

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO behavior_windows (
                session_id,
                window_index,
                window_started_at,
                window_ended_at,
                dwell_time_avg,
                flight_time_avg,
                mouse_velocity_avg,
                click_interval_avg,
                mouse_distance_avg,
                click_counts,
                dwell_samples_count,
                flight_samples_count,
                mouse_samples_count,
                reconstruction_loss,
                analysis_decision
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["session_id"],
                data["window_index"],
                data["window_started_at"],
                data["window_ended_at"],

                data.get("dwell_time_avg"),
                data.get("flight_time_avg"),
                data.get("mouse_velocity_avg"),
                data.get("click_interval_avg"),
                data.get("mouse_distance_avg"),

                data.get("click_counts", 0), 
                data.get("dwell_samples_count", 0),
                data.get("flight_samples_count", 0),
                data.get("mouse_samples_count", 0),
                data.get("reconstruction_loss", None),
                data.get("analysis_decision", None),
            ),
        )

def end_session(
        session_id: str,
        ended_at: str,
        duration_ms: float,
) -> None:
    """ Aktualizuje sesję po wylogowaniu. Nie tworzy nowego rekordu, tylko aktualizuje istniejący. """

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE sessions
            SET 
                ended_at = ?, 
                duration_ms = ?
            WHERE session_id = ?
            """,
            (ended_at, duration_ms, session_id),
        )

    
