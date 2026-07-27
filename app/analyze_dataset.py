"""
Skrypt analizuje jakość danych zapisanych
w bazie behavioral_data.db.

Skrypt nie zmienia ani nie usuwa danych.
Tylko odczytuje informacje z bazy.
"""

from datetime import datetime
from pathlib import Path
import sqlite3


DATABASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "behavioral_data.db"
)


FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "mouse_distance_avg",
    "click_counts",
]


SHORT_WINDOW_LIMIT_MS = 14000


def table_exists(connection, table_name):
    """Sprawdza, czy tabela istnieje w bazie."""

    result = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name = ?
        """,
        (table_name,),
    ).fetchone()

    return result is not None


def parse_iso_datetime(value):
    """Zamienia datę ISO na obiekt datetime."""

    if value is None:
        return None

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        return None


def calculate_duration_ms(started_at, ended_at):
    """Oblicza czas trwania w milisekundach."""

    start = parse_iso_datetime(started_at)
    end = parse_iso_datetime(ended_at)

    if start is None or end is None:
        return None

    return (end - start).total_seconds() * 1000


def calculate_percentage(value, total):
    """Oblicza procent."""

    if total == 0:
        return 0.0

    return value / total * 100


def main():
    print("=" * 60)
    print("Analiza jakości danych w bazie behavioral_data.db")
    print("=" * 60)

    print(f"\nBaza danych: {DATABASE_PATH}")

    if not DATABASE_PATH.exists():
        print("\nBaza danych nie istnieje.")
        print("Najpierw uruchom aplikację i wykonaj sesję.")
        return

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    try:
        required_tables = [
            "sessions",
            "behavior_windows",
        ]

        missing_tables = [
            table_name
            for table_name in required_tables
            if not table_exists(connection, table_name)
        ]

        if missing_tables:
            print(
                "\nBrakujące tabele: "
                + ", ".join(missing_tables)
            )
            return

        # -----------------------------------------
        # 1. PODSTAWOWE INFORMACJE
        # -----------------------------------------

        sessions_count = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM sessions
            """
        ).fetchone()["count"]

        windows_count = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM behavior_windows
            """
        ).fetchone()["count"]

        average_windows = (
            windows_count / sessions_count
            if sessions_count > 0
            else 0
        )

        print("\n1. Podstawowe informacje:")

        print(
            f"  Liczba sesji: {sessions_count}"
        )

        print(
            "  Liczba okien behawioralnych: "
            f"{windows_count}"
        )

        print(
            "  Średnia liczba okien na sesję: "
            f"{average_windows:.2f}"
        )

        # -----------------------------------------
        # 2. INFORMACJE O SESJACH
        # -----------------------------------------

        print("\n2. Informacje o sesjach:")

        sessions = connection.execute(
            """
            SELECT
                sessions.session_id,
                sessions.user_id,
                sessions.label,
                sessions.started_at,
                sessions.ended_at,
                sessions.duration_ms,
                COUNT(behavior_windows.id)
                    AS windows_count
            FROM sessions
            LEFT JOIN behavior_windows
                ON sessions.session_id =
                   behavior_windows.session_id
            GROUP BY
                sessions.session_id,
                sessions.user_id,
                sessions.label,
                sessions.started_at,
                sessions.ended_at,
                sessions.duration_ms
            ORDER BY sessions.started_at
            """
        ).fetchall()

        if not sessions:
            print("  Brak sesji w bazie danych.")

        for session in sessions:
            duration_ms = session["duration_ms"]

            if duration_ms is None:
                duration_ms = calculate_duration_ms(
                    session["started_at"],
                    session["ended_at"],
                )

            if duration_ms is None:
                duration_text = "brak czasu zakończenia"
            else:
                duration_text = (
                    f"{duration_ms / 1000:.1f} s"
                )

            print(
                f"\n  Sesja: {session['session_id']}"
            )

            print(
                f"    Użytkownik: {session['user_id']}"
            )

            print(
                f"    Etykieta: {session['label']}"
            )

            print(
                "    Liczba okien: "
                f"{session['windows_count']}"
            )

            print(
                f"    Czas trwania: {duration_text}"
            )

        # -----------------------------------------
        # 3. DŁUGOŚĆ OKIEN
        # -----------------------------------------

        print("\n3. Długość okien:")

        windows = connection.execute(
            """
            SELECT
                window_started_at,
                window_ended_at
            FROM behavior_windows
            """
        ).fetchall()

        window_durations = []

        for window in windows:
            duration_ms = calculate_duration_ms(
                window["window_started_at"],
                window["window_ended_at"],
            )

            if duration_ms is not None:
                window_durations.append(duration_ms)

        short_windows = [
            duration
            for duration in window_durations
            if duration < SHORT_WINDOW_LIMIT_MS
        ]

        if window_durations:
            minimum_duration = min(window_durations)
            maximum_duration = max(window_durations)

            average_duration = (
                sum(window_durations)
                / len(window_durations)
            )

            print(
                "  Minimalna długość okna: "
                f"{minimum_duration / 1000:.3f} s"
            )

            print(
                "  Maksymalna długość okna: "
                f"{maximum_duration / 1000:.3f} s"
            )

            print(
                "  Średnia długość okna: "
                f"{average_duration / 1000:.3f} s"
            )
        else:
            print("  Brak danych o długości okien.")

        print(
            "  Liczba okien krótszych niż "
            f"{SHORT_WINDOW_LIMIT_MS / 1000:.0f} s: "
            f"{len(short_windows)}"
        )

        # -----------------------------------------
        # 4. BRAKUJĄCE WARTOŚCI
        # -----------------------------------------

        print("\n4. Brakujące wartości NULL:")

        for feature in FEATURES:
            missing_count = connection.execute(
                f"""
                SELECT COUNT(*) AS count
                FROM behavior_windows
                WHERE {feature} IS NULL
                """
            ).fetchone()["count"]

            missing_percentage = calculate_percentage(
                missing_count,
                windows_count,
            )

            print(
                f"  {feature}: "
                f"{missing_count}/{windows_count} "
                f"({missing_percentage:.1f}%)"
            )

        # -----------------------------------------
        # 5. KOMPLETNE WEKTORY
        # -----------------------------------------

        conditions = " AND ".join(
            f"{feature} IS NOT NULL"
            for feature in FEATURES
        )

        complete_vectors = connection.execute(
            f"""
            SELECT COUNT(*) AS count
            FROM behavior_windows
            WHERE {conditions}
            """
        ).fetchone()["count"]

        complete_percentage = calculate_percentage(
            complete_vectors,
            windows_count,
        )

        print("\n5. Kompletne wektory:")

        print(
            "  Liczba kompletnych wektorów: "
            f"{complete_vectors}/{windows_count} "
            f"({complete_percentage:.1f}%)"
        )

        # -----------------------------------------
        # 6. STATYSTYKI CECH
        # -----------------------------------------

        print("\n6. Statystyki cech behawioralnych:")

        for feature in FEATURES:
            statistics = connection.execute(
                f"""
                SELECT
                    MIN({feature}) AS min_value,
                    MAX({feature}) AS max_value,
                    AVG({feature}) AS avg_value
                FROM behavior_windows
                WHERE {feature} IS NOT NULL
                """
            ).fetchone()

            if statistics["avg_value"] is None:
                print(
                    f"  {feature}: brak danych"
                )
                continue

            print(
                f"  {feature}: "
                f"min={statistics['min_value']:.3f}, "
                f"max={statistics['max_value']:.3f}, "
                f"avg={statistics['avg_value']:.3f}"
            )

        # -----------------------------------------
        # 7. LICZBA KLIKNIĘĆ
        # -----------------------------------------

        print("\n7. Liczba kliknięć:")

        zero_clicks = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM behavior_windows
            WHERE click_counts = 0
            """
        ).fetchone()["count"]

        one_click = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM behavior_windows
            WHERE click_counts = 1
            """
        ).fetchone()["count"]

        at_least_two_clicks = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM behavior_windows
            WHERE click_counts >= 2
            """
        ).fetchone()["count"]

        print(
            f"  Okna bez kliknięć: {zero_clicks}"
        )

        print(
            f"  Okna z jednym kliknięciem: {one_click}"
        )

        print(
            "  Okna z co najmniej dwoma kliknięciami: "
            f"{at_least_two_clicks}"
        )

        # -----------------------------------------
        # 8. LICZBA PRÓBEK POMIAROWYCH
        # -----------------------------------------

        print(
            "\n8. Liczba próbek użytych "
            "do obliczenia średnich:"
        )

        quality_columns = [
            "dwell_samples_count",
            "flight_samples_count",
            "mouse_samples_count",
        ]

        for column in quality_columns:
            statistics = connection.execute(
                f"""
                SELECT
                    MIN({column}) AS min_value,
                    MAX({column}) AS max_value,
                    AVG({column}) AS avg_value
                FROM behavior_windows
                """
            ).fetchone()

            if statistics["avg_value"] is None:
                print(
                    f"  {column}: brak danych"
                )
                continue

            print(
                f"  {column}: "
                f"min={statistics['min_value']}, "
                f"max={statistics['max_value']}, "
                f"avg={statistics['avg_value']:.2f}"
            )

        print("\n" + "=" * 60)
        print("Analiza zakończona.")
        print("=" * 60)

    finally:
        connection.close()


if __name__ == "__main__":
    main()