#KOD WYGENEROWANY W 100% DO SPRAWDZNIA DZIAŁANIA BAZY DANYCH, NIE JEST CZĘŚCIĄ APLIKACJI WEBOWEJ


# Importujemy funkcję, która tworzy połączenie z bazą.
from database import get_connection


# Otwieramy połączenie z SQLite.
with get_connection() as connection:

    # Pobieramy wszystkie rekordy z tabeli sessions.
    sessions = connection.execute(
        """
        SELECT *
        FROM sessions
        ORDER BY id
        """
    ).fetchall()

    # Pobieramy wszystkie rekordy z tabeli behavior_windows.
    windows = connection.execute(
        """
        SELECT *
        FROM behavior_windows
        ORDER BY session_id, window_index
        """
    ).fetchall()


print("SESJE:")

for row in sessions:
    # Zamieniamy sqlite3.Row na zwykły słownik,
    # żeby wynik był łatwy do przeczytania.
    print(dict(row))


print("\nOKNA BEHAWIORALNE:")

for row in windows:
    print(dict(row))