PRAGMA foreign_keys = ON; /* sprawdza poprawność powiązań session_id między tabelami  */

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, /* unikalny identyfikator sesji w bazie */
    session_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL, 
    label TEXT, 
    started_at TEXT NOT NULL, /* format iso: YYYY-MM-DDTHH:MM:SS */
    ended_at TEXT, /* na początku będzie NULL ponieważ sesja jeszcze trwa */
    duration_ms REAL, /* czas trwania sesji w milisekundach */
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP /* data utworzenia rekordu w bazie */
);

/* Tabela przechowująca informacje o zachowaniach użytkowników w określonych oknach czasowych */
CREATE TABLE IF NOT EXISTS behavior_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, /* do której sesji należy wektor */
    window_index INTEGER NOT NULL,
    window_started_at TEXT NOT NULL, 
    window_ended_at TEXT NOT NULL,
    dwell_time_avg REAL, /* średni czas przytrzymania klawisza w milisekundach */ 
    flight_time_avg REAL, /* średni czas między puszczeniem a naciśnięciem klawisza w milisekundach */
    mouse_velocity_avg REAL, /* średnia prędkość ruchu myszki w pikselach na sekundę */
    click_interval_avg REAL, /* średni czas między kliknięciami w milisekundach */
    mouse_distance_avg REAL, /* średni dystans przemieszczenia myszki w pikselach */
    click_counts INTEGER NOT NULL DEFAULT 0, /* liczba kliknięć w oknie czasowym */

    dwell_samples_count INTEGER NOT NULL DEFAULT 0, /* liczba próbek dla średniego czasu przytrzymania klawisza */
    flight_samples_count INTEGER NOT NULL DEFAULT 0, /* liczba próbek dla średniego czasu między puszczeniem a naciśnięciem klawisza */
    mouse_samples_count INTEGER NOT NULL DEFAULT 0, /* liczba próbek dla średniej prędkości ruchu myszki */

    reconstruction_loss REAL,
    analysis_decision TEXT, /* późniejsza decyzja modelu */
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE, /* jeśli sesja zostanie usunięta, to również wszystkie powiązane okna czasowe zostaną usunięte  */
    UNIQUE (session_id, window_index) /* żeby nie zapisało 2 razy tego samego numeru okna dla tej samej sesji */
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id); 
CREATE INDEX IF NOT EXISTS idx_behavior_session ON behavior_windows(session_id);