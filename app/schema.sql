PRAGMA foreign_keys = ON; 

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, 
    session_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL, 
    label TEXT, 
    started_at TEXT NOT NULL, 
    ended_at TEXT, 
    duration_ms REAL, 
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP 
);


CREATE TABLE IF NOT EXISTS behavior_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, 
    window_index INTEGER NOT NULL,
    window_started_at TEXT NOT NULL, 
    window_ended_at TEXT NOT NULL,
    dwell_time_avg REAL, 
    flight_time_avg REAL, 
    mouse_velocity_avg REAL, 
    click_interval_avg REAL, 
    mouse_distance_avg REAL, 
    click_counts INTEGER NOT NULL DEFAULT 0, 
    
    dwell_samples_count INTEGER NOT NULL DEFAULT 0, 
    flight_samples_count INTEGER NOT NULL DEFAULT 0, 
    mouse_samples_count INTEGER NOT NULL DEFAULT 0, 

    reconstruction_loss REAL,
    analysis_decision TEXT, 
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE, 
    UNIQUE (session_id, window_index) 
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id); 
CREATE INDEX IF NOT EXISTS idx_behavior_session ON behavior_windows(session_id);