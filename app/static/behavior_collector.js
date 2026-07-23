/*
Ten plik odpowiada za zarządzanie sesją behawioralną
oraz okresowe wysyłanie wektorów do backendu.

Na początku wartości cech są testowe.
Później zastąpimy je prawdziwymi pomiarami.
*/

const BehaviorCollector = {
    sessionId: null,
    userId: null,
    label: "normal",
    sessionStartedAt: null,
    windowStartedAt: null,
    windowIndex: 0,
    intervalId: null, // identyfikator timera tworzonego przez setInterval
    windowDurationMs: 15000,
    isFlushing: false, //zabezpieczenie przed jednoczesnym wysyłaniem dwóch okien

    clickTimestamps: [], // tablica przechowująca znaczniki czasu kliknięć
    actionsCount: 0, // liczba akcji w bieżącym oknie

    // rozpoczyna zbieranie danych po zalogowaniu użytkownika
    async start(userId, label = "normal") {
        if (this.sessionId !== null) {
            console.warn("Sesja już trwa. Nie można rozpocząć nowej sesji.");
            return;
        }
        this.userId = userId;
        this.label = label;
        this.sessionId = `ses_${Date.now()}`;
        this.sessionStartedAt = Date.now();
        this.windowStartedAt = this.sessionStartedAt; // pierwsze okno zaczyna się w momencie rozpoczęcia sesji
        this.windowIndex = 0;

        this.clickTimestamps = [];
        this.actionsCount = 0;

        try {
            await this.sendSessionStart();
            
            document.addEventListener('click', this.handleClick);

            this.intervalId = window.setInterval(() => {
                this.flushWindow();
            }, this.windowDurationMs);

            console.log("Sesja rozpoczęta. ID sesji:", this.sessionId
            );
        } catch (error) {
            console.error("Nie udało się rozpocząć sesji:", error
            );
            this.resetState();
            throw error;
        }
    },

    // wysyła dane do nowej sesji flask api
    async sendSessionStart() {
        const response = await fetch("/api/sessions", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                session_id: this.sessionId,
                user_id: this.userId,
                label: this.label,
                started_at: new Date(this.sessionStartedAt).toISOString()
            })
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || "Nie udało się rozpocząć sesji.");
        }
        return response.json();
    },

    // obsługuje kliknięcia użytkownika (zapisuje tylko czas kliknięcia)
    handleClick() {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        BehaviorCollector.clickTimestamps.push(Date.now());
        BehaviorCollector.actionsCount += 1;
    },

    //funkcja pomocnicza liczy średnią z tablicy liczb 
    calculateAverage(values) {
        if (values.length === 0) {
            return null;
        }
        const sum = values.reduce((total, value) => total + value, 0);
        return sum / values.length;
    },

    //funkcja oblicza średni czas między kliknięciami (minimum 2 kliknięcia)
    calculateClickIntervalAverage() {
        if (this.clickTimestamps.length < 2) {
            return null;
        }
        const intervals = [];
        for (let i = 1; i < this.clickTimestamps.length; i++) {
            const interval = this.clickTimestamps[i] - this.clickTimestamps[i - 1];
            intervals.push(interval);
        }
        return this.calculateAverage(intervals);
    },

    // kończy aktualne okno czasowe i wysyła wektor do bazy
    async flushWindow() {
        if (!this.sessionId) {
            return;
        }
        if (this.isFlushing) {
            console.warn("Poprzednie okno jest w trakcie wysyłania.");
            return;
        }
        this.isFlushing = true;
        const windowEndedAt = Date.now();
        const nextWindowIndex = this.windowIndex + 1;

        const clickIntervalAverage = this.calculateClickIntervalAverage();

        const payload = {
            session_id: this.sessionId,
            window_index: nextWindowIndex,
            window_started_at: new Date(this.windowStartedAt).toISOString(),
            window_ended_at: new Date(windowEndedAt).toISOString(),

            
            dwell_time_avg: 100,
            flight_time_avg: 100,
            mouse_velocity_avg: 100,

            click_interval_avg: clickIntervalAverage,

            navigation_interval_avg: 100,
            actions_count: this.actionsCount
        };
        try {
            const response = await fetch("/api/behavior/windows",
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                }
            );
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || "Nie udało się zapisać okna.");
            }
            this.windowIndex = nextWindowIndex;
            this.windowStartedAt = windowEndedAt;
            this.clickTimestamps = [];
            this.actionsCount = 0;
            console.log("Okno wysłane pomyślnie. Indeks okna:", this.windowIndex);
            console.log("Wysłany wektor:", payload);
        } catch (error) {
            console.error("Nie udało się wysłać okna:", error);
        } finally {
            this.isFlushing = false;
        }
    },

    // kończy zbieranie po wylogowaniu użytkownika
    async stop() {
        if (!this.sessionId) {
            return;
        }
        if (this.intervalId !== null) {
            window.clearInterval(this.intervalId);
            this.intervalId = null;
        }
        document.removeEventListener('click', this.handleClick);

        while (this.isFlushing) {
            await new Promise(resolve => {window.setTimeout(resolve, 100);}); // czekamy aż zakończy się wysyłanie okna
        }
        await this.flushWindow(); // wysyłamy ostatnie niepełne okno
        const endedAt = Date.now();
        const durationMs = endedAt - this.sessionStartedAt;
        try {
            const response = await fetch(`/api/sessions/${this.sessionId}`, 
                {
                    method: "PATCH",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        ended_at: new Date(endedAt).toISOString(),
                        duration_ms: durationMs
                    })
                }
            );
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || "Nie udało się zakończyć sesji.");
            }
            console.log("Sesja zakończona pomyślnie. ID sesji:", this.sessionId);
        } catch (error) {
            console.error("Nie udało się zakończyć sesji:", error);
        } finally {
            this.resetState(); // resetujemy stan niezależnie od wyniku zakończenia sesji
        }
    },

    //przywraca początkowy stan obiektu 
    resetState() {
        if (this.intervalId !== null) {
            window.clearInterval(this.intervalId);
        }
        document.removeEventListener('click', this.handleClick);

        this.sessionId = null;
        this.userId = null;
        this.label = "normal";
        this.sessionStartedAt = null;
        this.windowStartedAt = null;
        this.windowIndex = 0;
        this.intervalId = null;
        this.isFlushing = false;

        this.clickTimestamps = [];
        this.actionsCount = 0;
    }

    
};
