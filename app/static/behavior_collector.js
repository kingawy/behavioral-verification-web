/*
Ten plik odpowiada za zarządzanie sesją behawioralną
oraz okresowe wysyłanie wektorów do backendu.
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
    minimumFinalWindowDurationMs: 10000, // minimalny czas trwania ostatniego okna, aby nie wysyłać zbyt krótkiego okna
    isFlushing: false, //zabezpieczenie przed jednoczesnym wysyłaniem dwóch okien

    clickTimestamps: [], // tablica przechowująca znaczniki czasu kliknięć
    clickCounts: 0, // liczba kliknięć w bieżącym oknie
    mouseDistances: [], // tablica przechowująca dystanse między kolejnymi pozycjami kursora
    mouseVelocities: [], // tablica przechowująca prędkości kursora między kolejnymi pozycjami
    previousMousePoint: null, // poprzednia pozycja kursora, przechowuje x, y i timestamp
    lastMouseSampleTime: null, // czas ostatniego próbkowania pozycji kursora. pomaga ogrniczyć częstotliowść pomiarów
    mouseSampleIntervalMs: 50, // 50ms czyli max 20 pomiarów na sekundę
    keyDownTimes : new Map(), // przechowuje czas naciśnięcia klawisza dla każdego klawisza
    dwellTimes : [], // przechowuje czasy przetrzymania klawiszy
    flightTimes : [], // przechowuje czasy między puszczeniem jednego klawisza a naciśnięciem kolejnego
    previousKeyUpTime : null, // przechowuje czas puszczenia poprzedniego klawisza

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
        this.clickCounts = 0;
        this.mouseDistances = [];
        this.mouseVelocities = [];
        this.previousMousePoint = null;
        this.lastMouseSampleTime = null;
        this.keyDownTimes = new Map();
        this.dwellTimes = [];
        this.flightTimes = [];
        this.previousKeyUpTime = null;


        try {
            await this.sendSessionStart();
            
            document.addEventListener('click', this.handleClick);
            document.addEventListener('mousemove', this.handleMouseMove);
            document.addEventListener('keydown', this.handleKeyDown);
            document.addEventListener('keyup', this.handleKeyUp);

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
        BehaviorCollector.clickCounts += 1;
    },

    // ruch kursora i oblicza dystans i predkosc kursora między kolejnymi pozycjami. Zapisuje tylko co 50ms
    handleMouseMove(event) {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        const currentTime = performance.now(); // używamy performance.now() dla większej precyzji
        if (BehaviorCollector.lastMouseSampleTime !== null && currentTime - BehaviorCollector.lastMouseSampleTime < BehaviorCollector.mouseSampleIntervalMs) {
            return;
        }
        const currentPoint = { x: event.clientX, y: event.clientY, time: currentTime };
        if (BehaviorCollector.previousMousePoint === null) {
            BehaviorCollector.previousMousePoint = currentPoint;
            BehaviorCollector.lastMouseSampleTime = currentTime;
            return;
        }
        const previousPoint = BehaviorCollector.previousMousePoint;
        const deltaX = currentPoint.x - previousPoint.x;
        const deltaY = currentPoint.y - previousPoint.y; //różnice współrzędnych 
        const distance = Math.sqrt(deltaX * deltaX + deltaY * deltaY); // obliczamy dystans euklidesowy
        const deltaTime = currentPoint.time - previousPoint.time; // różnica czasu pomiędzy punktami
        if (deltaTime > 0) {
            const deltaTimeSeconds = deltaTime / 1000; // konwertujemy milisekundy na sekundy
            const velocity = distance / deltaTimeSeconds; // prędkość = dystans / czas
            BehaviorCollector.mouseDistances.push(distance);
            BehaviorCollector.mouseVelocities.push(velocity);
        }
        BehaviorCollector.previousMousePoint = currentPoint;
        BehaviorCollector.lastMouseSampleTime = currentTime;

    },

    // obsługuje naciśnięcia klawiszy (zapisuje czas naciśnięcia i oblicza czasy przetrzymania i przelotu)
    handleKeyDown(event) {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        if (event.repeat) {
            return; // ignorujemy powtarzające się zdarzenia keydown, przy długim ptrzymaniu klawisza
        }
        const currentTime = performance.now();
        if (BehaviorCollector.previousKeyUpTime !== null) {
            const flightTime = currentTime - BehaviorCollector.previousKeyUpTime; //jeśli wcześniej wystąpiło puszczenie klawisza, obliczamy czas przelotu
            if (flightTime >= 0 && flightTime <= 5000) //limit 5000ms odrzuca bardzo dlugie przerwy które oznaczają bardziej brak aktywności
                {
                    BehaviorCollector.flightTimes.push(flightTime);
                }
        }
        BehaviorCollector.keyDownTimes.set(event.code, currentTime);
    },

    handleKeyUp(event) {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        const currentTime = performance.now();
        const keyDownTime = BehaviorCollector.keyDownTimes.get(event.code);
        if (keyDownTime !== undefined) {
            const dwellTime = currentTime - keyDownTime;
            if (dwellTime >= 0 && dwellTime <= 2000) //limit 2000ms odrzuca bardzo dlugie przetrzymania które oznaczają bardziej brak aktywności
            {
                BehaviorCollector.dwellTimes.push(dwellTime);
            }
            BehaviorCollector.keyDownTimes.delete(event.code); //usuwamy klawisz z mapy ponieważ został puszczony
        }
        BehaviorCollector.previousKeyUpTime = currentTime; //aktualizujemy czas puszczenia klawisza, aby móc obliczyć czas przelotu dla następnego klawisza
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
        const mouseDistanceAverage = this.calculateAverage(this.mouseDistances);
        const mouseVelocityAverage = this.calculateAverage(this.mouseVelocities);
        const dwellTimeAverage = this.calculateAverage(this.dwellTimes);
        const flightTimeAverage = this.calculateAverage(this.flightTimes);

        const dwellSamplesCount = this.dwellTimes.length;
        const flightSamplesCount = this.flightTimes.length;
        const mouseSamplesCount = this.mouseVelocities.length;


        const payload = {
            session_id: this.sessionId,
            window_index: nextWindowIndex,
            window_started_at: new Date(this.windowStartedAt).toISOString(),
            window_ended_at: new Date(windowEndedAt).toISOString(),
            
            dwell_time_avg: dwellTimeAverage,
            flight_time_avg: flightTimeAverage,
            mouse_velocity_avg: mouseVelocityAverage,
            click_interval_avg: clickIntervalAverage,
            mouse_distance_avg: mouseDistanceAverage,
            click_counts: this.clickCounts,

            dwell_samples_count: dwellSamplesCount,
            flight_samples_count: flightSamplesCount,
            mouse_samples_count: mouseSamplesCount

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
            this.clickCounts = 0;
            this.mouseDistances = [];
            this.mouseVelocities = [];
            this.previousMousePoint = null;
            this.lastMouseSampleTime = null;
            this.dwellTimes = [];
            this.flightTimes = [];
            this.previousKeyUpTime = null;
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
        document.removeEventListener('mousemove', this.handleMouseMove);
        document.removeEventListener('keydown', this.handleKeyDown);
        document.removeEventListener('keyup', this.handleKeyUp);

        while (this.isFlushing) {
            await new Promise(resolve => {window.setTimeout(resolve, 100);}); // czekamy aż zakończy się wysyłanie okna
        }
        const finalWindowDuration = Date.now() - this.windowStartedAt; // obliczamy czas trwania ostatniego okna
        if (finalWindowDuration >= this.minimumFinalWindowDurationMs) {
            await this.flushWindow(); // wysyłamy ostatnie okno tylko jeśli trwało wystarczająco długo
        } else {
            console.log("Ostatnie okno było zbyt krótkie i nie zostanie wysłane.");
        }
        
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
        document.removeEventListener('mousemove', this.handleMouseMove);
        document.removeEventListener('keydown', this.handleKeyDown);
        document.removeEventListener('keyup', this.handleKeyUp);

        this.sessionId = null;
        this.userId = null;
        this.label = "normal";
        this.sessionStartedAt = null;
        this.windowStartedAt = null;
        this.windowIndex = 0;
        this.intervalId = null;
        this.isFlushing = false;

        this.clickTimestamps = [];
        this.clickCounts= 0;
        this.mouseDistances = [];
        this.mouseVelocities = [];
        this.previousMousePoint = null;
        this.lastMouseSampleTime = null;
        this.keyDownTimes.clear();
        this.dwellTimes = [];
        this.flightTimes = [];
        this.previousKeyUpTime = null;
    }

    
};
