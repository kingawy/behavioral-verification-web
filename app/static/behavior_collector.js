const BehaviorCollector = {
    sessionId: null,
    userId: null,
    label: "normal",
    sessionStartedAt: null,
    windowStartedAt: null,
    windowIndex: 0,
    intervalId: null,
    windowDurationMs: 15000,
    minimumFinalWindowDurationMs: 10000,
    isFlushing: false,

    clickTimestamps: [],
    clickCounts: 0,
    mouseDistances: [],
    mouseVelocities: [],
    previousMousePoint: null,
    lastMouseSampleTime: null,
    mouseSampleIntervalMs: 50,
    keyDownTimes: new Map(),
    dwellTimes: [],
    flightTimes: [],
    previousKeyUpTime: null,

    async start(userId, label = "normal") {
        if (this.sessionId !== null) {
            console.warn("Sesja już trwa. Nie można rozpocząć nowej sesji.");
            return;
        }
        this.userId = userId;
        this.label = label;
        this.sessionId = `ses_${Date.now()}`;
        this.sessionStartedAt = Date.now();
        this.windowStartedAt = this.sessionStartedAt;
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

    handleClick() {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        BehaviorCollector.clickTimestamps.push(Date.now());
        BehaviorCollector.clickCounts += 1;
    },

    handleMouseMove(event) {
        if (!BehaviorCollector.sessionId) {
            return;
        }
        const currentTime = performance.now(); 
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
        const deltaY = currentPoint.y - previousPoint.y; 
        const distance = Math.sqrt(deltaX * deltaX + deltaY * deltaY); 
        const deltaTime = currentPoint.time - previousPoint.time; 
        if (deltaTime > 0) {
            const deltaTimeSeconds = deltaTime / 1000; 
            const velocity = distance / deltaTimeSeconds; 
            BehaviorCollector.mouseDistances.push(distance);
            BehaviorCollector.mouseVelocities.push(velocity);
        }
        BehaviorCollector.previousMousePoint = currentPoint;
        BehaviorCollector.lastMouseSampleTime = currentTime;

    },

    
    handleKeyDown(event) {
        if (!BehaviorCollector.sessionId || event.repeat) return;
        const currentTime = performance.now();
        if (BehaviorCollector.previousKeyUpTime !== null) {
            const flightTime = currentTime - BehaviorCollector.previousKeyUpTime; 
            if (flightTime >= 0 && flightTime <= 5000) // odrzuca bardzo długie przerwy
                 BehaviorCollector.flightTimes.push(flightTime);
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
            if (dwellTime >= 0 && dwellTime <= 2000) 
            {
                BehaviorCollector.dwellTimes.push(dwellTime);
            }
            BehaviorCollector.keyDownTimes.delete(event.code); 
        }
        BehaviorCollector.previousKeyUpTime = currentTime; 
    },
                
 
    calculateAverage(values) {
        if (values.length === 0) {
            return null;
        }
        const sum = values.reduce((total, value) => total + value, 0);
        return sum / values.length;
    },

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
            await new Promise(resolve => {window.setTimeout(resolve, 100);}); 
        }
        const finalWindowDuration = Date.now() - this.windowStartedAt; 
        if (finalWindowDuration >= this.minimumFinalWindowDurationMs) {
            await this.flushWindow(); // przesłanie okna końcowego (>= 10 s)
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
            this.resetState();
        }
    },
 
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
