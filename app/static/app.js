const SESSION_ID = 'ses_' + Date.now();

//czas trwania sesji eksperymentalnej (2 minuty = 120 000 ms)
const EXPERIMENT_SESSION_DURATION_MS = 120000;
let experimentSessionTimeoutID = null;

function startExperimentSessionTimer() {
    clearExperimentSessionTimer();
    experimentSessionTimeoutID = window.setTimeout(async () => { console.log("Sesja została zakończona po 2 minutach."); 
    await logout(); 
    }, EXPERIMENT_SESSION_DURATION_MS);
}

function clearExperimentSessionTimer() {
    if (experimentSessionTimeoutID !== null) {
        window.clearTimeout(experimentSessionTimeoutID);
        experimentSessionTimeoutID = null;
    }
}

async function showApp() {
        const userIndex = document.getElementById('index').value;
        const userSpan = document.getElementById('user-index');
        if (userSpan) {
           userSpan.innerText = userIndex;
        } 
        try {
            await BehaviorCollector.start(userIndex, "normal");
            startExperimentSessionTimer();
            document.getElementById('login-screen').classList.add('hidden');
            document.getElementById('main-app').classList.remove('hidden');
            switchView('dashboard');
        } catch (error) {
            console.error("Nie udało się rozpocząć sesji:", error);
            alert("Nie udało się rozpocząć sesji. Spróbuj ponownie.");
        }

        
    }

    function switchView(viewName) {
        const views = ['dashboard', 'transfer', 'history', 'messages', 'settings'];

        views.forEach(view => {
            const viewElement = document.getElementById('view-' + view);
            const navElement = document.getElementById('nav-' + view);

            if (viewElement) viewElement.classList.add('hidden');
            if (navElement) navElement.classList.remove('active');
        });

        const targetView = document.getElementById('view-' + viewName);
        const targetNav = document.getElementById('nav-' + viewName);

        if (targetView) targetView.classList.remove('hidden');
        if (targetNav) targetNav.classList.add('active');
    }

    function toggleAccountDetails() {
        const detailsPanel = document.getElementById('account-details-panel');
        const detailsButton = document.getElementById('toggle-details-button');

        if (detailsPanel && detailsButton) {
            detailsPanel.classList.toggle('hidden');

            if (detailsButton) {
                if (detailsPanel.classList.contains('hidden')) {
                    detailsButton.innerText = 'Pokaż szczegóły konta';
                } else {
                    detailsButton.innerText = 'Ukryj szczegóły konta';
                }
            }
        }
    }

    function togglePeriodFilter(value) {
        const customDateRange = document.getElementById('custom-date-range');
        if (customDateRange) {
            if (value === 'custom') {
                customDateRange.classList.remove('hidden');
            } else {
                customDateRange.classList.add('hidden');
            }
        }
    }

    function filterTransactions() {
        const query = document.getElementById('search-input').value.toLowerCase();
        const type = document.getElementById('type-filter').value;
        const rows = document.querySelectorAll('#view-history .transaction-table tbody tr');
        const dateFrom = document.getElementById('date-from').value;
        const dateTo = document.getElementById('date-to').value;
        const period = document.getElementById('period-filter').value;

        rows.forEach(row => {
            const text = row.innerText.toLowerCase();
            const date = row.cells[0].innerText; 

            const amount = row.cells[3].innerText;
            let matchSearch = text.includes(query);
            let matchType = true;
            if (type === 'received') {
                matchType = amount.startsWith('+');
            } else if (type === 'sent') {
                matchType = amount.startsWith('-');
            }
            let matchDate = true;
            const today = new Date();
            const rowDate = new Date(date);

            if (period === 'current-month') {
                matchDate = rowDate.getMonth() === today.getMonth() && rowDate.getFullYear() === today.getFullYear();
            } else if (period === 'previous-month') {
                const previousMonth = new Date(today.getFullYear(), today.getMonth() - 1, 1);
                matchDate = rowDate.getMonth() === previousMonth.getMonth() && rowDate.getFullYear() === previousMonth.getFullYear();
            } else if (period === 'last-14-days') {
                const fourteenDaysAgo = new Date(today);
                fourteenDaysAgo.setDate(today.getDate() - 14);
                matchDate = rowDate >= fourteenDaysAgo && rowDate <= today;
            } else if (period === 'custom') {
                if (dateFrom) {
                    matchDate = matchDate && date >= dateFrom;
                }
                if (dateTo) {
                    matchDate = matchDate && date <= dateTo;
                }
            }
                    
            row.style.display = (matchSearch && matchType && matchDate) ? '' : 'none';
        });
    }

    function updateLimitValue(sliderId, displayId) {
        const val = document.getElementById(sliderId).value;
        document.getElementById(displayId).innerText = Number(val).toLocaleString() + ' PLN';
    }

    async function logout() {
        //zapisujemy i kończymy sesję w bazie
        clearExperimentSessionTimer();
        try {
            await BehaviorCollector.stop();
        } catch (error) {
            console.error("Nie udało się zakończyć sesji:", error);
        }

        const loginForm = document.querySelector('#login-screen form');
        if (loginForm) {
            loginForm.reset();
        }

        document.querySelectorAll('#main-app form').forEach(form => form.reset());

        const userSpan = document.getElementById('user-index');
        if (userSpan) {
            userSpan.innerText = '';
        }

        document.getElementById('main-app').classList.add('hidden');
        document.getElementById('login-screen').classList.remove('hidden');
    }