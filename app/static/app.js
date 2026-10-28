const SESSION_ID = 'ses_' + Date.now();

const transactions = [
     {
        date: '2026-10-14',
        name: 'Carrefour',
        title: 'Zakupy spożywcze',
        amount: -86.40
    },
    {
        date: '2026-10-13',
        name: 'Michał Nowak',
        title: 'Zwrot za bilety',
        amount: 74.00
    },
    {
        date: '2026-10-07',
        name: 'Starbucks',
        title: 'Kawiarnia',
        amount: -24.90
    },
    {
        date: '2026-10-06',
        name: 'Uber',
        title: 'Przejazd',
        amount: -31.70
    },
    {
        date: '2026-10-04',
        name: 'Żabka',
        title: 'Zakupy spożywcze',
        amount: -34.90
    },
    {
        date: '2026-10-03',
        name: 'Anna Nowak',
        title: 'Zwrot za obiad',
        amount: 85.00
    },
    {
        date: '2026-10-03',
        name: 'Biedronka',
        title: 'Zakupy spożywcze',
        amount: -126.43
    },
    {
        date: '2026-10-01',
        name: 'Orlen',
        title: 'Paliwo',
        amount: -240.00
    },
    {
        date: '2026-09-29',
        name: 'PKP Intercity',
        title: 'Bilet kolejowy',
        amount: -79.00
    },
    {
        date: '2026-09-27',
        name: 'Netflix',
        title: 'Subskrypcja',
        amount: -49.99
    },
    {
        date: '2026-09-26',
        name: 'Jan Kowalski',
        title: 'Zwrot za zakupy',
        amount: 120.00
    },
    {
        date: '2026-09-23',
        name: 'Apteka Medica',
        title: 'Zakup leków',
        amount: -42.60
    },
    {
        date: '2026-09-21',
        name: 'Restauracja Pizzeria',
        title: 'Kolacja',
        amount: -98.00
    },
    {
        date: '2026-09-21',
        name: 'Allegro',
        title: 'Zakup online',
        amount: -159.90
    },
    {
        date: '2026-09-20',
        name: 'Firma XYZ',
        title: 'Wynagrodzenie',
        amount: 5254.23
    },
    {
        date: '2026-09-19',
        name: 'Rossmann',
        title: 'Drogeria',
        amount: -64.38
    },
    {
        date: '2026-09-17',
        name: 'Uber',
        title: 'Przejazd',
        amount: -28.45
    },
    {
        date: '2026-09-17',
        name: 'Lidl',
        title: 'Zakupy spożywcze',
        amount: -110.76
    },
    {
        date: '2026-09-16',
        name: 'Kino City',
        title: 'Bilet filmowy',
        amount: -42.00
    },
    {
        date: '2026-09-15',
        name: 'Tomasz Wiśniewski',
        title: 'Zwrot za bilety',
        amount: 60.00
    },
    {
        date: '2026-09-10',
        name: 'Amazon',
        title: 'Zakup online',
        amount: -189.90
    },
    {
        date: '2026-09-06',
        name: 'Urząd Miasta',
        title: 'Opłata administracyjna',
        amount: -120.00
    },
    {
        date: '2026-09-04',
        name: 'Firma XYZ',
        title: 'Wynagrodzenie',
        amount: 5100.00
    },
    {
        date: '2026-09-03',
        name: 'Apteka Medica',
        title: 'Zakup leków',
        amount: -36.20
    }
]

function renderTransaction(list = transactions) {
    const tbody = document.getElementById('transaction-body');

    if(!tbody) return;
    tbody.innerHTML = '';
    list.forEach(transaction => {
        const row = document.createElement('tr');
        row.classList.add('clickable-transaction');

        const amountText = transaction.amount >= 0
            ? `+${transaction.amount.toFixed(2)} PLN`
            : `${transaction.amount.toFixed(2)} PLN`;

        const amountClass = transaction.amount >= 0 ? 'amount-plus' : 'amount-minus';

        row.innerHTML = `
            <td>${transaction.date}</td>
            <td>${transaction.name}</td>
            <td>${transaction.title}</td>
            <td class="${amountClass}">${amountText.replace('.',',')}</td>
        `;

        row.addEventListener('click', () => {
            openTransactionDetails(transaction.date, transaction.name, transaction.title, amountText.replace('.',','));
        });
        tbody.appendChild(row);
    });
}

function renderDashboardTransactions() {
    const tbody = document.getElementById('dashboard-transaction-body');

    if(!tbody) return;
    const latestTransactions = [...transactions]
        .sort((a, b) => {
            return new Date(b.date) - new Date(a.date);
    })
    .slice(0, 3);

    tbody.innerHTML = '';
    latestTransactions.forEach(transaction => {
        const row = document.createElement('tr');
        row.classList.add('clickable-transaction');

        const amountText = transaction.amount >= 0
            ? `+${transaction.amount.toFixed(2)} PLN`
            : `${transaction.amount.toFixed(2)} PLN`;

        const amountClass = transaction.amount >= 0 ? 'amount-plus' : 'amount-minus';

        row.innerHTML = `
            <td>${transaction.date}</td>
            <td>${transaction.name}</td>
            <td>${transaction.title}</td>
            <td class="${amountClass}">${amountText.replace('.',',')}</td>
        `;

        row.addEventListener('click', () => {
            openTransactionDetails(transaction.date, transaction.name, transaction.title, amountText.replace('.',','));
        });
        tbody.appendChild(row);
    });
}


//czas trwania sesji eksperymentalnej (1.5 minuty = 90 000 ms)
const EXPERIMENT_SESSION_DURATION_MS = 90000;
let experimentSessionTimeoutID = null;

function startExperimentSessionTimer() {
    clearExperimentSessionTimer();
    experimentSessionTimeoutID = window.setTimeout(async () => { console.log("Sesja została zakończona po 1,5 minuty."); 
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
            await BehaviorCollector.start(userIndex, "owner_normal");
            startExperimentSessionTimer();

        } catch (error) {
            console.error("Nie udało się rozpocząć sesji:", error);
            alert("Nie udało się rozpocząć sesji. Spróbuj ponownie.");

            return;
        }
        document.getElementById('login-screen').classList.add('hidden');
        document.getElementById('main-app').classList.remove('hidden');
        switchView('dashboard');
        filterTransactions();
        renderDashboardTransactions();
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

    function openTransactionDetails(date, name, title, amount) {
        document.getElementById('transaction-detail-date').innerText = date;
        document.getElementById('transaction-detail-name').innerText = name;
        document.getElementById('transaction-detail-title').innerText = title;
        document.getElementById('transaction-detail-amount').innerText = amount;

        document.getElementById('transaction-note').value = '';
        document.getElementById('transaction-modal').classList.remove('hidden');
    }

    function closeTransactionDetails() {
        document.getElementById('transaction-modal').classList.add('hidden');
    }

    function saveTransactionNote() {
        const note = document.getElementById('transaction-note').value.trim();
        if (!note) {
            alert('Najpierw wpisz notatkę.');
            return;
        }
        alert('Notatka została zapisana.');
    }

    function repeatTransaction() {
        closeTransactionDetails();
        switchView('transfer');
        alert('Przejdź do formularza i uzupełnij dane przelewu.');
    }

    function reportTransaction() {
        closeTransactionDetails();
        switchView('messages');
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
        const query = document.getElementById('search-input').value.toLowerCase().trim();
        const type = document.getElementById('type-filter').value;
        const period = document.getElementById('period-filter').value;
        const dateFrom = document.getElementById('date-from').value;
        const dateTo = document.getElementById('date-to').value;

        const today = new Date();
        const filtered = transactions.filter(transaction => {
            const searchText = `${transaction.name} ${transaction.title}`.toLowerCase();
            const matchSearch = searchText.includes(query);
            let matchType = true;
            if (type === 'received') {
                matchType = transaction.amount > 0;}
            if (type === 'sent') {
                matchType = transaction.amount < 0;}

            const transactionDate = new Date(transaction.date + 'T00:00:00');
            let matchDate = true;
            if (period === 'current-month') {
                matchDate = transactionDate.getMonth() === today.getMonth() && transactionDate.getFullYear() === today.getFullYear();
            } else if (period === 'previous-month') {
                const previousMonth = new Date(today.getFullYear(), today.getMonth() - 1, 1);
                matchDate = transactionDate.getMonth() === previousMonth.getMonth() && transactionDate.getFullYear() === previousMonth.getFullYear();
            } else if (period === 'last-14-days') {
                const fourteenDaysAgo = new Date(today);
                fourteenDaysAgo.setDate(today.getDate() - 14);
                matchDate = transactionDate >= fourteenDaysAgo && transactionDate <= today;
            } else if (period === 'custom') {
                if (dateFrom) {
                    const fromDate = new Date(dateFrom + 'T00:00:00');
                    matchDate = matchDate && transactionDate >= fromDate;
                }
                if (dateTo) {
                    const toDate = new Date(dateTo + 'T00:00:00');
                    matchDate = matchDate && transactionDate <= toDate;
                }
            }
            return matchSearch && matchType && matchDate;
                    
        });

        renderTransaction(filtered);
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