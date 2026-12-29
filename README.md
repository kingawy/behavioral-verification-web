# System behawioralnej weryfikacji użytkownika aplikacji webowej

Repozytorium zawiera kod źródłowy prototypu opracowanego w ramach pracy dyplomowej.

- **Temat pracy (PL):** System behawioralnej weryfikacji użytkownika aplikacji webowej z wykorzystaniem uczenia maszynowego
- **Temat pracy (EN):** Behavioral user verification system for a web application using machine learning methods
- **Autor:** Kinga Wyczesany
- **Opiekun pracy:** dr Krzysztof Grochot

## Opis projektu

Projekt stanowi lokalny prototyp badawczy służący do oceny wykonalności ciągłej, nieinwazyjnej weryfikacji tożsamości użytkownika w aplikacji webowej. Interfejs webowy **SecureBank** wzorowany jest na serwisie bankowości elektronicznej i pełni wyłącznie rolę środowiska testowego (nie implementuje rzeczywistego uwierzytelniania ani operacji bankowych).

Po zalogowaniu aplikacja zbiera w tle uśrednione parametry interakcji z klawiaturą i urządzeniem wskazującym w rozłącznych, 15-sekundowych oknach czasowych. Ze względu na ochronę prywatności system nie zapisuje treści wpisywanego tekstu ani surowych współrzędnych ruchu kursora, a rejestracja zdarzeń jest wyłączona na ekranie logowania.

W warstwie serwerowej kompletne wektory 6 cech są standaryzowane i oceniane w czasie rzeczywistym przez jednoklasowy autoenkoder (szkielet architektury `amaye15/autoencoder` wytrenowany od podstaw w PyTorch na danych właściciela konta). Na podstawie błędu rekonstrukcji (MSE) i progów kwantylowych (95. i 99. percentyl na zbiorze walidacyjnym) każde okno otrzymuje jedną z decyzji: `normal`, `observation`, `risk` lub `skipped_incomplete_window` w przypadku brakujących cech.

## Analizowane cechy behawioralne

| Cecha w systemie | Opis | Jednostka |
| :--- | :--- | :--- |
| `dwell_time_avg` | Średni czas przytrzymania klawisza (filtr 0–2000 ms) | ms |
| `flight_time_avg` | Średni czas przelotu między kolejnymi klawiszami (filtr 0–5000 ms) | ms |
| `mouse_distance_avg` | Średnia odległość euklidesowa między próbkami ruchu kursora (co min. 50 ms) | px |
| `mouse_velocity_avg` | Średnia prędkość przemieszczania kursora | px/s |
| `click_interval_avg` | Średni odstęp między kolejnymi kliknięciami (dla min. 2 kliknięć) | ms |
| `click_counts` | Łączna liczba kliknięć w oknie | – |

## Struktura katalogów

```text
.
├── app/
│   ├── app.py                     # Serwer Flask i punkty końcowe REST API
│   ├── database.py                # Obsługa połączeń i zapytań do SQLite
│   ├── export_dataset.py          # Eksport sesji i okien z SQLite do pliku CSV
│   ├── schema.sql                 # Schemat relacyjnej bazy danych (sessions, behavior_windows)
│   ├── static/
│   │   ├── app.js                 # Logika interfejsu SPA i przebiegu sesji (90 s)
│   │   ├── behavior_collector.js  # Zbieranie zdarzeń i wysyłka 15-sekundowych okien
│   │   └── style.css              # Style interfejsu aplikacji SecureBank
│   └── templates/
│       └── index.html             # Widoki aplikacji webowej
├── analysis/
│   ├── check_curve.py             # Krzywa uczenia dla 500 epok (tryb eval)
│   ├── evaluate_results.py        # Korelacje, bootstrap, ROC/AUC/EER, test U, reguły sesyjne
│   ├── check_min_samples.py       # Analiza progu minimalnej liczby zdarzeń klawiaturowych
│   └── compare_models.py          # Porównanie z One-Class SVM, Isolation Forest i odl. Mahalanobisa
├── data/
│   └── .gitkeep                   # Katalog na lokalną bazę behavioral_data.db oraz pliki CSV
├── model/
│   ├── train.py                   # Standaryzacja (80% sesji) i trening autoenkodera (100 epok)
│   ├── calculate_thresholds.py    # Kalibracja progów decyzyjnych P95 i P99 na walidacji (20%)
│   ├── predict.py                 # Klasa BehaviorEvaluator używana podczas oceny na żywo
│   └── saved_model/
│       ├── autoencoder_weights.pt # Zamrożone wagi wytrenowanego modelu
│       ├── scaler.pkl             # Dopasowany obiekt StandardScaler
│       └── thresholds.json        # Skalibrowane progi błędu MSE (tau_1, tau_2)
├── LICENSE                        # Licencja MIT oraz informacja o Apache-2.0 (amaye15/autoencoder)
├── requirements.txt               # Lista wymaganych bibliotek Pythona
└── README.md
```

## Uruchomienie lokalne

```bash
pip install -r requirements.txt
python app/app.py
```

Po uruchomieniu aplikacja jest dostępna pod adresem `[http://127.0.0.1:5000](http://127.0.0.1:5000)`. Ze względów prywatności lokalna baza danych (`data/behavioral_data.db`) oraz pliki CSV nie są udostępniane w repozytorium.

## Licencja

Kod źródłowy prototypu udostępniono na licencji MIT (szczegóły w pliku `LICENSE`). Szkielet architektury autoenkodera pobierany jest z repozytorium `amaye15/autoencoder` (rewizja `0fa67db3688eba6a331057498a08ab90d3762f3f`) na licencji Apache-2.0, bez gotowych wag.