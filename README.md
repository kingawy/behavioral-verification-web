# System behawioralnej weryfikacji użytkownika aplikacji webowej

## Temat pracy

pl: System behawioralnej weryfikacji użytkownika aplikacji webowej z wykorzystaniem metod uczenia maszynowego.

eng: Behavioral user verification system for a web application using machine learning methods.

## Cel projektu

Celem projektu jest stworzenie aplikacji webowej, która zbiera dane opisujące sposób korzystania z aplikacji przez użytkownika.

Analizowane są między innymi:

- sposób pisania na klawiaturze,
- ruchy kursora,
- tempo kliknięć,
- intensywność korzystania z aplikacji.

Na podstawie zebranych danych model uczenia maszynowego będzie sprawdzał, czy bieżące zachowanie jest podobne do zachowania właściciela konta.

## Aktualny etap projektu

Obecnie wykonane są:

- przykładowa aplikacja webowa przypominająca aplikację bankową,
- frontend wykonany w HTML, CSS i JavaScript,
- backend Flask z endpointami API,
- lokalna baza danych SQLite,
- obsługa rozpoczęcia i zakończenia sesji użytkownika,
- podział sesji na okna czasowe,
- zbieranie rzeczywistych cech behawioralnych,
- zapis wektorów cech do bazy danych,
- automatyczne zakończenie sesji po określonym czasie,
- zapis liczby próbek wykorzystanych do obliczenia średnich,
- skrypt do analizy jakości danych,
- skrypt do eksportu danych z SQLite do CSV,

Model uczenia maszynowego nie jest jeszcze podłączony do aplikacji działającej na żywo.

## Technologie

Projekt wykorzystuje:

- Python,
- Flask,
- HTML,
- CSS,
- JavaScript,
- SQLite,
- Git i GitHub.

W późniejszym etapie planowane jest użycie:

- modelu Autoencoder,
- biblioteki PyTorch lub Transformers,
- StandardScaler,
- Docker i Docker Compose.

## Architektura

Aktualny przepływ danych:

```text
Użytkownik korzysta z aplikacji
        ↓
JavaScript zbiera dane behawioralne
        ↓
Co 15 sekund powstaje wektor cech
        ↓
Wektor jest wysyłany do Flask API
        ↓
Flask zapisuje dane w SQLite
```

Planowany przepływ docelowy:

```text
Akcje użytkownika
        ↓
Zbieranie danych w JavaScript
        ↓
Zapis wektora do bazy danych
        ↓
Przekazanie wektora do modelu
        ↓
Obliczenie błędu rekonstrukcji
        ↓
Moduł decyzyjny
        ↓
Reakcja aplikacji
```

## Sesje i okna czasowe

Sesja rozpoczyna się po poprawnym zalogowaniu użytkownika.

Sesja kończy się:

- po ręcznym wylogowaniu,
- albo po upływie ustawionego czasu eksperymentalnego.

Jedna sesja jest dzielona na okna po 15 sekund.

Przykład sesji trwającej 2 minuty:

```text
Sesja
├── okno 1: 0–15 sekund
├── okno 2: 15–30 sekund
├── okno 3: 30–45 sekund
├── okno 4: 45–60 sekund
├── okno 5: 60–75 sekund
├── okno 6: 75–90 sekund
├── okno 7: 90–105 sekund
└── okno 8: 105–120 sekund
```

Czas sesji jest ustawiony w kodzie JavaScript w zmiennej:

```javascript
EXPERIMENT_SESSION_DURATION_MS
```

Długość okna znajduje się w obiekcie `BehaviorCollector`:

```javascript
windowDurationMs: 15000
```

## Zbierane cechy

### `dwell_time_avg`

Średni czas przytrzymania klawisza.

Obliczany jako różnica między puszczeniem a naciśnięciem tego samego klawisza:

```text
dwell_time = keyup_time - keydown_time
```

Jednostka: milisekundy.

### `flight_time_avg`

Średni czas między puszczeniem jednego klawisza a naciśnięciem kolejnego:

```text
flight_time = next_keydown_time - previous_keyup_time
```

Jednostka: milisekundy.

### `mouse_velocity_avg`

Średnia prędkość ruchu kursora.

Obliczana na podstawie odległości pomiędzy kolejnymi pozycjami kursora oraz czasu ruchu.

Jednostka: piksele na sekundę.

### `mouse_distance_avg`

Średni dystans pomiędzy kolejnymi zarejestrowanymi pozycjami kursora.

Jednostka: piksele.

### `click_interval_avg`

Średni czas pomiędzy kolejnymi kliknięciami.

Wartość może być obliczona, jeżeli w danym oknie wystąpiły przynajmniej dwa kliknięcia.

Jednostka: milisekundy.

### `click_counts`

Liczba kliknięć wykonanych w danym oknie czasowym.

Cecha opisuje intensywność korzystania z aplikacji.

Jednostka: liczba kliknięć.

## Pola techniczne

Każda sesja zawiera między innymi:

```text
session_id
user_id
label
started_at
ended_at
duration_ms
```

Każde okno zawiera między innymi:

```text
session_id
window_index
window_started_at
window_ended_at
dwell_samples_count
flight_samples_count
mouse_samples_count
```

## Format danych

### Rozpoczęcie sesji

Przykładowe dane wysyłane do endpointu rozpoczynającego sesję:

```json
{
  "session_id": "ses_1721812345678",
  "user_id": "123456",
  "label": "owner_normal",
  "started_at": "2026-07-23T08:30:00.000Z"
}
```

### Wektor pojedynczego okna

```json
{
  "session_id": "ses_1721812345678",
  "window_index": 1,
  "window_started_at": "2026-07-23T08:30:00.000Z",
  "window_ended_at": "2026-07-23T08:30:15.000Z",
  "dwell_time_avg": 142.3,
  "flight_time_avg": 89.1,
  "mouse_velocity_avg": 318.5,
  "click_interval_avg": 1900.0,
  "mouse_distance_avg": 24.8,
  "click_counts": 5,
  "dwell_samples_count": 18,
  "flight_samples_count": 16,
  "mouse_samples_count": 94
}
```

### Zakończenie sesji

```json
{
  "ended_at": "2026-07-23T08:33:00.000Z",
  "duration_ms": 180000
}
```

## Baza danych

Baza danych znajduje się w pliku:

```text
data/behavioral_data.db
```

Baza zawiera dwie główne tabele.

### `sessions`

Przechowuje informacje o całych sesjach użytkownika.

Jeden rekord odpowiada jednej sesji.

### `behavior_windows`

Przechowuje wektory cech behawioralnych.

Jedna sesja może posiadać wiele rekordów w tej tabeli.

Relacja:

```text
jedna sesja
        ↓
wiele okien behawioralnych
```

## Endpointy API

Backend posiada trzy główne endpointy:

```text
POST /api/sessions
```

Rozpoczyna nową sesję.

```text
POST /api/behavior/windows
```

Zapisuje pojedynczy wektor cech.

```text
PATCH /api/sessions/<session_id>
```

Kończy sesję i zapisuje czas jej trwania.

## Uruchomienie aplikacji

Przejdź do folderu aplikacji:

```powershell
cd app
```

Uruchom Flask:

```powershell
python app.py
```

Następnie otwórz w przeglądarce adres wyświetlony w terminalu, najczęściej:

```text
http://127.0.0.1:5000
```

Aplikację zatrzymuje się w terminalu za pomocą:

```text
Ctrl + C
```

## Sprawdzenie bazy danych

Jeżeli plik `check_database.py` znajduje się w folderze `app`, uruchom:

```powershell
cd app
python check_database.py
```

Skrypt wyświetla zapisane sesje oraz okna behawioralne.

## Analiza jakości danych

Do analizy danych zapisanych w bazie służy skrypt:

```text
app/analyze_dataset.py
```

Uruchomienie z głownego folderu projektu:

python aap\analyze_dataset,py


## Pliki ignorowane przez Git

Do repozytorium nie powinny trafiać:

- lokalna baza SQLite,
- pliki tymczasowe SQLite,
- wyeksportowane lokalne pliki CSV z danymi,
- pliki `.env`,
- foldery środowisk wirtualnych,
- foldery `__pycache__`.

## Następne kroki

Planowane dalsze prace:

1. uporządkowanie etykiet sesji,
2. analiza jakości zebranych danych,
3. przygotowanie ostatecznego scenariusza sesji,
4. analiza brakujących wartości i jakości pomiarów,
5. przygotowanie danych do treningu,
6. podział całych sesji na zbiory treningowy, walidacyjny i testowy,
7. skalowanie cech,
8. trening modelu Autoencoder na rzeczywistych danych,
9. wyznaczenie progów błędu rekonstrukcji,
10. ocena modelu na danych właściciela i innych osób,
11. integracja modelu z aplikacją,
12. implementacja modułu decyzyjnego,
13. przygotowanie kontenerów Docker.