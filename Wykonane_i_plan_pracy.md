# Raport postępu prac: Lokalizacja 4 narożników podstawy pojazdów (Sim-to-Real)

## 1. Cel bieżącego etapu
Sprawdzenie, na ile model oparty na architekturze **YOLO26m-pose** (z zamrożonym detektorem i trenowaną wyłącznie głowicą punktów kluczowych), wytrenowany **wyłącznie na danych syntetycznych** (CARLA + NVIDIA Isaac Sim), jest w stanie generalizować na **rzeczywiste nagrania z kamer drogowych (`DAIR-V2X-I`)** w trybie *Zero-Shot Sim-to-Real* (bez udziału prawdziwych klatek w procesie uczenia).

---

## 2. Zbudowane narzędzia i potok przetwarzania danych
1. **Konwerter i filtr danych syntetycznych (`prepare_synthetic.py` $\rightarrow$ `prepare_synthetic_v2.py`):**
   * Połączenie ujęć z dwóch niezależnych silników symulacyjnych (**CARLA** i **Isaac Sim**) przy zachowaniu spójnej geometrii 4 dolnych narożników na płaszczyźnie jezdni (zgodnej z definicją w `DAIR-V2X-I`) oraz podziału na zbiory `train`/`val` pogrupowanego po ujęciach (brak wycieku danych między kamerami tego samego kadru).
   * Wprowadzenie wielostopniowego filtrowania jakościowego etykiet (odrzucenie pojazdów z uciętą podstawą na krawędzi kadru, obiektów szczątkowych `< 20×18 px`, ekstremalnie oddalonych `> 95 m` oraz nienaturalnie zniekształconych przez szerokokątny obiektyw).
2. **Narzędzie wizualnej weryfikacji zbiorów (`wizualizuj_sym.py`):**
   * Automatyczne renderowanie próbnych klatek z obu symulatorów w celu potwierdzenia poprawnej projekcji 3D $\rightarrow$ 2D i kolejności punktów kluczowych przed uruchomieniem treningu.
3. **Ewaluator transferu domenowego (`sim2real.py`):**
   * Skrypt oceniający modele wytrenowane na symulatorze bezpośrednio na walidacyjnym zbiorze rzeczywistym `DAIR-V2X-I` (100 obrazów, 1 334 pojazdy referencyjne), liczący wykrywalność (`Recall` przy `IoU >= 0.5`), błąd średni i medianowy w pikselach oraz błąd znormalizowany względem przekątnej ramki pojazdu.

---

## 3. Dotychczasowe eksperymenty i wyniki (10 epok, `imgsz=960`)

Każdy model był uczony przez 10 epok na 4 punkty podstawy pojazdu:

| Wariant eksperymentu | Domena treningowa | Domena testowa | Wykrywalność (`Recall`) | Mediana błędu (`px`) | Średni błąd (`px`) | Błąd znormalizowany (przekątna bbox) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Surowe dane syntetyczne (`sym2280_body_10ep`)** | CARLA + Isaac Sim (2 257 klatek, filtr bazowy) | Symulator (val) | `38.5%` | `10.70 px` | `37.64 px` | `0.129` |
| **2. Oczyszczone dane syntetyczne (`sym2280_body_clean_v2_10ep`)** | CARLA + Isaac Sim (2 097 klatek, pełne podstawy) | Symulator (val) | `42.1%` | **`8.56 px`** (-20%) | **`26.07 px`** (-31%) | **`0.122`** |
| **3. Zero-Shot Sim-to-Real (`sym2280_body_clean_v2_10ep`)** | **100% Symulator** (0% danych real) | **Prawdziwy świat (`DAIR-V2X-I`)** | **`81.0%`** (1081 / 1334 aut) | **`22.55 px`** | **`32.78 px`** | **`0.280`** |
| **4. Punkt odniesienia Real-to-Real (`test_10ep`)** | **100% Prawdziwy świat (`DAIR-V2X-I`)** | **Prawdziwy świat (`DAIR-V2X-I`)** | **`81.0%`** (1081 / 1334 aut) | **`6.96 px`** | **`13.45 px`** | **`0.111`** |

*(W trakcie realizacji: **Eksperyment 5 (`sym2280_full_v2_20ep`)** — trening przez 20 epok na pełnych gabarytach pojazdu wraz ze zderzakami `--box-type full` oraz zaostrzonym filtrem odległości i proporcji).*

---

## 4. Kluczowe wnioski badawcze (co udało się ustalić)

1. **Brak utraty zdolności detekcji (`81.0%` Recall na prawdziwych kamerach):**
   * Zamrożenie detektora podczas uczenia głowicy *pose* pozwoliło w pełni zachować skuteczność wykrywania prawdziwych pojazdów na skrzyżowaniach `DAIR-V2X-I` (identyczne 1 081 wykrytych pojazdów jak w modelu uczonym na danych rzeczywistych).
2. **Wpływ czystości etykiet na zbieżność treningu:**
   * Odcięcie ~21% pojazdów częściowo uciętych na brzegach obrazu obniżyło średni błąd na walidacji syntetycznej z **37.64 px** do **26.07 px** (-31%), a medianę z **10.70 px** do **8.56 px** (-20%).
3. **Diagnoza luki domenowej (*Domain Gap*: `22.55 px` vs `6.96 px`):**
   * Analiza wizualna predykcji na prawdziwych klatkach (`previews_sim2real`) pokazała, że model prawidłowo wyznacza płaszczyznę asfaltu i kierunek pojazdu, ale ramki w wariancie `body` są systematycznie nieznacznie krótsze niż wzorce z `DAIR-V2X-I` (ponieważ adnotacje LiDAR w `DAIR-V2X-I` obejmują pełny obrys zderzaków).
   * W surowych danych z CARLI pojawiały się również rzuty pojazdów odległych lub zasłoniętych przez zabudowę, co zaniżało recall na walidacji symulacyjnej i wprowadzało szum w funkcji straty — ten problem zaadresowano w `prepare_synthetic_v2.py` (`--box-type full`, `max_distance=95m`).

---

## 5. Plan kolejnych kroków
1. **Ocena wariantu `sym2280_full_v2_20ep`:** Sprawdzenie, o ile przejście z obrysu `body` na `full` (zderzaki) oraz wydłużenie treningu do 20 epok zmniejszy błąd *Zero-Shot Sim-to-Real* na `DAIR-V2X-I`.
2. **Skalowanie zbioru syntetycznego (generacja nocna):** Wygenerowanie większego, bardziej zróżnicowanego zbioru danych z CARLI i Isaac Sima (różne pory dnia, warunki pogodowe, natężenie ruchu i kąty kamer).
3. **Pełny trening (50 epok):** Przeprowadzenie pełnego cyklu uczenia na rozszerzonym zbiorze syntetycznym w celu wyznaczenia docelowej granicy dokładności *Zero-Shot Sim-to-Real* (a w kolejnym kroku porównanie z wariantem hybrydowym *Sim-to-Real + mała próbka danych rzeczywistych*).