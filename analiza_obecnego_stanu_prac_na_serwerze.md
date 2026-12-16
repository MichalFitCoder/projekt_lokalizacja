# Status prac: Lokalizacja 4 narożników podstawy pojazdów (Sim-to-Real)

## 1. Infrastruktura i baza kodu
* **Środowisko (`serwer-gpu2`):** 4× NVIDIA RTX 5000 Ada (32 GB VRAM); własna kopia robocza projektu w `/home/w_lokalizacja_pojazdow/gogacz_korczykowski/yolo_dev/` (z zachowaniem pełnej kompatybilności z bazą `kod/witek/`).
* **Architektura modelu (`train_points.py`):** `YOLO26m` przekształcony do `PoseModel` (4 dolne narożniki na płaszczyźnie jezdni) z **zamrożonym detektorem** (weryfikacja sumą kontrolną SHA-256 po każdej epoce) oraz głowicą punktów kluczowych uczoną z funkcją straty RLE.
* **Zbudowane narzędzia potoku Sim-to-Real:**
  * `prepare_synthetic_v2.py` – konwerter danych z CARLA i Isaac Sim do formatu treningowego (podział pogrupowany po ujęciach bez wycieku kamer, filtr pełnych podstaw w kadrze `all(in_img[:4])`, odcięcie obiektów `< 20×18 px`, oddalonych `> 95 m` oraz silnie zniekształconych przez soczewkę szerokokątną).
  * `sim2real.py` – automatyczna ewaluacja modeli wytrenowanych wyłącznie na symulatorach bezpośrednio na rzeczywistym zbiorze `DAIR-V2X-I` (100 klatek, 1 334 pojazdy referencyjne).
  * `gen_img_carla.py` & `gen_img_isaac.py` – wsadowe generatory danych syntetycznych obejmujące wiele map, pór dnia i warunków pogodowych.

---

## 2. Wyniki dotychczasowych eksperymentów (walidacja na prawdziwych kamerach `DAIR-V2X-I`)

Wszystkie modele oceniono na tym samym zbiorze testowym `DAIR-V2X-I` (`imgsz=960`, 4 punkty podstawy):

| Wariant treningu | Dane treningowe | Recall (`IoU >= 0.5`) | Mediana błędu (`px`) | Średni błąd (`px`) | Błąd / przekątna bbox |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. `sym2280_body_clean_v2_10ep` (`body`, 10 epok)** | 100% Symulator (2 097 klatek, 1 pora dnia) | `81.0%` (1081/1334) | **`22.55 px`** | **`32.78 px`** | **`0.280`** |
| **2. `sym2280_full_v2_20ep` (`full`, 20 epok)** | 100% Symulator (2 097 klatek, pełne zderzaki) | `81.0%` (1081/1334) | `23.95 px` | `35.99 px` | `0.290` |
| **3. `test_10ep` (Baseline Real-to-Real, 10 epok)** | 100% Prawdziwe `DAIR-V2X-I` | `81.0%` (1081/1334) | **`6.96 px`** | **`13.45 px`** | **`0.111`** |

### Kluczowe wnioski z przeprowadzonych testów
* **Pełne zachowanie skuteczności detekcji (`81.0%` Recall):** Zamrożenie detektora pozwala utrzymać identyczną wykrywalność aut na prawdziwych skrzyżowaniach jak w modelu trenowanym na danych rzeczywistych.
* **Przewaga obrysu `body` nad `full`:** Wariant `body` osiągnął niższą medianę błędu (`22.55 px` vs `23.95 px`) — zewnętrzne wystające elementy w wariancie `full` wprowadzają szum na styku z asfaltem.
* **Nasycenie po ~10 epokach na małym zbiorze:** Na 2 097 klatkach minimum straty walidacyjnej osiągane jest w 10. epoce; dalsze wydłużanie treningu bez zwiększenia różnorodności danych powoduje przeuczanie.
* **Bieżący stan na serwerze:** W tle trwa równoległa generacja nowego, odizolowanego zbioru wieloscenariuszowego (**~6 480 obrazów** w katalogach `wyniki_multi/`: CARLA – `Town12` wieczór/pochmurno, `Town15` rano/słonecznie, `Town10HD_Opt` dzień/mokro; Isaac Sim – `city` wieczór/pochmurno, `brownstone` rano/słonecznie).

---

## 3. Plan prac na jutro
1. **Weryfikacja i konwersja nowego zbioru (`~6 480` klatek):** Sprawdzenie zakończonej generacji i zbudowanie odseparowanego manifestu `data/sym_multi_body_v2` za pomocą `prepare_synthetic_v2.py --box-type body`.
2. **Pełny trening (50 epok) i ocena Sim-to-Real:** Uruchomienie 50-epokowego treningu `runs/sym_multi_body_v2_50ep` na zróżnicowanym zbiorze wieloscenariuszowym oraz porównanie błędu na `DAIR-V2X-I` z dotychczasowym wynikiem `22.55 px`.
3. **Kolejne kroki (po uzyskaniu wyników bazowych):** Połączenie starego i nowego zbioru syntetycznego (~8 800 klatek), wprowadzenie augmentacji CCTV (szum, kompresja, rozmycie), dodanie metryk w metrach (homografia BEV) oraz wariant hybrydowy (*pre-training* syntetyczny + mała próbka danych rzeczywistych).