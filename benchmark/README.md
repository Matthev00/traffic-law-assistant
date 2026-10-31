# Benchmark

`golden_v1.jsonl` zawiera 40 pytań z poprawnymi odpowiedziami, sprawdzonych w aktach prawnych według stanu na 30 X 2026.

Wynik to jedna liczba: accuracy. Nie zakładamy z góry, które pytanie skorzysta na której zmianie. Pokażą to eksperymenty i `tla eval compare`.

## Rekord

```json
{
  "id": "q001",
  "question": "Jaka jest dopuszczalna prędkość na obszarze zabudowanym?",
  "answer": "50 km/h",
  "expected": {"must_include": [["50"]]},
  "source_ids": ["prd#art20.ust1"]
}
```

`expected` mówi, jak sprawdzić odpowiedź automatycznie. Może zawierać:

- `must_include`: listę grup, z których każda musi mieć w odpowiedzi co najmniej jedną opcję, po normalizacji wielkości liter i polskich znaków;
- `points` i `fine_pln`: dokładne liczby;
- `refusal`: `true`, gdy poprawna jest odmowa.

`source_ids` wskazują miejsca w aktach, a nie chunki. Posłużą do pomiaru retrievalu w E2 i zostaną potwierdzone po parsowaniu korpusu.

## Wyniki

Odpowiedź albo przechodzi, albo nie. Błędny format odpowiedzi modelu liczy się jako niezaliczone pytanie.

Ocena jest celowo prosta i opiera się na słowach kluczowych, więc może przepuścić odpowiedź, która zawiera dobre słowo w złym zdaniu. Odpowiedzi modelu są w tabeli pytań w W&B.

## Zasady

- Zestaw zamrażamy przed etapami ulepszania. Po rozbudowie liczymy wszystkie warianty od nowa.
- Przy 40 pytaniach jedno pytanie to 2,5 punktu procentowego, więc małych różnic nie traktujemy jako dowodu.
