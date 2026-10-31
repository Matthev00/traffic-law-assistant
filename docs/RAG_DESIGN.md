# Projekt RAG

Dokument opisuje plan na E2 i E3. Nic z tego nie jest jeszcze zaimplementowane.

## Korpus

Źródło to API ELI Sejmu. Skrypt `scripts/fetch_corpus.py` zapisze teksty i `data/corpus/manifest.json` z ELI, statusem, datą pobrania i SHA-256.

| `act_id` | Akt | W RAG od | Uwagi |
|---|---|---|---|
| `prd` | Prawo o ruchu drogowym, Dz.U. 2024 poz. 1251 | E2 | HTML ze strukturą. Nowelizacje z 2025 i 2026 nie są w tekście jednolitym. |
| `zsd` | Znaki i sygnały, Dz.U. 2019 poz. 2310 | E2 | HTML. Zmiany: 2021/433, 2022/2372, 2026/133. |
| `ewid` | Ewidencja kierujących, Dz.U. 2026 poz. 724 | E2, bez załączników | PDF. Obowiązuje od 3 VI 2026. |
| `grzywny` | Dz.U. 2013 poz. 1624, 2021 poz. 2484, 2023 poz. 1256 | Tylko tool | Tabele grzywien. |
| `kw` | Kodeks wykroczeń, rozdział o ruchu drogowym | Do oceny w E3 | Reguły recydywy i sumowania. |

Największe ryzyko to nowelizacje poza tekstem jednolitym. Każdy dokument ma `as_of`, a odpowiedzi mają zastrzeżenie, że nie są poradą prawną.

## Mandaty i punkty

Tabele punktów i grzywien nie trafiają do RAG, tylko do toola w E3:

- Pytanie o mandat wymaga obliczeń, a te powinien wykonać kod.
- Tabele są danymi strukturalnymi i najtrudniej je parsować z PDF.
- Tekst `ewid` bez załączników i tak jest w RAG.

Żeby zysk z toola był wiarygodny, w E3 wykonujemy run kontrolny `e3-rag-tariff`. Te same wiersze taryfikatora z kodu indeksujemy jako chunki i porównujemy z toolem na tych samych pytaniach.

## BM25

Dwa mierzone kroki:

1. **Domyślny Qdrant.** `models.Document(text=..., model="Qdrant/bm25")` i sparse vector z `Modifier.IDF`. Bez własnej tokenizacji. Domyślnie działa angielski stemmer i stopwords, więc to świadomy baseline. Wymaga Qdranta z Dockera.
2. **BM25 PL.** Lematyzacja `simplemma`, polskie stopwords i tokenizer identyfikatorów: `B-25`, `B25` i `b 25` dają `b-25`, a `art. 27a` zostaje jednym tokenem. Sparse vector liczymy w aplikacji, bo stemmery Qdranta nie obsługują polskiego.

Czy drugi krok pomaga, pokaże accuracy i recall po zmianie.

## Chunking

Baseline: `recursive` 800/120 ze startera.

Docelowo chunking strukturalny:

- ustawa: ustęp to chunk, krótki artykuł może być jednym chunkiem;
- znaki: jeden znak to jeden chunk, a tabliczki T-23a–j osobno z odniesieniem do znaku;
- zbyt długie jednostki: fallback rekurencyjny, około 1000 znaków, overlap 10–15%, bez overlapu na granicach strukturalnych;
- do embeddingu idzie breadcrumb: `Prawo o ruchu drogowym › Rozdział 3 › Art. 27 ust. 1`.

Porównania robimy przy podobnym budżecie kontekstu, a nie przy tym samym k.

## Kolekcja Qdrant

Wektory nazwane: `bm25` i `dense` (cosine).

Payload:

- `text`, `embedding_text`, `chunk_index`, `chunking`, `embed_model`;
- `source_ids`, `parent_id`, `legal_path`, `act_id`, `act_eli`, `as_of`, `effective_from`;
- `unit_type`, `article`, `paragraph`, `point`;
- `sign_codes`, `sign_category`, `vehicle_classes`.

Indeksy payloadu: `act_id`, `unit_type`, `article`, `sign_codes`.

## Pomiar retrievalu

Nie oznaczamy poprawnych chunków, bo zmieniałyby się przy każdym chunkingu. Oznaczamy miejsce w akcie, które zawiera odpowiedź.

1. **Pytanie** ma ręcznie sprawdzone `source_ids`, np. `zsd#B-25` albo `prd#art27.ust1`.
2. **Chunk** dostaje `source_ids` automatycznie przy ingeście, bo parser wie, z jakiego artykułu, ustępu albo znaku pochodzi tekst. Chunk obejmujący dwa ustępy ma dwa identyfikatory.
3. **Trafienie** to chunk, którego `source_ids` mają część wspólną z listą w pytaniu.

Przykład: pytanie ma `zsd#B-25`, a wyszukiwarka zwraca chunki z `zsd#B-23`, `zsd#B-25` i `prd#art24.ust1`. Pierwsze trafienie jest na pozycji 2, więc recall@1 = 0, recall@3 = 1, a reciprocal rank = 0,5. Gdy pytanie wymaga kilku miejsc, recall to ułamek znalezionych. MRR to średnia reciprocal rank ze wszystkich pytań.

Ograniczenia:

- Duży chunk łatwiej trafia, dlatego chunkingi porównujemy przy podobnym budżecie znaków w kontekście, a nie przy tym samym k.
- Etykiety mogą być niepełne. Jeśli inny przepis też zawiera odpowiedź, wynik zaniży recall. Takie przypadki dopisujemy do `source_ids` w nowej wersji benchmarku.
- Dobry retrieval nie gwarantuje dobrej odpowiedzi, dlatego recall mierzymy obok accuracy.

Do recall wchodzą tylko pytania, których `source_ids` istnieją w indeksie. Odmowy mają pustą listę, a pytania o tabele mandatów wskazują dane spoza RAG, więc nie wchodzą automatycznie.

## Hybryda

Prefetch `dense` i `bm25` oraz fuzja RRF w Qdrant Query API. Kod znaku wykryty w pytaniu może zawęzić wyniki filtrem po `sign_codes`.

Qdrant nie zwraca list z prefetchów, więc żeby zobaczyć wkład każdej wyszukiwarki, wykonamy też osobne zapytania albo policzymy fuzję w aplikacji. Wyszukiwanie owiniemy w span OpenTelemetry, a ślad trafi do W&B Weave razem z wywołaniami modelu.

## Tool taryfikatora

Toole to funkcje Pydantic AI rejestrowane przez `@agent.tool`, z typowanymi argumentami i opisami po angielsku. Dane taryfikatora to typowane modele w kodzie: kod, opis, zakres km/h, punkty, grzywna, grzywna przy recydywie, podstawa prawna.

Toole:

- `calculate_speeding(limit_kmh, actual_kmh, repeat_offense)`;
- `lookup_offense(query)`;
- `sum_penalties(offense_codes)`.

Reguły do uwzględnienia, potwierdzone w `ewid`: naruszenia jednym czynem sumują się, z wyjątkami z § 7, a przy wyprzedzaniu jednego pojazdu liczy się tylko naruszenie o największej liczbie punktów. Reguły recydywy i sumowania grzywien doprecyzujemy w Kodeksie wykroczeń.
