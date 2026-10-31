# Roadmapa

Deadliny kursu: E1 16 XI 2026, E2 7 XII 2026, E3 21 XII 2026, Demo Day 11 I 2027.

Zasada: jedna zmiana naraz, pomiar przed/po na tym samym zestawie i wynik w W&B.

| Termin | Zakres | Pomiar W&B | Efekt |
|---|---|---|---|
| **30 X – 2 XI** | E0: szkielet, Pydantic AI, prompty, API, Compose, CI, benchmark v1, W&B | `e0-bare` dla 4 profili | Działa `make eval` |
| **3–8 XI** | Pobranie i parsowanie `prd`, `zsd`, `ewid`, `manifest.json`, dopięcie `source_ids` do pytań | brak | Korpus gotowy, bez indeksowania |
| **9–15 XI** | Weryfikacja i zamrożenie `golden_v1`, równoległy benchmark, dobór promptu, analiza błędów gołego modelu | `e1-bare` dla 4 profili | Paczka E1 |
| **16 XI** | **Termin E1** | | Goły model, zestaw testowy i wynik bazowy |
| **17–23 XI** | Baseline chunking, domyślny BM25 Qdrant, cytowania, odmowy | `e2-bm25-default` | Pierwszy RAG |
| **24–30 XI** | Chunking strukturalny, payload, BM25 PL | `e2-structural`, `e2-bm25-pl` | Lepszy retrieval leksykalny |
| **1–6 XII** | Dense, hybryda RRF, filtry, trace RRF | `e2-dense`, `e2-hybrid` | Paczka E2 |
| **7 XII** | **Termin E2** | | Wynik przed/po |
| **8–14 XII** | Dane taryfikatora, kalkulatory, testy | Testy jednostkowe | Tool bez modelu |
| **15–20 XII** | Toole w agencie, trace tooli, sweep modeli, run kontrolny | `e3-tool`, `e3-rag-tariff` | Model wybiera narzędzia |
| **21 XII** | **Termin E3** | | Porównanie z E2 |
| **22 XII – 3 I** | Reranking, query rewriting, ewentualnie `golden_v2` | `x-rerank`, `x-query` | Dodatkowe ulepszenia |
| **4–10 I** | Zamrożenie kodu, UI demo, prezentacja, próba | `final` | Pełne przeliczenie |
| **11 I 2027** | **Demo Day + spotkanie** | | 3 min pokazu + 3 min pytań |

## Ryzyka

- **E1 bez RAG.** Slajd wymaga działania „end-to-end na wybranym zakresie danych”, a model bazowy z promptem jest wymieniony przy fine-tuningu. Potwierdzić z prowadzącym przed 16 XI. Jeśli to nie wystarczy, `e2-bm25-default` przesuwamy przed E1, bo korpus będzie gotowy.
- **Gęsty E2.** BM25, chunking i hybryda mieszczą się w trzech tygodniach. Przy opóźnieniu wypadają najpierw reranking i query rewriting.
- **Aktualność danych.** Teksty jednolite nie zawierają części nowelizacji. Każdy akt ma `as_of`, a niepewne pytania usuwamy.
- **Tool calling Bielika.** Oba Bieliki wywołały prostą funkcję `@tool` w 2 z 2 prób, ale nie użyły wyjściowego `tool` output, więc structured output zostaje w trybie `prompted`. Wybór między kilkoma narzędziami sprawdzić na początku E3. Jeśli zawiedzie, agent z toolami pójdzie na Qwen.
- **Pamięć.** Modele uruchamiamy pojedynczo. `qwen3.5:27b` wypadł, bo nie mieścił się w całości na GPU (9% na CPU) i był za wolny. Największym Qwenem jest `qwen-9b-q8`.

## Równoległy benchmark

Sekwencyjny przebieg to około 11–21 minut na model przy 40 pytaniach. Ollama nie ma batch API, ale obsługuje równoległe żądania, co wystarczy, żeby skrócić ten czas. Wdrażamy to przed `e1-bare`:

1. Uruchomić Ollamę z `OLLAMA_NUM_PARALLEL=N`. Domyślnie N = 1.
2. W `run_benchmark` zastąpić pętlę przez `asyncio.gather` z semaforem na N żądań. Nowe ustawienie: `BENCHMARK_CONCURRENCY`.
3. Zmierzyć N = 2 i N = 4 na `bielik-q4` i `qwen-9b-q4`, a potem na większych profilach.

Warunki:

- Efektywny kontekst to N × 16384, więc pamięć rośnie razem z N. Zużycie i podział CPU/GPU sprawdzamy w `ollama ps`. Jeśli model nie mieści się w całości na GPU, zmniejszamy N.
- Latencja pojedynczego pytania przestaje być porównywalna z runem sekwencyjnym, więc czas porównujemy tylko przy tym samym N.
- Sprawdzić przez `tla eval compare`, czy przy tym samym seedzie N > 1 zmienia odpowiedzi względem N = 1.

## Raportowanie do W&B

| Etap | Co dochodzi | Jak |
|---|---|---|
| E0, E1 | Accuracy, tabela pytań, config, prompt, hash benchmarku | `wandb` |
| Od E0 | Prompt, odpowiedź, wywołania modelu, tokeny | Weave, działa w `tracing.py` |
| E2 | Recall@1/3/5, MRR | `wandb`, metryki liczone w kodzie |
| E2, hybryda | Zapytanie, wyniki BM25 i dense, RRF, kontekst | Weave, span OpenTelemetry na wyszukiwaniu |
| E3 | Wybrane narzędzia, argumenty, wyniki, liczba kroków, retry | Weave, bez dodatkowego kodu |
| Rerank + query | Rangi przed i po rerankingu, przepisane zapytania | Weave, span OpenTelemetry |

Własnego kodu śladu nie piszemy.
