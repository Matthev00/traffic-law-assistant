# AGENTS.md

Kontekst dla agentów kodujących. Instrukcja dla ludzi jest w `README.md`.

## Projekt

Asystent polskiego prawa drogowego. Ocena projektu opiera się na pomiarze przed/po, więc każda zmiana musi dać się zmierzyć na benchmarku. Etapy: `docs/ROADMAP.md`. Projekt RAG: `docs/RAG_DESIGN.md`.

## Styl kodu

- Bez komentarzy w kodzie. Krótkie docstringi tam, gdzie pomagają człowiekowi.
- Importy tylko na górze pliku. Pilnuje tego ruff (`PLC0415`).
- Cały kod po angielsku: identyfikatory, docstringi, komunikaty CLI, logi i błędy, opisy tooli oraz pól structured output. Po polsku tylko treść promptów i pytania benchmarku.
- Małe moduły o jednej odpowiedzialności, jawne typy, bez zakomentowanego kodu.

## Reguły

- LLM i toole tylko przez Pydantic AI. Toole to funkcje `@agent.tool` z typowanymi argumentami, a nie definicje w YAML. Bez bezpośrednich wywołań SDK `openai`.
- Ustawienia tylko w `config.py`. Nowe pole wymaga wiersza w tabeli w README, bo sprawdza to test. Nie ma `.env.example`.
- Modele tylko jako profile w `MODEL_PROFILES`. Bez nazw modeli w innych plikach.
- Prompty są niezmienne. Zmiana to nowy plik `vN.md` i `uv run tla prompts register`.
- Nowy wariant systemu implementuje protokół `Assistant` z `agents/base.py`. Runnera nie trzeba zmieniać.
- Ślad agenta zbiera W&B Weave przez instrumentację Pydantic AI (`tracing.py`). Nie piszemy własnego kodu do śledzenia.
- Testy nie mogą wymagać sieci, Ollamy, Qdranta ani W&B.
- Ollama nie wchodzi do Compose, bo Docker na Macu nie ma GPU.

## Benchmark

- Nie zmieniaj `benchmark/golden_v1.jsonl` po zamrożeniu. Nowa wersja to `golden_v2.jsonl`, a wtedy wszystkie warianty są przeliczane od nowa.
- Każdy fakt w pytaniu musi mieć potwierdzenie w akcie prawnym, a przepis musi obowiązywać po nowelizacjach.
- `source_ids` wskazują miejsca w dokumentach, a nie chunki.
- Wynikiem jest jedno accuracy. Nie przypisujemy pytań do kategorii ani do funkcji, która ma je poprawić.
- Jedna zmiana naraz. Po zmianie: `make eval` i `tla eval compare`.

## Przed zakończeniem pracy

```bash
make check
```

```bash
make test
```
