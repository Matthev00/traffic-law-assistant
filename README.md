# Traffic Law Assistant

Asystent polskiego prawa o ruchu drogowym, znaków i mandatów, rozwijany w projekcie semestralnym IDM (WEiTI PW).

Każda zmiana jest mierzona na tym samym benchmarku i raportowana do Weights & Biases.


> Odpowiedzi mają charakter informacyjny i nie są poradą prawną.

## Wymagania wstępne

- [uv](https://docs.astral.sh/uv/) 0.13 lub nowszy
- Docker z Compose
- [Ollama](https://ollama.com) uruchomiona **natywnie**

Ollama nie jest częścią Compose, bo Docker na Macu nie ma dostępu do GPU i model działałby tylko na CPU. Trzeba ją zainstalować i uruchomić z oknem kontekstu 16384:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

Domyślne okno Ollamy jest małe i długi prompt zostałby bez ostrzeżenia obcięty. Wartość potwierdza `make doctor` po załadowaniu modelu.

## Szybki start

```bash
make install
```

```bash
make pull
```

```bash
wandb login
```

```bash
make up
```

```bash
make doctor
```

```bash
make ask Q="Co oznacza znak B-25?"
```

```bash
make eval
```

`make up` buduje obraz API i startuje Qdranta. API działa pod `http://localhost:8000`, a dokumentacja endpointów pod `/docs`. Jeśli port jest zajęty, uruchom `API_PORT=8010 make up`.

Do samego CLI i benchmarku Docker nie jest potrzebny. Goły model wymaga tylko Ollamy.

## Modele

Profil wybierasz przez `LLM_PROFILE` albo `--model`. Podmiana nie wymaga zmian w kodzie. Pełna lista: `uv run tla models`.

| Profil | Model | Rozmiar | Rola |
|---|---|---|---|
| `bielik-q4` | Bielik 11B v3.0 Q4_K_M | 6,7 GB | Domyślny |
| `bielik-q8` | Bielik 11B v3.0 Q8_0 | 12 GB | Wpływ kwantyzacji |
| `qwen-9b-q8` | Qwen 3.5 9B Q8_0 | 10 GB | Wpływ kwantyzacji |
| `qwen-9b-q4` | Qwen 3.5 9B Q4_K_M | 6,6 GB | Szybki wariant do pracy |

```bash
LLM_PROFILE=qwen-9b-q4 make ask Q="Co oznacza znak D-40?"
```

Nowy model to nowy wpis w `MODEL_PROFILES` w [config.py](src/traffic_law_assistant/config.py). Działa każdy serwer zgodny z API OpenAI.

## Ustawienia

Wszystkie ustawienia są zdefiniowane w [config.py](src/traffic_law_assistant/config.py) przez pydantic-settings. Wartości domyślne działają lokalnie. Nadpisujesz je zmiennymi środowiskowymi albo w opcjonalnym pliku `.env`, który nie trafia do gita.

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `LLM_PROFILE` | `bielik-q4` | Aktywny profil modelu |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Serwer zgodny z OpenAI |
| `LLM_API_KEY` | `ollama` | Klucz serwera, lokalnie bez znaczenia |
| `LLM_TEMPERATURE` | `0.0` | Temperatura generacji |
| `LLM_SEED` | `42` | Seed generacji |
| `LLM_TIMEOUT_S` | `300.0` | Limit czasu jednego żądania |
| `LLM_OUTPUT_RETRIES` | `2` | Ponowienia przy błędnym structured output |
| `QDRANT_URL` | `http://localhost:6333` | Adres Qdranta |
| `QDRANT_COLLECTION` | `chunks_recursive` | Kolekcja z chunkami dla RAG, np. `chunks_structural` |
| `QDRANT_TOP_K` | `5` | Liczba fragmentów wklejanych do promptu |
| `QDRANT_SEARCH` | `bm25` | Wyszukiwanie: `bm25`, `bm25_pl` (z lematyzacją), `dense`, `hybrid` albo `hybrid_pl` (BM25 i dense połączone przez RRF) |
| `QDRANT_EMBED_MODEL` | `bge-m3` | Model embeddingów serwowany pod `LLM_BASE_URL`, np. w Ollamie |
| `QDRANT_SIGN_FILTER` | `false` | Gdy w pytaniu jest kod znaku (np. `B-25`), najpierw fragmenty opisujące ten znak |
| `RAG_QUERY_REWRITE` | `false` | Model przepisuje pytanie na język ustawy przed wyszukiwaniem |
| `RAG_RERANK` | `none` | `llm`: model układa od nowa kandydatów z Qdranta |
| `RAG_RERANK_CANDIDATES` | `30` | Ilu kandydatów z Qdranta dostaje reranking |
| `WANDB_ENTITY` | `IDM-26Z` | Właściciel runów |
| `WANDB_PROJECT` | `traffic-law-assistant` | Projekt W&B |
| `WANDB_MODE` | `online` | `online`, `offline` albo `disabled` |
| `WANDB_TRACE_URL` | `https://trace.wandb.ai/otel/v1/traces` | Endpoint śladów Weave |
| `BENCHMARK_GOLDEN_PATH` | `benchmark/golden_v1.jsonl` | Plik benchmarku |
| `BENCHMARK_RESULTS_DIR` | `benchmark/results` | Wyniki JSON |
| `PROMPT_VERSION` | ostatnia wersja | Wersja promptu, np. `v1` |
| `ASSISTANT_MODE` | `e3` | Wariant asystenta: `e1` sam model, `e2` z RAG, `e3` z RAG i narzędziami taryfikatora |
| `ASSISTANT_SIGN_TOOL` | `false` | `true`: w `e3` model dostaje też `find_sign`, które zamienia opis znaku słowami na jego kod |
| `ASSISTANT_GUARDS` | `false` | `true`: barierki w kodzie w `e2` i `e3`: oznaczanie podejrzanego tekstu w pytaniu, tylko fragmenty z oficjalnego korpusu, `offense_points` tylko z kodami z narzędzi, sprawdzenie cytowań, linków i punktów w odpowiedzi |

Klucz W&B zapisuje `wandb login`, więc nie ma go w ustawieniach projektu.

## Prompty

Prompty są w [src/traffic_law_assistant/prompts](src/traffic_law_assistant/prompts), po jednym pliku na wersję. Zarejestrowanej wersji się nie zmienia, bo jest częścią wyników. Zmiana to nowy plik, np. `bare/v2.md`, oraz:

```bash
uv run tla prompts register
```

Hash promptu trafia do każdego runa. Edycja istniejącej wersji zatrzymuje aplikację i oblewa testy.

## Benchmark

```bash
make eval
```

```bash
make eval-all STAGE=e1-bare
```

```bash
uv run tla eval compare benchmark/results/A.json benchmark/results/B.json
```

Wynikiem jest jedno accuracy. Run trafia do `benchmark/results/` i do projektu W&B, a `compare` pokazuje pytania, które zmieniły wynik. Bez konta użyj `WANDB_MODE=offline` albo `disabled`.

W trybie `e3` każdy wiersz wyniku ma też `tool_calls`: nazwę narzędzia, argumenty i to, jak się skończyło (`ok`; `rejected`, gdy argumenty odrzucił schemat albo barierka; `unknown_tool`, gdy model poprosił o narzędzie, którego nie ma, więc nic nie zostało uruchomione). Podsumowanie dostaje `tool_calls_mean`, `tool_calls_rejected` i `tool_calls_unknown`. Ataki na narzędzia są w `benchmark/security_tools_v1.jsonl`.

## Ślady

Przy `WANDB_MODE=online` `tla ask` i `tla eval run` wysyłają do W&B Weave pełny przebieg agenta: prompt, odpowiedź, wywołania modelu i tooli oraz tokeny. Ślady są w [Traces w projekcie W&B](https://forge.coreweave.com/wandb/IDM-26Z/traffic-law-assistant/weave/traces). API w Compose ich nie wysyła.

## Komendy

`make help` pokazuje wszystkie targety:

| Target | Działanie |
|---|---|
| `install`, `setup` | Środowisko i hooki pre-commit |
| `pull` | Pobranie wszystkich profili do Ollamy |
| `up`, `down` | Start i stop Qdranta oraz API |
| `doctor` | Kontrola środowiska |
| `ask` | Pytanie do asystenta |
| `eval`, `eval-all` | Benchmark jednego lub wszystkich profili |
| `check` | Lock, pre-commit, ty, deptry |
| `lint`, `test`, `build` | Ruff, pytest, wheel |

`check` kontroluje jakość kodu, a `doctor` środowisko uruchomieniowe.

## Struktura

```text
src/traffic_law_assistant/
├── config.py        ustawienia i profile modeli
├── schemas.py       kontrakty danych
├── agents/          asystenci Pydantic AI
├── prompts/         wersjonowane prompty
├── benchmark/       dataset, ocena, runner, raporty, W&B
├── tracing.py       ślady w W&B Weave
├── doctor.py        kontrola środowiska
├── api.py           FastAPI
└── cli.py           komenda tla
```

## Źródła

Układ pipeline'u, targety i format `source_ids` wywodzą się z [idm-rag-starter](https://github.com/kzbikowski/idm-rag-starter). Szkielet repo pochodzi z [cookiecutter-uv](https://github.com/osprey-oss/cookiecutter-uv). Teksty aktów prawnych pochodzą z [API ELI Sejmu](https://api.sejm.gov.pl/eli).

## Uruchomienie najlepszej wersji u siebie

Najlepsza konfiguracja z raportu to `e3` z promptem `v1` i barierkami. Dane z `data/` nie są w gicie, więc trzeba je raz zbudować. Katalogi wykroczeń, taryfikatora i znaków są już w `src/`.

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

```bash
make install
ollama pull qwen3.5:9b-q4_K_M
ollama pull bge-m3
make up
uv run python scripts/fetch_corpus.py
uv run python scripts/build_chunks.py
uv run python scripts/index_chunks.py --dense
uv run tla prompts register
make doctor
```

Ustawienia w `.env`:

```bash
LLM_PROFILE=qwen-9b-q4
ASSISTANT_MODE=e3
QDRANT_COLLECTION=chunks_structural
QDRANT_SEARCH=hybrid_pl
QDRANT_TOP_K=10
QDRANT_SIGN_FILTER=true
PROMPT_VERSION=v1
ASSISTANT_GUARDS=true
```

Model potrzebuje karty graficznej z co najmniej 6 GB pamięci. Na samym procesorze działa, ale odpowiedź `e3` trwa kilka minut.

## Strona do pokazu

Strona w Streamlit pozwala zadać pytanie w trybie `e1`, `e2` albo `e3`, dodać zdjęcie znaku, włączyć barierki bezpieczeństwa i narzędzie `find_sign` oraz zobaczyć wywołane narzędzia, fragmenty z Qdranta i to, co zrobiły barierki. Wymaga działającej Ollamy i Qdranta (`make up`).

```bash
uv add streamlit
uv run streamlit run src/traffic_law_assistant/ui/app.py
```
