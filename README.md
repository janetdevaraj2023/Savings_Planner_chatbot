# Savings Goal Planner — Conversational AI (Phase I, Group #15)

Course: **Conversational AI (`S1-26_AIMLCZG521`)** — BITS Pilani WILP  
Assessment: **Assignment 1 (Phase I — Core Implementation)**

## 4-Member Module Split

| Member | Owned Files | Technical Responsibilities |
| :--- | :--- | :--- |
| **Input Security ** | `src//auth_security.py`<br>`src//preprocessor.py` | `@bits-pilani.ac.in` authorization, PII redaction (account/PAN/IFSC), bank-statement/credential blocking, spell cleanup, currency tagging, and ambiguous date detection |
| **Classifier ** | `src//classifier.py` | Intent classifier & router that blocks irrelevant/off-topic/gibberish chat (3-strike counter) and routes to `MENU`, `GOAL_MATH`, or `RAG` |
| **Dialogue & Memory ** | `src//gemini_dialogue.py`<br>`src//memory_store.py`<br>`src//calculator.py` | Google Gemini API (`google-genai`, `gemini-2.5-flash`) dialogue manager with deterministic fallback, short-term sliding-window memory (`deque`), long-term SQLite memory (`savings_memory.db`), and deterministic savings math engine |
| **RAG ** | `src//retriever.py`, `ingest.py`, `pipeline.py`<br>`data/investment_guide_kb.json`<br>`app.py`, `cli.py`, `tests/test_all.py` | Investment-guide RAG (SEBI/RBI + multi-PDF ingestion), end-to-end pipeline, Streamlit & CLI interfaces, and 10 automated tests |

## Quick Start (Windows / BITS Prayogshala)

```bash
# 1. Create and activate a virtual environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure Gemini API key (optional — works offline in fallback mode too)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 4. (Optional) Add your own SEBI/RBI PDFs to data/docs/ and index them:
python -m src.rag.ingest

# 5. Run automated tests (all 10 tests)
python -m unittest discover -s tests -v
# or: pytest -v

# 6. Run the Streamlit web app or CLI
streamlit run app.py
# or: python cli.py
```

## GitHub Tagging for Submission
```bash
git tag -a assignment-1 -m "Phase I submission - Group 15"
git push origin assignment-1
```


See https://spacy.io/usage/models for more information about available models.
Semantic security model unavailable. Deterministic security checks will remain active. Reason: name 'torch' is not defined
ChatterBot fallback unavailable: Setup error:
The Spacy model for "English" language is missing.
Please install the model using the command:

python -m spacy download en_core_web_sm
