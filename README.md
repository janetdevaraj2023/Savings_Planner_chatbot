<<<<<<< HEAD
# Group 15 Savings Goal Planner

A conversational savings planner for BITS Pilani WILP. It uses Rasa for dialogue, Streamlit for the chat interface, and retrieval over three financial education PDFs and a curated SEBI guide.

**Course** Conversational AI (`S1-26_AIMLCZG521`)

**Assessment** Assignment 1, Phase I core implementation

This first commit contains the folder layout, dependencies, and local Streamlit configuration. The Windows and macOS launch instructions below apply once the full implementation is present. The complete-source ZIP includes a trained model and a generated PDF index.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/member1_input_processing/` | Email format and domain check, sensitive-input handling, amount and currency extraction, and date parsing. |
| `src/member2_classifier/` | Intent classification and routing for menu commands, savings calculations, and financial guidance. |
| `src/member3_dialogue_engine/` | Dialogue state, savings calculations, and helpers for Rasa forms. |
| `src/member4_rag/` | PDF ingestion, document retrieval, and the integration used by Streamlit and the CLI. |
| `actions/` | Custom Rasa actions for form validation, calculation, status, reset, and PDF answers. |
| `data/` and `data/docs/` | Rasa training examples, rules, stories, and the financial education sources. |
| `models/` | Locally trained or supplied Rasa model archives. |
| `tests/` | Scenario, Rasa integration, UI, and retrieval checks. |
| `.streamlit/` | Settings for the local Streamlit interface. |

Git tracks files. The `.gitkeep` placeholders preserve the empty folders in the initial commit.

## Push the initial structure

Extract the scaffold so the outer folder is `Group15_Savings_Goal_Planner`. Open a terminal in that folder, then create an empty remote repository and substitute its URL below.

```powershell
git init -b main
git add -- .
git diff --cached --name-only
git commit -m "Add initial project structure"
git remote add origin "https://github.com/YOUR-USERNAME/YOUR-REPO.git"
git push -u origin main
```

Before committing, confirm the staged list contains the README, requirements, Git ignore rules, Streamlit settings, and folder placeholders.

### Team workflow when adding the implementation

Create feature branches for `feat/member1-input-security`, `feat/member2-classifier-router`, `feat/member3-dialogue-engine`, and `feat/member4-rag-ui-tests`. Open pull requests into `main` so each member's contribution is visible. Tag the reviewed Phase I submission when it is ready.

```bash
git tag -a assignment-1 -m "Phase I submission - Group 15"
git push origin assignment-1
```

## Run the full project on Windows

Use **64-bit Python 3.10**. Open PowerShell in the full source folder that contains `app.py`, `requirements.txt`, and `endpoints.yml`. Keeping `sgp-venv` directly under your Windows user profile gives TensorFlow a short installation path. [Windows path limits](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation)

### Install once

The complete-source archive includes `setup-windows.ps1`. Run it from the project folder to create the environment, install dependencies, and verify Rasa.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup-windows.ps1
```

For manual setup, create the same environment. Use the full path to your Python 3.10 executable in place of `py -3.10` if the launcher cannot find it.

```powershell
$venv = Join-Path $env:USERPROFILE 'sgp-venv'
py -3.10 -m venv $venv
& "$venv\Scripts\python.exe" --version
& "$venv\Scripts\python.exe" -m pip install "setuptools==70.3.0"
```

Wait for the separate setuptools installation to finish before running the next block. This version is needed when pip builds some older Rasa dependencies. [Setuptools compatibility issue](https://github.com/pypa/setuptools/issues/4501)

```powershell
& "$venv\Scripts\python.exe" -m pip --log "$venv\pip-install.log" install -r .\requirements.txt
& "$venv\Scripts\python.exe" -m pip check
& "$venv\Scripts\rasa.exe" --version
```

The last command should report Rasa 3.6.4.

### Launch from three PowerShell windows

Open each window in the full project folder. Keep the first two servers running while using Streamlit. The supplied `endpoints.yml` uses action port `5055`.

**Window 1 · Rasa action server**

```powershell
$env:SANIC_HOST = '127.0.0.1'
& "$env:USERPROFILE\sgp-venv\Scripts\rasa.exe" run actions --port 5055
```

**Window 2 · Rasa server**

```powershell
& "$env:USERPROFILE\sgp-venv\Scripts\rasa.exe" run --interface 127.0.0.1 --port 5005 --enable-api --credentials .\credentials.yml --endpoints .\endpoints.yml --model .\models\20261205-191341-afraid-appreciation.tar.gz
```

**Window 3 · Streamlit**

```powershell
& "$env:USERPROFILE\sgp-venv\Scripts\python.exe" -m streamlit run .\app.py --server.address 127.0.0.1 --server.port 8501
```

## Run the full project on macOS

Use macOS 12 or later and Python 3.10. These commands use dependencies available for Intel and Apple Silicon. The project was verified on Windows. [Rasa’s macOS compatibility notes](https://github.com/rasahq/rasa/blob/3.6.x/docs/docs/installation/environment-set-up.mdx)

From the project folder, create and activate a local environment.

```bash
python3.10 -m venv sgp-venv
source sgp-venv/bin/activate
python -m pip install "setuptools==70.3.0" wheel
python -m pip install -r requirements.txt
python -m pip check
rasa --version
```

Open three terminals in the project folder and run `source sgp-venv/bin/activate` in each. Run one command per terminal, in order.

```bash
# Terminal 1
SANIC_HOST=127.0.0.1 rasa run actions --port 5055

# Terminal 2
rasa run --interface 127.0.0.1 --port 5005 --enable-api --credentials credentials.yml --endpoints endpoints.yml --model models/20261205-191341-afraid-appreciation.tar.gz

# Terminal 3
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

## Try the planner

Open [the planner on port 8501](http://127.0.0.1:8501) and sign in with a `@bits-pilani.ac.in` email. The classroom login checks the format and domain. The app masks sensitive identifiers, blocks banking-document disclosures, and assigns each chat a separate Rasa tracker.

- Type **Start a savings goal** and answer the prompts with **120000 INR**, **20000 INR**, and a future deadline such as **December 2030**.
- In a fresh chat, ask **How does inflation affect my savings goal?** to try a question from the Rasa training set that goes through PDF retrieval.

## CLI, tests, and rebuilding

Keep the two Rasa servers running for the CLI. Run the following commands individually from the full project folder. The supplied model and index are ready for the first launch.

**Windows**

```powershell
& "$env:USERPROFILE\sgp-venv\Scripts\python.exe" .\cli.py
& "$env:USERPROFILE\sgp-venv\Scripts\python.exe" -m pytest -q
& "$env:USERPROFILE\sgp-venv\Scripts\python.exe" -m src.member4_rag.ingest
& "$env:USERPROFILE\sgp-venv\Scripts\rasa.exe" data validate
& "$env:USERPROFILE\sgp-venv\Scripts\rasa.exe" train
```

**macOS**

```bash
source sgp-venv/bin/activate
python cli.py
python -m pytest -q
python -m src.member4_rag.ingest
rasa data validate
rasa train
```

Rebuild `data/rag_knowledge_base.json` after changing the PDFs. After retraining, restart the main Rasa server with `--model models` to select the newest model archive.

## Troubleshooting

- **TensorFlow fails with a long Windows path.** Check that the failing path begins under `%USERPROFILE%\sgp-venv`. Install into that short location using the commands above.
- **`canonicalize_version` fails for `randomname` or `mattermostwrapper`.** Install `setuptools==70.3.0` separately and retry the requirements command.
- **Windows reports `Errno 10048` on port 5055 or 5005.** Check for a matching server before starting another. On Windows, these commands show available actions and the loaded model.

```powershell
(Invoke-RestMethod 'http://127.0.0.1:5055/actions').name
Invoke-RestMethod 'http://127.0.0.1:5005/status' | Select-Object model_file, model_id
```

Reuse the running servers if they belong to this planner. To use action port `5056` instead, start the action server with `--port 5056` and set `action_endpoint.url` in `endpoints.yml` to `http://127.0.0.1:5056/webhook` before starting Rasa. The Streamlit and CLI clients expect the main Rasa server at `127.0.0.1:5005`.

- **Rasa falls back on a natural-language question.** Try the inflation example above in a fresh chat. Rasa classifies the intent before routing a question to the PDFs. Compare an unrecognized phrasing with `/model/parse` in PowerShell.

```powershell
$body = @{text = 'Paste the message here'} | ConvertTo-Json
(Invoke-RestMethod 'http://127.0.0.1:5005/model/parse' -Method Post -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec 180).intent
```

## References from the project notes

- [SEBI Investor Financial Goal Planner](https://investor.sebi.gov.in/calculators/financial_goal_planner.html)
- [GeeksforGeeks Python chatbot with Google API](https://www.geeksforgeeks.org/python/simple-chatbot-application-using-python-googleapikey/)
- [GeeksforGeeks ChatterBot example](https://www.geeksforgeeks.org/python/chat-bot-in-python-using-chatterbot-module/)
- [Machine Learning Mastery chatbot primer](https://machinelearningmastery.com/building-your-first-chatbot/)
- [Expense Tracker Chatbot reference repository](https://github.com/Pallavi-Sinha-12/Expense-Tracker-Chatbot)
=======
# Savings_Planner_chatbot
SaveWise is a conversational savings planner with session memory, EMI-aware recalculations, and optional local RAG for explanations with sources.
This project is being developed by: 
>>>>>>> 7d7fbedeea21281e0035266fd496964ef802370f
