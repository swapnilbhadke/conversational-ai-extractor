# Conversational AI Data Extractor

A local, privacy-friendly Python application that accepts natural conversational input via **text** or **voice (audio upload)**, extracts structured student details using a local LLM (**Ollama + `qwen3:4b`**), validates and standardizes the data with **Pydantic**, and safely stores records in **CSV** with duplicate detection and update confirmation.

---

## Problem Statement

People often share personal and academic details in unstructured, conversational sentences or voice notes. Manually parsing this information, standardizing variations (such as `"btech"` vs `"B.Tech"` or `"third year"` vs `3`), preventing accidental duplicate entries, and storing clean records is slow and error-prone.

## Main Objectives

- Accept natural multi-line text or uploaded audio recordings (`.m4a`, `.wav`, `.mp3`).
- Transcribe spoken input locally without external cloud APIs.
- Extract only explicitly mentioned student fields without hallucinating missing details.
- Validate schemas and normalize names, degrees, departments, academic years, and hobbies.
- Store standardized records safely in CSV with unique IDs, timestamps, duplicate checks, and explicit update confirmation.

---

## Features

- **Dual Input Modes**:
  - **Text Input**: Multi-line natural text entry (does not load the Whisper model).
  - **Voice Input**: Audio file upload (`.m4a`, `.wav`, `.mp3`) with lazy-loaded `faster-whisper` transcription and a transcription preview before extraction.
- **Local AI Extraction**: Uses Ollama (`qwen3:4b`) with structured JSON output and strict anti-hallucination rules (`null` for missing fields).
- **Validation & Normalization**:
  - Pydantic `StudentInfo` validation (`academic_year` constrained to integers `1`–`4`).
  - Consistent cleaning of names, degree aliases (`btech` -> `B.Tech`), department aliases (`CSE DS` -> `CSE Data Science`), year strings (`third year` -> `3`), and deduplicated hobbies lists.
  - Preserves college names without forcing arbitrary defaults.
- **Safe CSV Storage**:
  - Generates UUID `student_id` and UTC `created_at` / `updated_at` timestamps.
  - Handles missing or empty CSV files and migrates legacy schemas cleanly.
  - Detects duplicate or matching records, displays field-level changes, and requires explicit confirmation before updating.
- **Beginner-Friendly UI**: Clean Streamlit interface with live Ollama status check, extraction/standardization previews, update confirmation controls, and CSV records table.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.12 |
| User Interface | Streamlit |
| Local LLM | Ollama (`qwen3:4b`) |
| Speech-to-Text | `faster-whisper` + PyAV (`av`) |
| Data Validation | Pydantic |
| Data Processing & Storage | Pandas & CSV |
| HTTP Client | `httpx` |

---

## Project Architecture

```text
Text Input ──────────────────────────────┐
                                         ▼
Audio Upload (.m4a/.wav/.mp3) ─► voice_input.py (faster-whisper) ─► Transcription Preview
                                                                         │
                                                                         ▼
                                                         ai_extractor.py (Ollama qwen3:4b)
                                                                         │
                                                                         ▼
                                                         data_validator.py (Pydantic StudentInfo)
                                                                         │
                                                                         ▼
                                                         normalizer.py (Standardization)
                                                                         │
                                                                         ▼
                                                         csv_storage.py (Duplicate Check & Safe CSV Save)
```

---

## Folder Structure

```text
conversational-ai-extractor/
├── app.py                  # Streamlit web interface
├── ai_extractor.py         # Ollama connection check, LLM extraction, and CLI workflow
├── voice_input.py          # Audio validation and lazy faster-whisper transcription
├── data_validator.py       # Pydantic StudentInfo validation model
├── normalizer.py           # Field cleaning and alias normalization
├── csv_storage.py          # Schema migration, duplicate detection, and safe CSV persistence
├── test_app.py             # Comprehensive unit & integration test suite (13 scenarios)
├── test_normalizer.py      # Quick normalizer verification script
├── test_storage.py         # Quick CSV migration & preview script
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv, caches, temp files, and private CSV data
├── README.md               # Project documentation
└── data/                   # Local CSV storage folder (ignored in git)
```

---

## Setup Instructions (Windows)

### 1. Install Ollama and Download `qwen3:4b`

1. Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).
2. Open PowerShell or Command Prompt and pull the model:
   ```powershell
   ollama pull qwen3:4b
   ```
3. Verify Ollama is running on `http://localhost:11434`:
   ```powershell
   ollama list
   ```
   *(If the Ollama desktop app is not running, start it or run `ollama serve` in a terminal.)*

### 2. Create and Activate the Virtual Environment

From the project root (`conversational-ai-extractor`):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script activation, you can run commands directly with `.\venv\Scripts\python.exe`.)*

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## How to Run the Project

### Option A: Streamlit Web App (Recommended)

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

### Option B: Command-Line Interface (CLI)

```powershell
.\venv\Scripts\python.exe ai_extractor.py
```

### Run Automated Tests

```powershell
.\venv\Scripts\python.exe -m unittest test_app.py -v
```

---

## Example Input and Output

**Input:**
> "My name is Swapnil. I study at Pallotti College, pursuing B.Tech in CSE Data Science. I'm in third year and I enjoy playing football."

**Extracted & Standardized Output:**
- **Name:** `Swapnil`
- **College:** `Pallotti College`
- **Degree:** `B.Tech`
- **Department:** `CSE Data Science`
- **Academic Year:** `3`
- **Hobbies:** `["Playing Football"]`

**Standardized CSV Columns:**
`student_id`, `name`, `college`, `degree`, `department`, `academic_year`, `hobbies`, `created_at`, `updated_at`

---

## Limitations

- **Duplicate Matching Strategy**: Records are matched primarily by `name` and `college` (case-insensitive). Small spelling typos in a college name (e.g., `"Pallotti"` vs `"palloti"`) will be treated as separate records unless normalized or reviewed manually.
- **Local Hardware Speed**: Running `qwen3:4b` and `faster-whisper` (`base` on CPU) depends on available RAM/VRAM and CPU speed; the first run takes longer while models load into memory.
- **Speech Recognition Accent/Proper Nouns**: Whisper may occasionally misspell uncommon proper nouns or acronyms (e.g., college names); users can review the transcription preview before extracting.

## Future Improvements

- Add fuzzy matching (e.g., RapidFuzz) to warn about near-duplicate college or student names.
- Allow editing extracted fields directly in the UI before saving to CSV.
- Support exporting filtered student records or backing up CSV snapshots from the UI.
- Add optional SQLite storage backend alongside CSV export.
