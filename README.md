# Open-Target Multilingual Stance Detection

A local-first, bilingual (**English / Farsi**) stance detection system for analyzing social media posts (**Arabic, English, Persian, and Hebrew**) toward any user-specified **target entity** and **custom stance rubric** (`FAVOR` / `همسو`, `AGAINST` / `غیرهمسو`, `NEUTRAL` / `خنثی یا میانه`).

---

## Key Features

- **Open-Target & Rubric-Driven:** Dynamically specify any target entity (e.g., *Donald Trump*, *Israel*, policies, organizations) and customize stance definitions in the sidebar.
- **100% Local & Private Execution:** Powered by **Ollama** (`qwen3.5:9b`, `gemma3:12b`, etc.) on local laptop or company server GPUs — zero data leaves your machine.
- **Bilingual Enterprise UI (`app.py`):** Instant switching between **English (LTR)** and **Farsi / فارسی (RTL)** with two focused workflows:
  1. **Batch Excel Tagging:** Upload large `.xlsx`, `.csv`, or `.parquet` files (up to **4 GB** via browser via `.streamlit/config.toml`, or unlimited size directly from disk path), apply lossless preprocessing & deduplication to skip redundant LLM calls, track live elapsed time & ETA, download clean **3-column** Excel/CSV results (`ID`, `Tweet`, `Predicted_Stance`), and export simple **PNG distribution plots** (bar chart & donut share chart).
  2. **Single Tweet Test:** Verify stance definitions on individual tweets with full model reasoning in English or Farsi.
- **Robust Preprocessing & Emoji Semantics:** Handles Arabic orthographic normalization (`clean_and_preprocess.py`), emoji semantic gloss injection, corrupt characters, and smart head+tail trimming for long multi-paragraph threads.

---

## Empirical Model Benchmarks

Evaluated across a stratified dual-target benchmark (**60 Arabic tweets: 30 Israel + 30 Donald Trump**) against Jev reference labels (`openrouter_model_benchmark.csv`):

| Model | Overall Accuracy | Macro-F1 | Israel Acc. | Trump Acc. | Notes |
|:---|:---:|:---:|:---:|:---:|:---|
| **`Qwen3.5-9B` (Native Arabic)** | **96.67%** | **96.39%** | **93.33%** | **100.00%** | Best accuracy/speed; fits 6–8 GB GPU (Q4) |
| `Qwen3-32B` (Native Arabic) | 96.67% | 96.39% | 93.33% | 100.00% | Requires 24 GB server GPU (Q4) |
| `Qwen3.5-9B` (Translate$\rightarrow$EN) | 95.00% | 94.59% | 93.33% | 96.67% | 4.3x slower and lower accuracy than native |
| `Gemma-3-12B-IT` (Native) | 93.33% | 92.58% | 90.00% | 96.67% | Strong 12B local alternative |
| `Llama-3.1-8B-Instruct` | 86.67% | 84.15% | 80.00% | 93.33% | Lightweight 8B laptop option |
| `MARBERT + CLASP-Ar` (Zero-Shot) | 48.29% | 36.95% | 48.29% *(n=586)* | — | Out-of-domain Arabic encoder baseline |

---

## Repository Structure

| Path | Description |
|:---|:---|
| `app.py` | Bilingual (English / Farsi) Streamlit application for Batch Excel Tagging & Single Tweet Testing |
| `stance_engine.py` | Core modular stance detection engine (Ollama & OpenRouter support, sanitization, JSON parser, metrics) |
| `clean_and_preprocess.py` | High-throughput Arabic normalization & two-tier emoji semantics preprocessing pipeline |
| `marbert_stance_pipeline.py` | Arabic encoder baseline (`UBC-NLP/MARBERTv2`, `arabic-MARBERT-sentiment`, `CLASP-Ar`) |
| `openrouter_model_benchmark.csv` | Stratified dual-target benchmark results across open-weight multilingual LLMs |
| `run.py` | Unified one-command launcher that starts Ollama and Streamlit together |
| `start_app.bat` | One-click Windows launcher (runs `run.py` to start Ollama + Streamlit together) |
| `.streamlit/config.toml` | Streamlit server configuration (`maxUploadSize = 4096` MB) |
| `requirements.txt` | Python dependencies |

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Everything with One Command (Ollama + Streamlit)
```bash
python run.py
```
Or on Windows, simply double-click **`start_app.bat`** (or run `.\start_app.bat`).

This single command automatically:
1. Detects if local Ollama is already running — and starts `ollama serve` if not.
2. Checks available local models (and pulls `qwen3.5:9b` automatically if none are installed).
3. Launches the Streamlit app at `http://localhost:8501` with 4 GB upload support.
