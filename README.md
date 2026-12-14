# Open-Target Multilingual Stance Detection Studio

A local-first, bilingual (**English / Farsi**) open-target stance detection application powered by **Ollama (`Qwen3.5-9B`)** and **Streamlit**, engineered to classify social media posts (**English, Persian, and other languages**) toward any user-defined **target entity** and **custom stance rubric** (`FAVOR`, `AGAINST`, `NEUTRAL`).

---

## Key Features

- **100% Local & Private Inference:** Runs open-weight LLMs locally through **Ollama** (`qwen3.5:9b`, `gemma3:12b`, etc.) on a laptop or server GPU — zero data leaves your machine.
- **One-Command Launch (`run.py` / `start_app.bat`):** Automatically detects or starts the local Ollama server, verifies installed models, and launches the Streamlit UI in one step.
- **Bilingual Enterprise UI (`app.py`):**
  - Instant switching between **English (LTR)** and **Farsi / فارسی (RTL with IranYekan font)**.
  - Built-in **Light / Dark theme switcher** with high-contrast styling.
  - **Batch Excel / CSV / Parquet Tagging:** Supports large files (up to **4 GB** via browser upload, or unlimited size directly from disk via streaming `openpyxl` reads), outputs clean **3-column** Excel/CSV exports (`ID`, `Tweet`, `Predicted_Stance`), and generates downloadable PNG distribution charts.
  - **Single Post Verification Tab:** Inspect per-post confidence, latency, and natural-language reasoning (in English or Farsi) before launching a full batch.
- **High-Throughput Optimizations:**
  - **7.13× Faster Batch Inference:** Disabling per-tweet reasoning in batch mode (`include_reason=False`, compact JSON output) reduced local GPU runtime by **86.0%** with **100% prediction agreement** in controlled A/B testing (`24.1s → 3.4s/post` on an RTX 3060 6 GB laptop GPU).
  - **Lossless Preprocessing & Deduplication:** Strips URLs, retweet headers, and invisible characters, skips empty/noise rows, runs the LLM once per unique normalized post, and maps predictions back to every original row.
  - **Cochran Statistical Random Sampling:** Built-in Cochran sample size calculator with Finite Population Correction (FPC) and per-stance confidence intervals (e.g., sampling `384` of `200,000` posts at 95% confidence / ±5% margin of error cuts compute by **99.8%**).

---

## Case Study: Jensen Huang (NVIDIA CEO) Leadership Crisis (Nov–Dec 2026)

To demonstrate the full end-to-end pipeline on a real-world corporate governance event, we collected **N = 919** timestamped English Hacker News posts and comments mentioning **Jensen Huang** across **November 5 – December 5, 2026** (via the official public Algolia HN API), visualized volume peaks around each milestone, and ran **Cochran-sampled stance detection** (`n = 272`, 95% confidence, ±5% margin of error — **70.4% compute reduction**) using `Qwen3.5-9B`.

> Full report, methodology, and tagged CSV: [`case_study/JENSEN_HUANG_REPORT.md`](case_study/JENSEN_HUANG_REPORT.md)

### 1. Timeline Volume & Event Peaks (`N = 919` posts)
![Public Discourse Timeline — Jensen Huang Crisis](case_study/figures/fig1_timeline_peaks.png)

- **Baseline (Nov 5–7):** 0–3 posts/day prior to news reports.
- **Affair & Board Probe Breaks (Nov 8–9):** Jumps to 25–26 posts/day.
- **Peak 1 — Resignation (Nov 12):** All-time peak of **134 posts/day** as Huang steps down and employee petitions emerge (88 posts on Nov 13).
- **Peak 2 — Surprise Board Reinstatement (Nov 23):** Second major surge of **102 posts/day** (74 posts on Nov 24) following his return after 11 days.
- **Peak 3 — Senate Committee Hearings (Dec 4):** Third spike of **39 posts/day** during Congressional testimony.

### 2. Overall Stance Distribution (`n = 272` Cochran Sample, 95% FPC CI)
![Overall Stance Distribution](case_study/figures/fig2_stance_distribution.png)

| Stance | Sample Count (`n = 272`) | Estimated Population Share (95% FPC CI) |
| :--- | :---: | :---: |
| **NEUTRAL** | 124 | **45.6% ± 5.0%** |
| **AGAINST** | 98 | **36.0% ± 4.8%** |
| **FAVOR** | 50 | **18.4% ± 3.9%** |

### 3. Stance Shift Across Crisis Phases
![Stance Evolution Across Crisis Phases](case_study/figures/fig3_stance_by_phase.png)

- Support (`FAVOR`) quadrupled from **5.6%** during initial scandal reports (Nov 5–10) to **20.6%** immediately after his resignation (Nov 11–15).
- **Reinstatement (Nov 23–26)** triggered peak polarization: neutral posts dropped from **50%** down to **29.8%**, while both **AGAINST (45.6%)** and **FAVOR (24.6%)** hit their highest levels of the entire month.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `run.py` | Unified one-command launcher that starts Ollama and Streamlit together |
| `start_app.bat` | One-click Windows launcher (runs `run.py`) |
| `app.py` | Bilingual (English / Farsi) Light/Dark Streamlit UI with Cochran sampling, 3-column exports, and PNG charts |
| `stance_engine.py` | Core modular stance engine (Ollama/OpenRouter, lossless deduplication, Cochran statistics, JSON parser) |
| `.streamlit/config.toml` | Streamlit server configuration (`maxUploadSize = 4096` MB) |
| `case_study/` | End-to-end Jensen Huang (Nov–Dec 2026) timeline & Cochran stance case study (script, CSVs, report, figures) |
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
