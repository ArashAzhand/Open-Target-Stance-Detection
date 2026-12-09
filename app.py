"""
Bilingual (English / Farsi) Local Stance Detection Application.

Run locally with:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import io
import os
import time
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
import pandas as pd
import streamlit as st

from stance_engine import (
    CLASSES,
    STANCE_TO_PERSIAN,
    StanceConfig,
    StanceDetector,
    list_local_ollama_models,
    prepare_batch_plan,
)

st.set_page_config(
    page_title="Stance Detection Studio",
    layout="wide",
)

# ------------------------------------------------------------------
# Bilingual UI Strings (English & Farsi)
# ------------------------------------------------------------------
TRANSLATIONS = {
    "en": {
        "app_title": "Stance Detection Studio",
        "app_subtitle": "Local Model: `{model}`  |  Target: **{target}**  |  Automatic Language Detection",
        "sidebar_lang": "Interface Language / زبان برنامه",
        "sidebar_settings": "Configuration",
        "ollama_url": "Local Model Server URL",
        "local_model": "Local Model",
        "custom_tag_opt": "(Custom tag)",
        "custom_tag_label": "Custom Model Tag",
        "ollama_offline": "Local Ollama server not detected at localhost:11434. Start it with `ollama serve`.",
        "target_section": "Target & Stance Definitions",
        "target_label": "Target Entity",
        "target_help": "Enter any person, country, organization, or topic (e.g., Donald Trump, Israel).",
        "preset_label": "Definition Template",
        "favor_label": "FAVOR Definition",
        "against_label": "AGAINST Definition",
        "neutral_label": "NEUTRAL Definition",
        "extra_label": "Additional Rules (Optional)",
        "extra_ph": "e.g., Treat posts calling military forces 'occupation forces' as AGAINST.",
        "tab_batch": "Batch Excel Tagging",
        "tab_single": "Single Tweet Test",
        "batch_header": "Upload Dataset & Tag Automatically",
        "batch_hint": (
            "Upload any size Excel (.xlsx), CSV, or Parquet file (up to 4 GB via browser, or any size from disk path). "
            "Automatic preprocessing removes URLs/noise and deduplicates repeated tweets to speed up tagging, "
            "outputting only ID, Tweet, and Predicted_Stance."
        ),
        "uploader_label": "Upload Excel (.xlsx), CSV, or Parquet file (up to 4 GB)",
        "local_path_exp": "Have a very large file on disk? Load directly by file path (unlimited size)",
        "local_path_label": "Full local file path (.xlsx, .csv, or .parquet)",
        "local_path_ph": r"e.g., C:\Users\name\data\tweets_large.xlsx",
        "local_path_btn": "Load File from Path",
        "local_path_err": "File not found or unreadable: {err}",
        "loading_spinner": "Reading file (memory-optimized streaming mode)...",
        "loaded_msg": "Loaded **{name}** — `{rows:,}` rows detected.",
        "preview_expander": "Preview Uploaded Data (first 5 rows)",
        "text_col_label": "Tweet Text Column",
        "id_col_label": "Tweet ID Column",
        "auto_id_opt": "(Auto-generate 1..N)",
        "limit_toggle": "Tag only a subset of rows (for quick testing)",
        "n_rows_label": "Number of rows to tag",
        "sample_mode_label": "Selection method",
        "sample_first": "First N rows",
        "sample_random": "Random sample",
        "prep_header": "Fast Preprocessing Summary",
        "prep_total": "Rows Selected",
        "prep_unique": "Unique Tweets to Tag",
        "prep_dups": "Duplicates Auto-Matched",
        "prep_saved": "Model Calls Saved",
        "prep_caption": (
            "Preprocessing strips URLs, retweet headers, and invisible characters, skips {empty:,} empty/noise rows, "
            "and runs the model once per unique tweet before mapping predictions back to all {total:,} rows."
        ),
        "start_batch_btn": "Start Tagging",
        "starting_msg": "Initializing local model...",
        "prog_text": "Tagged {done:,} / {total:,} unique tweets ({pct:.0f}%) — Elapsed: {elapsed}",
        "prog_caption": "Elapsed: **{elapsed}**  |  Est. Remaining: **{eta}**  |  Avg Speed: **{speed:.2f}s / unique tweet**",
        "done_msg": "Completed tagging **{n:,}** rows ({u:,} unique LLM calls) in **{elapsed}** (effective **{speed:.2f}s / row**).",
        "batch_err": "Tagging failed: {err}",
        "results_header": "Tagging Results (ID, Tweet, Predicted_Stance)",
        "m_favor": "FAVOR",
        "m_against": "AGAINST",
        "m_neutral": "NEUTRAL",
        "m_time": "Total Time",
        "dl_excel": "Download Clean Excel (.xlsx) — ID, Tweet, Stance",
        "dl_csv": "Download Clean CSV (.csv) — ID, Tweet, Stance",
        "plots_header": "Stance Distribution Plots",
        "plot_bar_title": "Count Distribution",
        "plot_donut_title": "Percentage Share",
        "dl_plot_bar": "Download Bar Chart (PNG)",
        "dl_plot_donut": "Download Share Chart (PNG)",
        "filter_label": "Filter Results by Stance",
        "empty_upload": "Upload an Excel (.xlsx), CSV, or Parquet file above to begin.",
        "single_header": "Test a Single Tweet (Includes Reasoning)",
        "single_hint": "Use this section to verify your target and stance definitions on individual tweets before running a full file.",
        "ex_1": "Sample: Trump (Against)",
        "ex_2": "Sample: Israel (Against)",
        "ex_3": "Sample: Neutral News",
        "single_input_label": "Tweet / Post Text",
        "single_ph": "Paste any Arabic, Persian, English, or Hebrew tweet here...",
        "single_btn": "Analyze Stance",
        "single_warn": "Please enter tweet text first.",
        "single_spinner": "Analyzing stance toward '{target}'...",
        "pred_title": "Predicted Stance",
        "conf_label": "Confidence",
        "time_label": "Time Taken",
        "reason_label": "Model Reasoning",
        "presets": {
            "Political Figure / Candidate": {
                "favor": "Supports, praises, defends, or expresses alignment with {target}, their campaign, administration, or allies.",
                "against": "Criticizes, opposes, mocks, condemns, or frames {target}, their leadership, or policies negatively.",
                "neutral": "Objective news reporting, balanced summaries, or unrelated discussion without a clear stance toward {target}.",
            },
            "Country / Geopolitical Actor": {
                "favor": "Supports, defends, justifies, or expresses alignment with {target}, its government, military, or actions.",
                "against": "Criticizes, condemns, opposes, or frames {target} negatively (including adversarial framing or condemnation).",
                "neutral": "Objective, balanced reporting or unrelated commentary with no clear stance toward {target}.",
            },
            "Policy / Organization / Brand": {
                "favor": "Endorses, promotes, or expresses positive alignment with {target}.",
                "against": "Rejects, criticizes, boycotts, or opposes {target}.",
                "neutral": "Factual mention, informational update, or unclear stance toward {target}.",
            },
        },
    },
    "fa": {
        "app_title": "سامانه تشخیص موضع‌گیری (Stance Detection)",
        "app_subtitle": "مدل محلی: `{model}`  |  هدف: **{target}**  |  تشخیص خودکار زبان (عربی، فارسی، انگلیسی، عبری)",
        "sidebar_lang": "زبان برنامه / Interface Language",
        "sidebar_settings": "تنظیمات سامانه",
        "ollama_url": "آدرس سرور محلی Ollama",
        "local_model": "انتخاب مدل محلی",
        "custom_tag_opt": "(نام مدل دلخواه)",
        "custom_tag_label": "نام مدل محلی دلخواه",
        "ollama_offline": "سرور محلی Ollama در آدرس localhost:11434 یافت نشد. لطفاً دستور `ollama serve` را اجرا کنید.",
        "target_section": "هدف و تعاریف موضع‌گیری",
        "target_label": "موجودیت یا موضوع هدف",
        "target_help": "نام شخص، کشور، سازمان یا سیاست مورد نظر را وارد کنید (مثلاً Donald Trump یا Israel).",
        "preset_label": "الگوی آماده تعاریف",
        "favor_label": "تعریف همسو (FAVOR)",
        "against_label": "تعریف غیرهمسو (AGAINST)",
        "neutral_label": "تعریف خنثی یا میانه (NEUTRAL)",
        "extra_label": "قوانین و راهنمای تکمیلی (اختیاری)",
        "extra_ph": "مثال: توییت‌هایی که از عبارت «قوات الاحتلال» استفاده می‌کنند غیرهمسو محسوب شوند.",
        "tab_batch": "برچسب‌گذاری فایل اکسل",
        "tab_single": "تست یک توییت",
        "batch_header": "بارگذاری فایل و برچسب‌گذاری خودکار",
        "batch_hint": (
            "فایل اکسل (.xlsx)، CSV یا Parquet با هر حجمی بارگذاری کنید (تا ۴ گیگابایت از مرورگر یا بدون محدودیت از مسیر دیسک). "
            "پیش‌پردازش خودکار با حذف لینک‌ها و توییت‌های تکراری سرعت پردازش را افزایش می‌دهد و خروجی فقط شامل شناسه، متن توییت و موضع پیش‌بینی‌شده است."
        ),
        "uploader_label": "فایل اکسل (.xlsx)، CSV یا Parquet را انتخاب کنید (تا ۴ گیگابایت)",
        "local_path_exp": "فایل بسیار حجیم روی سیستم دارید؟ بارگذاری مستقیم از مسیر فایل (بدون محدودیت حجم)",
        "local_path_label": "مسیر کامل فایل روی سیستم (.xlsx، .csv یا .parquet)",
        "local_path_ph": r"مثال: C:\Users\name\data\tweets_large.xlsx",
        "local_path_btn": "بارگذاری فایل از مسیر",
        "local_path_err": "فایل یافت نشد یا قابل خواندن نیست: {err}",
        "loading_spinner": "در حال خواندن فایل (حالت بهینه برای فایل‌های حجیم)...",
        "loaded_msg": "فایل **{name}** با موفقیت بارگذاری شد — تعداد کل ردیف‌ها: `{rows:,}`",
        "preview_expander": "پیش‌نمایش داده‌های بارگذاری‌شده (۵ ردیف اول)",
        "text_col_label": "ستون متن توییت",
        "id_col_label": "ستون شناسه (ID)",
        "auto_id_opt": "(تولید خودکار ۱ تا N)",
        "limit_toggle": "برچسب‌گذاری تنها بخشی از ردیف‌ها (برای تست سریع)",
        "n_rows_label": "تعداد ردیف برای پردازش",
        "sample_mode_label": "روش انتخاب ردیف‌ها",
        "sample_first": "ردیف‌های ابتدایی",
        "sample_random": "نمونه‌گیری تصادفی",
        "prep_header": "خلاصه پیش‌پردازش و افزایش سرعت",
        "prep_total": "ردیف‌های انتخاب‌شده",
        "prep_unique": "توییت‌های یکتا برای مدل",
        "prep_dups": "تکراری‌های همسان‌سازی‌شده",
        "prep_saved": "صرفه‌جویی در پردازش",
        "prep_caption": (
            "پیش‌پردازش خودکار لینک‌ها و کاراکترهای اضافی را حذف می‌کند، {empty:,} ردیف خالی/بی‌محتوا را رد می‌کند "
            "و هر توییت یکتا را فقط یک‌بار به مدل می‌دهد و نتیجه را به تمام {total:,} ردیف نگاشت می‌کند."
        ),
        "start_batch_btn": "شروع برچسب‌گذاری",
        "starting_msg": "در حال آماده‌سازی مدل محلی...",
        "prog_text": "پردازش {done:,} از {total:,} توییت یکتا ({pct:.0f}%) — زمان سپری‌شده: {elapsed}",
        "prog_caption": "زمان سپری‌شده: **{elapsed}**  |  زمان تخمینی باقی‌مانده: **{eta}**  |  میانگین سرعت: **{speed:.2f} ثانیه / توییت یکتا**",
        "done_msg": "برچسب‌گذاری **{n:,}** ردیف ({u:,} پردازش یکتای مدل) در مدت **{elapsed}** به پایان رسید (سرعت موثر **{speed:.2f} ثانیه / ردیف**).",
        "batch_err": "خطا در اجرای پردازش گروهی: {err}",
        "results_header": "نتایج برچسب‌گذاری (شناسه، توییت و موضع پیش‌بینی‌شده)",
        "m_favor": "همسو (FAVOR)",
        "m_against": "غیرهمسو (AGAINST)",
        "m_neutral": "خنثی یا میانه",
        "m_time": "زمان کل اجرا",
        "dl_excel": "دانلود اکسل تمیز (.xlsx) — شناسه، توییت، موضع",
        "dl_csv": "دانلود CSV تمیز (.csv) — شناسه، توییت، موضع",
        "plots_header": "نمودارهای توزیع موضع‌گیری",
        "plot_bar_title": "نمودار ستونی تعداد",
        "plot_donut_title": "نمودار سهم درصدی",
        "dl_plot_bar": "دانلود نمودار ستونی (PNG)",
        "dl_plot_donut": "دانلود نمودار درصدی (PNG)",
        "filter_label": "فیلتر نتایج بر اساس موضع‌گیری",
        "empty_upload": "برای شروع، فایل اکسل (.xlsx)، CSV یا Parquet خود را در کادر بالا بارگذاری کنید.",
        "single_header": "تست یک توییت (همراه با دلیل مدل)",
        "single_hint": "در این بخش می‌توانید پیش از پردازش کل فایل، دقت مدل و تعاریف خود را روی یک توییت بررسی کرده و دلیل تصمیم مدل را مشاهده کنید.",
        "ex_1": "نمونه: ترامپ (غیرهمسو)",
        "ex_2": "نمونه: اسرائیل (غیرهمسو)",
        "ex_3": "نمونه: خبر خنثی",
        "single_input_label": "متن توییت یا پست",
        "single_ph": "متن توییت به زبان عربی، فارسی، انگلیسی یا عبری را اینجا وارد کنید...",
        "single_btn": "تحلیل موضع‌گیری",
        "single_warn": "لطفاً ابتدا متن یک توییت را وارد کنید.",
        "single_spinner": "در حال تحلیل موضع‌گیری نسبت به «{target}»...",
        "pred_title": "نتیجه تشخیص",
        "conf_label": "میزان اطمینان",
        "time_label": "زمان پردازش",
        "reason_label": "دلیل تشخیص مدل",
        "presets": {
            "چهره سیاسی / نامزد انتخاباتی": {
                "favor": "از {target}، دولت، سیاست‌ها یا متحدان او حمایت، تمجید یا دفاع می‌کند و همسویی نشان می‌دهد.",
                "against": "از {target}، عملکرد یا سیاست‌های او انتقاد، مخالفت، تمسخر یا محکومیت بیان می‌کند.",
                "neutral": "گزارش خبری بی‌طرفانه، بیان متوازن دیدگاه‌ها یا مطلبی بدون موضع‌گیری مشخص نسبت به {target} است.",
            },
            "کشور / بازیگر ژئوپلیتیک": {
                "favor": "از {target}، دولت، ارتش یا اقدامات آن حمایت، دفاع یا توجیه می‌کند.",
                "against": "اقدامات یا سیاست‌های {target} را محکوم، نقد یا با آن مخالفت می‌کند (از جمله به‌کارگیری ادبیات تقابلی).",
                "neutral": "گزارش خبری خنثی یا مطلبی بدون موضع موافق یا مخالف نسبت به {target} است.",
            },
            "سیاست / سازمان / برند": {
                "favor": "از {target} پشتیبانی، تبلیغ یا تایید مثبت ابراز می‌کند.",
                "against": "{target} را رد، نقد یا تحریم می‌کند و با آن مخالف است.",
                "neutral": "اشاره صرفاً خبری و اطلاعاتی بدون جهت‌گیری مشخص نسبت به {target} است.",
            },
        },
    },
}

STANCE_COLORS = {
    "FAVOR": "#2E8B57",
    "AGAINST": "#C0392B",
    "NEUTRAL": "#64748B",
}


def inject_theme_css(is_rtl: bool):
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    font_css = (
        "@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700&display=swap');\n"
        if is_rtl
        else ""
    )
    font_family = "'Vazirmatn', 'Tahoma', 'Segoe UI', sans-serif" if is_rtl else "'Segoe UI', 'Inter', sans-serif"
    st.markdown(
        f"""
        <style>
        {font_css}
        html, body, [class*="css"], .stApp {{
            font-family: {font_family} !important;
            direction: {direction};
            text-align: {align};
        }}
        section[data-testid="stSidebar"] {{
            direction: {direction};
            text-align: {align};
        }}
        div[data-testid="stMetric"] {{
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 12px 16px;
        }}
        .stButton > button[kind="primary"] {{
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }}
        .stDownloadButton > button {{
            border-radius: 8px;
            font-weight: 600;
            width: 100%;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _read_xlsx_streaming(file_obj_or_path) -> pd.DataFrame:
    """Memory-efficient streaming reader for large .xlsx files via openpyxl read_only mode."""
    wb = openpyxl.load_workbook(file_obj_or_path, read_only=True, data_only=True)
    try:
        ws = wb.active
        row_iter = ws.iter_rows(values_only=True)
        header = next(row_iter, None)
        if header is None:
            return pd.DataFrame()
        cols = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(header)]
        rows = list(row_iter)
        return pd.DataFrame(rows, columns=cols)
    finally:
        wb.close()


def load_dataframe_from_upload(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    uploaded_file.seek(0)
    if name.endswith(".xlsx"):
        return _read_xlsx_streaming(uploaded_file)
    if name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    return pd.read_csv(uploaded_file, low_memory=False)


def load_dataframe_from_path(path_str: str) -> pd.DataFrame:
    clean_path = path_str.strip().strip('"').strip("'")
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(f"Path does not exist: {clean_path}")
    low = clean_path.lower()
    if low.endswith(".xlsx"):
        return _read_xlsx_streaming(clean_path)
    if low.endswith(".xls"):
        return pd.read_excel(clean_path)
    if low.endswith(".parquet"):
        return pd.read_parquet(clean_path)
    return pd.read_csv(clean_path, low_memory=False)


def df_to_clean_excel_bytes(df: pd.DataFrame) -> bytes:
    """Export 3-column output (ID, Tweet, Predicted_Stance) with clean widths and text-safe IDs."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="stance_results")
        ws = writer.sheets["stance_results"]
        # Prevent scientific notation on long Twitter IDs and set clean column widths
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 80
        ws.column_dimensions["C"].width = 20
        for cell in ws["A"][1:]:
            cell.number_format = "@"
    return buf.getvalue()


def format_id_value(val) -> str:
    """Preserve integer/snowflake IDs cleanly as strings without trailing '.0'."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).strip()


def _safe_plot_target(target: str) -> str:
    """Keep matplotlib plot titles clean and ASCII-safe to avoid broken RTL glyph rendering."""
    t = (target or "").strip()
    if t and all(ord(ch) < 128 for ch in t):
        return f" — {t}"
    return ""


def build_stance_plots(res_df: pd.DataFrame, target: str) -> Tuple[bytes, bytes]:
    """Generate two simple, clean, publication-ready PNG plots (bar chart & donut chart)."""
    counts = res_df["Predicted_Stance"].value_counts()
    values = [int(counts.get(c, 0)) for c in CLASSES]
    total = max(sum(values), 1)
    pcts = [v * 100.0 / total for v in values]
    colors = [STANCE_COLORS[c] for c in CLASSES]
    target_suffix = _safe_plot_target(target)

    # --- Plot 1: Simple Vertical Bar Chart ---
    fig1, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig1.patch.set_facecolor("white")
    ax1.set_facecolor("white")

    bars = ax1.bar(CLASSES, values, color=colors, width=0.56, edgecolor="none", zorder=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CBD5E1")
    ax1.spines["bottom"].set_color("#CBD5E1")

    max_v = max(values) if max(values) > 0 else 1
    ax1.set_ylim(0, max_v * 1.18)
    ax1.set_ylabel("Number of Tweets", fontsize=10, color="#334155")
    ax1.set_title(
        f"Stance Distribution{target_suffix} (n = {sum(values):,})",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax1.tick_params(axis="x", labelsize=10.5, colors="#1E293B")
    ax1.tick_params(axis="y", labelsize=9.5, colors="#475569")

    for bar, v, p in zip(bars, values, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_v * 0.03,
            f"{v:,} ({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1E293B",
        )

    fig1.tight_layout()
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png", dpi=200, facecolor="white")
    plt.close(fig1)

    # --- Plot 2: Simple Donut Chart ---
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig2.patch.set_facecolor("white")
    ax2.set_facecolor("white")

    non_zero = [(c, v, p, col) for c, v, p, col in zip(CLASSES, values, pcts, colors) if v > 0]
    if non_zero:
        nz_labels = [f"{c} ({p:.1f}%)" for c, _, p, _ in non_zero]
        nz_vals = [v for _, v, _, _ in non_zero]
        nz_cols = [col for _, _, _, col in non_zero]
        ax2.pie(
            nz_vals,
            labels=nz_labels,
            colors=nz_cols,
            startangle=90,
            counterclock=False,
            wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 10, "color": "#1E293B", "fontweight": "bold"},
        )
    else:
        ax2.pie([1], labels=["No Data"], colors=["#CBD5E1"], wedgeprops={"width": 0.42})

    ax2.text(
        0,
        0,
        f"Total\n{sum(values):,}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
    )
    ax2.set_title(
        f"Stance Share{target_suffix}",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    fig2.tight_layout()
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=200, facecolor="white")
    plt.close(fig2)

    return buf1.getvalue(), buf2.getvalue()


def format_duration(seconds: float, lang: str = "en") -> str:
    if seconds < 60:
        return f"{seconds:.1f} ثانیه" if lang == "fa" else f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    if mins < 60:
        return f"{mins:02d} دقیقه و {secs:02d} ثانیه" if lang == "fa" else f"{mins:02d}m {secs:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs} ساعت و {mins:02d} دقیقه" if lang == "fa" else f"{hrs}h {mins:02d}m {secs:02d}s"


def stance_badge(stance: str, lang: str) -> str:
    colors = {"FAVOR": "#1e8449", "AGAINST": "#c0392b", "NEUTRAL": "#5d6d7e", "ERROR": "#d35400"}
    bg = colors.get(stance, "#5d6d7e")
    fa = STANCE_TO_PERSIAN.get(stance, stance)
    label = f"{fa} ({stance})" if lang == "fa" else f"{stance} ({fa})"
    return (
        f"<span style='background:{bg};color:white;padding:5px 14px;border-radius:16px;"
        f"font-weight:700;font-size:1rem;display:inline-block;'>{label}</span>"
    )


def detect_default_columns(columns) -> Tuple[int, Optional[int]]:
    """Auto-detect likely Tweet Text column and Tweet ID column indices."""
    cols = list(columns)
    low_map = {str(c).lower().strip(): i for i, c in enumerate(cols)}

    text_idx = 0
    for cand in ["full_text", "text", "tweet", "raw_text", "arabic_tweet", "cleaned_text", "text_with_emojis", "content", "message"]:
        if cand in low_map:
            text_idx = low_map[cand]
            break

    id_idx: Optional[int] = None
    for cand in ["id", "tweet_id", "id_str", "post_id", "status_id", "row_id", "uid", "شناسه"]:
        if cand in low_map and low_map[cand] != text_idx:
            id_idx = low_map[cand]
            break

    return text_idx, id_idx


# ------------------------------------------------------------------
# Sidebar: Language Switcher + Model + Target & Rubric
# ------------------------------------------------------------------
lang_choice = st.sidebar.radio(
    "Interface Language / زبان برنامه",
    ["English", "فارسی"],
    horizontal=True,
)
lang = "fa" if lang_choice == "فارسی" else "en"
T = TRANSLATIONS[lang]
inject_theme_css(is_rtl=(lang == "fa"))

st.sidebar.markdown("---")
st.sidebar.subheader(T["sidebar_settings"])

ollama_url = st.sidebar.text_input(T["ollama_url"], value="http://localhost:11434")
local_models = list_local_ollama_models(ollama_url)
if local_models:
    default_idx = 0
    for preferred in ["qwen3.5:9b", "qwen3:8b", "gemma3:12b", "gemma3:4b"]:
        if preferred in local_models:
            default_idx = local_models.index(preferred)
            break
    model_choice = st.sidebar.selectbox(
        T["local_model"], local_models + [T["custom_tag_opt"]], index=default_idx
    )
    if model_choice == T["custom_tag_opt"]:
        model_name = st.sidebar.text_input(T["custom_tag_label"], value="qwen3.5:9b")
    else:
        model_name = model_choice
else:
    st.sidebar.warning(T["ollama_offline"])
    model_name = st.sidebar.text_input(T["local_model"], value="qwen3.5:9b")

st.sidebar.markdown("---")
st.sidebar.subheader(T["target_section"])

target_entity = st.sidebar.text_input(
    T["target_label"],
    value="Donald Trump",
    help=T["target_help"],
)

presets = T["presets"]
preset_name = st.sidebar.selectbox(T["preset_label"], list(presets.keys()))
preset = presets[preset_name]

favor_desc = st.sidebar.text_area(T["favor_label"], value=preset["favor"], height=72)
against_desc = st.sidebar.text_area(T["against_label"], value=preset["against"], height=72)
neutral_desc = st.sidebar.text_area(T["neutral_label"], value=preset["neutral"], height=72)
extra_instructions = st.sidebar.text_area(
    T["extra_label"],
    value="",
    placeholder=T["extra_ph"],
    height=65,
)


def make_config(include_reason: bool) -> StanceConfig:
    return StanceConfig(
        backend="ollama",
        model=model_name,
        target=target_entity,
        language="Auto-detect (Arabic / English / Persian / Hebrew)",
        favor_desc=favor_desc,
        against_desc=against_desc,
        neutral_desc=neutral_desc,
        extra_instructions=extra_instructions,
        use_emoji_gloss=True,
        translate_to_english=False,
        include_reason=include_reason,
        reason_language="Persian (Farsi)" if lang == "fa" else "English",
        ollama_base_url=ollama_url,
        max_workers=1,
        max_chars=4500,
    )


# ------------------------------------------------------------------
# Main Header & Two Clean Tabs
# ------------------------------------------------------------------
st.title(T["app_title"])
st.caption(T["app_subtitle"].format(model=model_name, target=target_entity))

tab_batch, tab_single = st.tabs([T["tab_batch"], T["tab_single"]])

# ------------------------------------------------------------------
# TAB 1 (PRIMARY): Batch Excel / CSV Tagging (Fast No-Reason + Dedup)
# ------------------------------------------------------------------
with tab_batch:
    st.subheader(T["batch_header"])
    st.caption(T["batch_hint"])

    uploaded = st.file_uploader(
        T["uploader_label"],
        type=["xlsx", "xls", "csv", "parquet"],
    )

    if uploaded is not None:
        upload_sig = f"upload::{uploaded.name}::{uploaded.size}"
        if st.session_state.get("loaded_sig") != upload_sig:
            with st.spinner(T["loading_spinner"]):
                st.session_state["loaded_df"] = load_dataframe_from_upload(uploaded)
                st.session_state["loaded_name"] = uploaded.name
                st.session_state["loaded_sig"] = upload_sig

    with st.expander(T["local_path_exp"], expanded=False):
        p_col, b_col = st.columns([4, 1])
        disk_path = p_col.text_input(T["local_path_label"], placeholder=T["local_path_ph"])
        if b_col.button(T["local_path_btn"], use_container_width=True):
            try:
                with st.spinner(T["loading_spinner"]):
                    df_disk = load_dataframe_from_path(disk_path)
                st.session_state["loaded_df"] = df_disk
                st.session_state["loaded_name"] = os.path.basename(disk_path.strip().strip('"').strip("'"))
                st.session_state["loaded_sig"] = f"disk::{disk_path.strip()}"
            except Exception as e:
                st.error(T["local_path_err"].format(err=e))

    df_loaded: Optional[pd.DataFrame] = st.session_state.get("loaded_df")
    loaded_name: str = st.session_state.get("loaded_name", "")

    if df_loaded is not None and len(df_loaded) > 0:
        st.success(T["loaded_msg"].format(name=loaded_name, rows=len(df_loaded)))

        with st.expander(T["preview_expander"], expanded=False):
            st.dataframe(df_loaded.head(5), use_container_width=True)

        default_text_idx, default_id_idx = detect_default_columns(df_loaded.columns)
        id_options = [T["auto_id_opt"]] + list(df_loaded.columns)
        id_select_idx = (default_id_idx + 1) if default_id_idx is not None else 0

        c_txt, c_id, c_lim = st.columns([2, 2, 2])
        text_col = c_txt.selectbox(T["text_col_label"], df_loaded.columns, index=default_text_idx)
        id_col_choice = c_id.selectbox(T["id_col_label"], id_options, index=id_select_idx)
        use_limit = c_lim.checkbox(T["limit_toggle"], value=False)

        n_rows = len(df_loaded)
        sample_mode = T["sample_first"]
        if use_limit:
            l1, l2 = st.columns(2)
            n_rows = int(
                l1.number_input(
                    T["n_rows_label"],
                    min_value=1,
                    max_value=len(df_loaded),
                    value=min(50, len(df_loaded)),
                )
            )
            sample_mode = l2.selectbox(T["sample_mode_label"], [T["sample_first"], T["sample_random"]])

        # Build working selection and instant lossless preprocessing summary
        if use_limit and sample_mode == T["sample_random"]:
            preview_work_df = df_loaded.sample(n=n_rows, random_state=42)
        else:
            preview_work_df = df_loaded.head(n_rows)

        plan_preview: Dict = prepare_batch_plan(preview_work_df[text_col].tolist(), max_chars=4500)
        st.markdown(f"**{T['prep_header']}**")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(T["prep_total"], f"{plan_preview['total_rows']:,}")
        p2.metric(T["prep_unique"], f"{plan_preview['unique_count']:,}")
        p3.metric(T["prep_dups"], f"{plan_preview['duplicate_count']:,}")
        p4.metric(T["prep_saved"], f"{plan_preview['saved_pct']:.1f}%")
        st.caption(
            T["prep_caption"].format(
                empty=plan_preview["skipped_empty_count"],
                total=plan_preview["total_rows"],
            )
        )

        if st.button(T["start_batch_btn"], type="primary"):
            work_df = preview_work_df.copy().reset_index(drop=True)
            try:
                detector = StanceDetector(make_config(include_reason=False))
                t_start = time.perf_counter()
                prog = st.progress(0.0, text=T["starting_msg"])
                status_txt = st.empty()

                def on_prog(done, total):
                    elapsed = time.perf_counter() - t_start
                    avg_per_item = elapsed / max(done, 1)
                    eta = avg_per_item * (total - done)
                    prog.progress(
                        done / max(total, 1),
                        text=T["prog_text"].format(
                            done=done,
                            total=total,
                            pct=done * 100 / max(total, 1),
                            elapsed=format_duration(elapsed, lang),
                        ),
                    )
                    status_txt.caption(
                        T["prog_caption"].format(
                            elapsed=format_duration(elapsed, lang),
                            eta=format_duration(eta, lang),
                            speed=avg_per_item,
                        )
                    )

                preds = detector.predict_batch(
                    work_df[text_col].tolist(),
                    progress_cb=on_prog,
                    deduplicate=True,
                )
                total_elapsed = time.perf_counter() - t_start
                prog.empty()
                status_txt.empty()

                # Build clean 3-column output: ID, Tweet, Predicted_Stance
                if id_col_choice == T["auto_id_opt"]:
                    id_series = [str(i + 1) for i in range(len(work_df))]
                else:
                    id_series = [format_id_value(v) for v in work_df[id_col_choice].tolist()]

                clean_out_df = pd.DataFrame(
                    {
                        "ID": id_series,
                        "Tweet": work_df[text_col].astype(str).tolist(),
                        "Predicted_Stance": [p["stance"] for p in preds],
                    }
                )

                bar_png, donut_png = build_stance_plots(clean_out_df, target_entity)
                excel_bytes = df_to_clean_excel_bytes(clean_out_df)
                csv_bytes = clean_out_df.to_csv(index=False).encode("utf-8-sig")

                st.session_state["last_batch_df"] = clean_out_df
                st.session_state["last_batch_target"] = target_entity
                st.session_state["last_batch_elapsed_sec"] = total_elapsed
                st.session_state["last_batch_unique_n"] = plan_preview["unique_count"]
                st.session_state["last_batch_excel_bytes"] = excel_bytes
                st.session_state["last_batch_csv_bytes"] = csv_bytes
                st.session_state["last_batch_bar_png"] = bar_png
                st.session_state["last_batch_donut_png"] = donut_png

                avg_sec = total_elapsed / max(len(clean_out_df), 1)
                st.success(
                    T["done_msg"].format(
                        n=len(clean_out_df),
                        u=plan_preview["unique_count"],
                        elapsed=format_duration(total_elapsed, lang),
                        speed=avg_sec,
                    )
                )
            except Exception as e:
                st.error(T["batch_err"].format(err=e))

        if "last_batch_df" in st.session_state:
            res_df = st.session_state["last_batch_df"]
            batch_elapsed = st.session_state.get("last_batch_elapsed_sec", 0.0)
            batch_target = st.session_state.get("last_batch_target", target_entity)
            safe_target = batch_target.strip().replace(" ", "_") or "target"

            st.markdown("---")
            st.markdown(f"### {T['results_header']}")

            vc = res_df["Predicted_Stance"].value_counts()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(T["m_favor"], f"{vc.get('FAVOR', 0):,} ({vc.get('FAVOR', 0)*100/len(res_df):.1f}%)")
            m2.metric(T["m_against"], f"{vc.get('AGAINST', 0):,} ({vc.get('AGAINST', 0)*100/len(res_df):.1f}%)")
            m3.metric(T["m_neutral"], f"{vc.get('NEUTRAL', 0):,} ({vc.get('NEUTRAL', 0)*100/len(res_df):.1f}%)")
            m4.metric(T["m_time"], format_duration(batch_elapsed, lang))

            # Clean 3-column file downloads (ID, Tweet, Predicted_Stance)
            d1, d2 = st.columns(2)
            d1.download_button(
                T["dl_excel"],
                data=st.session_state["last_batch_excel_bytes"],
                file_name=f"stance_{safe_target}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
            d2.download_button(
                T["dl_csv"],
                data=st.session_state["last_batch_csv_bytes"],
                file_name=f"stance_{safe_target}.csv",
                mime="text/csv",
            )

            # Simple, Downloadable Distribution Plots
            st.markdown(f"#### {T['plots_header']}")
            g1, g2 = st.columns(2)
            with g1:
                st.image(st.session_state["last_batch_bar_png"], use_container_width=True)
                st.download_button(
                    T["dl_plot_bar"],
                    data=st.session_state["last_batch_bar_png"],
                    file_name=f"stance_distribution_{safe_target}.png",
                    mime="image/png",
                )
            with g2:
                st.image(st.session_state["last_batch_donut_png"], use_container_width=True)
                st.download_button(
                    T["dl_plot_donut"],
                    data=st.session_state["last_batch_donut_png"],
                    file_name=f"stance_share_{safe_target}.png",
                    mime="image/png",
                )

            filter_st = st.multiselect(T["filter_label"], CLASSES + ["ERROR"], default=CLASSES)
            st.dataframe(res_df[res_df["Predicted_Stance"].isin(filter_st)], use_container_width=True)
    else:
        st.info(T["empty_upload"])

# ------------------------------------------------------------------
# TAB 2: Single Tweet Test (Includes Reasoning for Verification)
# ------------------------------------------------------------------
with tab_single:
    st.subheader(T["single_header"])
    st.caption(T["single_hint"])

    col_ex1, col_ex2, col_ex3 = st.columns(3)
    if col_ex1.button(T["ex_1"]):
        st.session_state["single_tweet"] = (
            "🔴 ترامب طلع من راسنا قبل الانتخابات وهو يقول إنه واثق من الفوز وهذه أفضل إدارة في تاريخ أمريكا 😂"
        )
    if col_ex2.button(T["ex_2"]):
        st.session_state["single_tweet"] = (
            "942 حاجزاً وبوابة عسكرية إسرائيلية تخنق الضفة الغربية"
        )
    if col_ex3.button(T["ex_3"]):
        st.session_state["single_tweet"] = (
            "تتجه أنظار العالم غدا نحو الولايات المتحدة حيث يتوجه ملايين الأمريكيين إلى صناديق الاقتراع للإدلاء بأصواتهم."
        )

    tweet_input = st.text_area(
        T["single_input_label"],
        value=st.session_state.get("single_tweet", ""),
        height=130,
        placeholder=T["single_ph"],
    )

    if st.button(T["single_btn"], type="primary"):
        if not tweet_input.strip():
            st.warning(T["single_warn"])
        else:
            try:
                detector = StanceDetector(make_config(include_reason=True))
                with st.spinner(T["single_spinner"].format(target=target_entity)):
                    res = detector.predict_one(tweet_input)
                if res["error"]:
                    st.error(res["error"])
                else:
                    c1, c2, c3 = st.columns([2, 1, 1])
                    c1.markdown(
                        f"#### {T['pred_title']}: {stance_badge(res['stance'], lang)}",
                        unsafe_allow_html=True,
                    )
                    c2.metric(T["conf_label"], f"{res['confidence']:.2f}")
                    lat_display = (
                        format_duration(res["latency_ms"] / 1000.0, lang)
                        if res["latency_ms"] >= 1000
                        else f"{res['latency_ms']:.0f} ms"
                    )
                    c3.metric(T["time_label"], lat_display)
                    if res["reason"]:
                        st.info(f"**{T['reason_label']}:** {res['reason']}")
            except Exception as e:
                st.error(str(e))
