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
    cochran_sample_size,
    estimate_stance_confidence_interval,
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
        "sidebar_theme": "Theme",
        "theme_light": "Light",
        "theme_dark": "Dark",
        "sidebar_settings": "Configuration",
        "ollama_url": "Local Model Server URL",
        "local_model": "Local Model",
        "custom_tag_opt": "(Custom tag)",
        "custom_tag_label": "Custom Model Tag",
        "ollama_offline": "Local Ollama server not detected at localhost:11434. Start it with `ollama serve`.",
        "target_section": "Target & Stance Definitions",
        "domain_label": "Subject Type",
        "domain_non_political": "Non-Political",
        "domain_political": "Political",
        "target_label": "Target Entity",
        "target_help": "Enter any executive, company, product, or public topic (e.g., Jensen Huang, NVIDIA, Electric Vehicles).",
        "preset_label": "Definition Template",
        "favor_label": "FAVOR Definition",
        "against_label": "AGAINST Definition",
        "neutral_label": "NEUTRAL Definition",
        "extra_label": "Additional Rules (Optional)",
        "extra_ph": "e.g., Treat posts arguing he should remain CEO due to technical leadership as FAVOR.",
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
        "sampling_mode_label": "Rows to Analyze",
        "mode_all": "All rows",
        "mode_cochran": "Cochran Random Sample (Recommended for large files)",
        "mode_custom": "Custom Subset",
        "cochran_conf_label": "Confidence Level",
        "cochran_moe_label": "Margin of Error (±)",
        "cochran_seed_label": "Random Seed",
        "cochran_info": (
            "**Cochran Statistical Sample:** Randomly selecting **{n:,}** of **{N:,}** tweets "
            "(**{red:.1f}%** fewer rows) guarantees stance percentages within **±{moe:.0f}%** at **{conf}% confidence**."
        ),
        "cochran_result_note": (
            "Estimated from a **Cochran random sample** of **{n:,}** out of **{N:,}** tweets "
            "(**{conf}% confidence**, ± margin of error shown per stance)."
        ),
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
        "ex_1": "Sample: Jensen Huang (Favor)",
        "ex_2": "Sample: Jensen Huang (Against)",
        "ex_3": "Sample: Neutral News",
        "single_input_label": "Tweet / Post Text",
        "single_ph": "Paste any English, Persian, or other language tweet here...",
        "single_btn": "Analyze Stance",
        "single_warn": "Please enter tweet text first.",
        "single_spinner": "Analyzing stance toward '{target}'...",
        "pred_title": "Predicted Stance",
        "conf_label": "Confidence",
        "time_label": "Time Taken",
        "reason_label": "Model Reasoning",
        "presets_non_political": {
            "Corporate Leader / Executive": {
                "favor": "Supports, defends, or praises {target}'s leadership, technical legacy, or vision.",
                "against": "Criticizes, condemns, opposes, or questions {target}'s leadership, conduct, or governance.",
                "neutral": "Objective news reporting, factual updates, or balanced commentary without a clear stance toward {target}.",
            },
            "Technology Company / Product": {
                "favor": "Endorses, recommends, praises, or expresses positive sentiment toward {target}.",
                "against": "Criticizes, rejects, boycotts, or expresses negative sentiment toward {target}.",
                "neutral": "Factual product mention, technical discussion, or balanced comparison with no clear stance toward {target}.",
            },
            "General Topic / Brand": {
                "favor": "Supports, advocates for, or highlights the benefits of {target}.",
                "against": "Opposes, criticizes, or highlights harms and risks associated with {target}.",
                "neutral": "Informational summary or balanced debate without clear alignment toward {target}.",
            },
        },
        "presets_political": {
            "Political Figure / Candidate": {
                "favor": "Supports, praises, defends, or expresses alignment with {target}, their campaign, administration, or allies.",
                "against": "Criticizes, opposes, mocks, condemns, or frames {target}, their leadership, or policies negatively.",
                "neutral": "Objective news reporting, balanced summaries, or unrelated discussion without a clear stance toward {target}.",
            },
            "Country / Geopolitical Actor": {
                "favor": "Supports, defends, justifies, or expresses alignment with {target}, its government, policies, or actions.",
                "against": "Criticizes, condemns, opposes, or frames {target} negatively (including adversarial framing or condemnation).",
                "neutral": "Objective, balanced reporting or unrelated commentary with no clear stance toward {target}.",
            },
            "Public Policy / Legislation": {
                "favor": "Endorses, advocates for, or expresses support for {target}.",
                "against": "Rejects, criticizes, or opposes {target} and its impacts.",
                "neutral": "Factual policy summary or multi-sided debate without a clear stance toward {target}.",
            },
        },
    },
    "fa": {
        "app_title": "سامانه تشخیص رویکرد (Stance Detection)",
        "app_subtitle": "مدل محلی: `{model}`  |  موضوع هدف: **{target}**  |  تشخیص خودکار زبان (انگلیسی، فارسی و سایر زبان‌ها)",
        "sidebar_lang": "زبان برنامه / Interface Language",
        "sidebar_theme": "حالت نمایش",
        "theme_light": "روشن",
        "theme_dark": "تیره",
        "sidebar_settings": "تنظیمات مدل",
        "ollama_url": "آدرس سرور Ollama",
        "local_model": "مدل هوش مصنوعی",
        "custom_tag_opt": "(وارد کردن نام مدل دلخواه)",
        "custom_tag_label": "نام مدل دلخواه",
        "ollama_offline": "سرور Ollama در آدرس localhost:11434 در دسترس نیست. لطفاً برنامه را با فایل start_app.bat یا دستور `python run.py` اجرا کنید.",
        "target_section": "موضوع هدف و تعاریف",
        "domain_label": "نوع موضوع",
        "domain_non_political": "غیرسیاسی",
        "domain_political": "سیاسی",
        "target_label": "موضوع یا شخص هدف",
        "target_help": "نام مدیر، شرکت، محصول یا موضوعی که می‌خواهید رویکرد پست‌ها نسبت به آن بررسی شود (مثلاً Jensen Huang یا NVIDIA).",
        "preset_label": "قالب آماده تعاریف",
        "favor_label": "تعریف موافق / همسو (FAVOR)",
        "against_label": "تعریف مخالف / غیرهمسو (AGAINST)",
        "neutral_label": "تعریف خنثی (NEUTRAL)",
        "extra_label": "نکات و قوانین اضافی (اختیاری)",
        "extra_ph": "مثال: پست‌هایی که بر حفظ مدیریت او به‌دلیل رهبری فنی تأکید می‌کنند موافق در نظر گرفته شوند.",
        "tab_batch": "تحلیل فایل اکسل",
        "tab_single": "تست تکی توییت",
        "batch_header": "آپلود فایل و تحلیل خودکار توییت‌ها",
        "batch_hint": (
            "فایل اکسل (.xlsx)، CSV یا Parquet خود را با هر حجمی بارگذاری کنید. "
            "سیستم به‌صورت خودکار لینک‌ها را پاک می‌کند و توییت‌های تکراری را فقط یک‌بار تحلیل می‌کند تا سرعت کار بالا برود. "
            "فایل خروجی فقط شامل شناسه (ID)، متن توییت و رویکرد تشخیص‌داده‌شده خواهد بود."
        ),
        "uploader_label": "فایل اکسل (.xlsx)، CSV یا Parquet خود را انتخاب کنید (تا ۴ گیگابایت)",
        "local_path_exp": "فایل شما خیلی حجیم است؟ باز کردن مستقیم از مسیر فایل روی سیستم (بدون محدودیت حجم)",
        "local_path_label": "مسیر فایل روی کامپیوتر (.xlsx، .csv یا .parquet)",
        "local_path_ph": r"مثال: C:\Users\name\data\tweets_large.xlsx",
        "local_path_btn": "باز کردن فایل",
        "local_path_err": "فایل یافت نشد یا قابل خواندن نیست: {err}",
        "loading_spinner": "در حال خواندن فایل...",
        "loaded_msg": "فایل **{name}** آماده است — تعداد کل توییت‌ها: `{rows:,}`",
        "preview_expander": "مشاهده ۵ ردیف اول فایل",
        "text_col_label": "ستون متن توییت",
        "id_col_label": "ستون شناسه (ID)",
        "auto_id_opt": "(شماره‌گذاری خودکار ۱ تا N)",
        "sampling_mode_label": "محدوده پردازش فایل",
        "mode_all": "کل فایل",
        "mode_cochran": "نمونه‌گیری تصادفی کوکران (پیشنهادی برای فایل‌های بزرگ)",
        "mode_custom": "تعداد دلخواه",
        "cochran_conf_label": "سطح اطمینان",
        "cochran_moe_label": "حاشیه خطا (±)",
        "cochran_seed_label": "بذر تصادفی (Seed)",
        "cochran_info": (
            "**نمونه‌گیری آماری کوکران:** انتخاب تصادفی **{n:,}** توییت از کل **{N:,}** توییت "
            "(**{red:.1f}٪** کاهش زمان پردازش) با **سطح اطمینان {conf}٪** و **حاشیه خطای ±{moe:.0f}٪**."
        ),
        "cochran_result_note": (
            "نتایج بر اساس **نمونه‌گیری تصادفی کوکران** روی **{n:,}** توییت از کل **{N:,}** توییت "
            "(**سطح اطمینان {conf}٪**؛ بازه خطای هر رویکرد در کارت‌ها نمایش داده شده است)."
        ),
        "limit_toggle": "فقط بخشی از فایل بررسی شود (برای تست سریع)",
        "n_rows_label": "تعداد توییت برای بررسی",
        "sample_mode_label": "نحوه انتخاب توییت‌ها",
        "sample_first": "از ابتدای فایل",
        "sample_random": "انتخاب تصادفی",
        "prep_header": "وضعیت فایل پیش از تحلیل (بهینه‌سازی سرعت)",
        "prep_total": "کل توییت‌های انتخاب‌شده",
        "prep_unique": "توییت‌های غیرتکراری (ارسالی به مدل)",
        "prep_dups": "توییت‌های تکراری",
        "prep_saved": "صرفه‌جویی در زمان",
        "prep_caption": (
            "لینک‌ها و کاراکترهای اضافی حذف می‌شوند و {empty:,} ردیف خالی نادیده گرفته می‌شود. "
            "توییت‌های تکراری حذف نمی‌شوند؛ فقط یک‌بار تحلیل شده و نتیجه برای همه {total:,} ردیف ثبت می‌شود."
        ),
        "start_batch_btn": "شروع تحلیل توییت‌ها",
        "starting_msg": "در حال آماده‌سازی مدل...",
        "prog_text": "تحلیل {done:,} از {total:,} توییت غیرتکراری ({pct:.0f}٪) — زمان گذشته: {elapsed}",
        "prog_caption": "زمان گذشته: **{elapsed}**  |  زمان تقریبی باقی‌مانده: **{eta}**  |  سرعت: **{speed:.2f} ثانیه برای هر توییت**",
        "done_msg": "تحلیل **{n:,}** توییت ({u:,} توییت غیرتکراری) در مدت **{elapsed}** انجام شد (میانگین **{speed:.2f} ثانیه** برای هر ردیف).",
        "batch_err": "خطا هنگام تحلیل فایل: {err}",
        "results_header": "نتایج نهایی",
        "m_favor": "موافق / همسو (FAVOR)",
        "m_against": "مخالف / غیرهمسو (AGAINST)",
        "m_neutral": "خنثی (NEUTRAL)",
        "m_time": "مدت زمان کل",
        "dl_excel": "دانلود فایل اکسل خروجی (.xlsx)",
        "dl_csv": "دانلود فایل CSV خروجی (.csv)",
        "plots_header": "نمودارهای نتیجه",
        "plot_bar_title": "نمودار ستونی تعداد",
        "plot_donut_title": "نمودار دایره‌ای درصدها",
        "dl_plot_bar": "دانلود نمودار ستونی (PNG)",
        "dl_plot_donut": "دانلود نمودار دایره‌ای (PNG)",
        "filter_label": "نمایش بر اساس رویکرد",
        "empty_upload": "برای شروع، فایل اکسل (.xlsx)، CSV یا Parquet خود را در کادر بالا بارگذاری کنید.",
        "single_header": "تست یک توییت (با توضیح دلیل مدل)",
        "single_hint": "قبل از تحلیل کل فایل، می‌توانید یک توییت را اینجا تست کنید تا مطمئن شوید مدل طبق تعاریف شما درست تشخیص می‌دهد.",
        "ex_1": "نمونه: جنسن هوانگ (موافق)",
        "ex_2": "نمونه: جنسن هوانگ (مخالف)",
        "ex_3": "نمونه: خبر خنثی",
        "single_input_label": "متن توییت",
        "single_ph": "متن توییت (انگلیسی، فارسی یا سایر زبان‌ها) را اینجا وارد کنید...",
        "single_btn": "بررسی رویکرد",
        "single_warn": "لطفاً ابتدا متن یک توییت را وارد کنید.",
        "single_spinner": "در حال بررسی رویکرد نسبت به «{target}»...",
        "pred_title": "رویکرد تشخیص‌داده‌شده",
        "conf_label": "درصد اطمینان",
        "time_label": "زمان پاسخ",
        "reason_label": "توضیح مدل",
        "presets_non_political": {
            "مدیر شرکت / چهره اجرایی": {
                "favor": "از مدیریت، عملکرد، دیدگاه یا جایگاه {target} حمایت، دفاع یا تمجید می‌کند.",
                "against": "از عملکرد، رفتار، تصمیمات یا حاکمیت شرکتی {target} انتقاد، مخالفت یا محکومیت بیان می‌کند.",
                "neutral": "گزارش خبری بی‌طرفانه یا تحلیل متوازن بدون رویکرد موافق یا مخالف نسبت به {target} است.",
            },
            "شرکت فناوری / محصول": {
                "favor": "از {target} حمایت، توصیه یا ارزیابی مثبت بیان می‌کند.",
                "against": "{target} را نقد، رد یا با آن مخالفت می‌کند.",
                "neutral": "صرفاً خبر فنی یا مقایسه بی‌طرفانه بدون جهت‌گیری مشخص نسبت به {target} است.",
            },
            "موضوع عمومی / برند": {
                "favor": "از {target} پشتیبانی کرده و مزایای آن را برجسته می‌کند.",
                "against": "با {target} مخالفت کرده و ریسک‌ها یا ایرادهای آن را نقد می‌کند.",
                "neutral": "اطلاع‌رسانی خنثی یا بحث متوازن بدون جهت‌گیری مشخص نسبت به {target} است.",
            },
        },
        "presets_political": {
            "چهره سیاسی / نامزد انتخاباتی": {
                "favor": "از {target}، دولت، سیاست‌ها یا متحدان او حمایت، تمجید یا دفاع می‌کند.",
                "against": "از {target}، عملکرد یا سیاست‌های او انتقاد، مخالفت، تمسخر یا محکومیت بیان می‌کند.",
                "neutral": "گزارش خبری بی‌طرفانه یا مطلبی بدون رویکرد موافق یا مخالف نسبت به {target} است.",
            },
            "کشور / بازیگر بین‌المللی": {
                "favor": "از {target}، دولت، سیاست‌ها یا اقدامات آن حمایت، دفاع یا توجیه می‌کند.",
                "against": "اقدامات یا سیاست‌های {target} را محکوم، نقد یا با آن مخالفت می‌کند.",
                "neutral": "گزارش خبری بی‌طرفانه یا مطلبی بدون رویکرد موافق یا مخالف نسبت به {target} است.",
            },
            "سیاست عمومی / قانون‌گذاری": {
                "favor": "از {target} دفاع و پشتیبانی کرده و آثار مثبت آن را برجسته می‌کند.",
                "against": "{target} را نقد یا رد کرده و با اجرای آن مخالفت می‌کند.",
                "neutral": "اطلاع‌رسانی خبری یا بررسی دوطرفه بدون جهت‌گیری مشخص نسبت به {target} است.",
            },
        },
    },
}

STANCE_COLORS = {
    "FAVOR": "#2E8B57",
    "AGAINST": "#C0392B",
    "NEUTRAL": "#64748B",
}


def inject_theme_css(is_rtl: bool, theme: str = "light"):
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    font_css = (
        "@import url('https://cdn.jsdelivr.net/gh/AmirAbbasVafaee/persian-fonts-cdn@main/css/iran-yekan.css');\n"
        if is_rtl
        else ""
    )
    font_family = (
        "'IranYekan', 'IRANYekan', 'IRANYekanX', 'Tahoma', 'Segoe UI', sans-serif"
        if is_rtl
        else "'Segoe UI', 'Inter', sans-serif"
    )

    if theme == "dark":
        color_scheme = "dark"
        bg_main = "#0B1120"
        bg_sidebar = "#111827"
        bg_surface = "#1E293B"
        bg_input = "#0F172A"
        border_col = "#475569"
        text_main = "#F8FAFC"
        text_muted = "#CBD5E1"
        text_placeholder = "#94A3B8"
        btn_primary = "#3B82F6"
        btn_primary_hover = "#2563EB"
        btn_sec_bg = "#1E293B"
        btn_sec_hover = "#334155"
        code_bg = "#1E293B"
        alert_bg = "#1E293B"
        alert_border = "#475569"
        alert_info_bg = "#1E3A5F"
        alert_success_bg = "#14432A"
        alert_warn_bg = "#4A3512"
        alert_err_bg = "#4C1D24"
        tag_bg = "#334155"
        hover_opt_bg = "#334155"
    else:
        color_scheme = "light"
        bg_main = "#FFFFFF"
        bg_sidebar = "#F1F5F9"
        bg_surface = "#F8FAFC"
        bg_input = "#FFFFFF"
        border_col = "#94A3B8"
        text_main = "#0F172A"
        text_muted = "#334155"
        text_placeholder = "#64748B"
        btn_primary = "#1D4ED8"
        btn_primary_hover = "#1E40AF"
        btn_sec_bg = "#FFFFFF"
        btn_sec_hover = "#E2E8F0"
        code_bg = "#E2E8F0"
        alert_bg = "#E0F2FE"
        alert_border = "#38BDF8"
        alert_info_bg = "#E0F2FE"
        alert_success_bg = "#DCFCE7"
        alert_warn_bg = "#FEF3C7"
        alert_err_bg = "#FEE2E2"
        tag_bg = "#E2E8F0"
        hover_opt_bg = "#E2E8F0"

    st.markdown(
        f"""
        <style>
        {font_css}
        :root {{
            color-scheme: {color_scheme};
            --app-bg: {bg_main};
            --sidebar-bg: {bg_sidebar};
            --surface-bg: {bg_surface};
            --input-bg: {bg_input};
            --border-col: {border_col};
            --text-main: {text_main};
            --text-muted: {text_muted};
            --text-placeholder: {text_placeholder};
        }}
        html, body, [class*="css"], .stApp,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
        .stApp input, .stApp textarea, .stApp button {{
            font-family: {font_family} !important;
        }}
        html, body, .stApp {{
            direction: {direction};
            text-align: {align};
            background-color: var(--app-bg) !important;
            color: var(--text-main) !important;
        }}
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {{
            background-color: var(--app-bg) !important;
            color: var(--text-main) !important;
        }}
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {{
            direction: {direction};
            text-align: {align};
            background-color: var(--sidebar-bg) !important;
            color: var(--text-main) !important;
            border-color: var(--border-col) !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
        .stApp p, .stApp label, .stApp li,
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] label p,
        div[role="radiogroup"] label p {{
            color: var(--text-main) !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stMetricLabel"] p {{
            color: var(--text-muted) !important;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: var(--text-main) !important;
        }}
        .stApp code {{
            background-color: {code_bg} !important;
            color: var(--text-main) !important;
            border: 1px solid var(--border-col);
            border-radius: 4px;
            padding: 1px 5px;
        }}
        div[data-testid="stMetric"] {{
            background-color: var(--surface-bg) !important;
            border: 1px solid var(--border-col) !important;
            border-radius: 10px;
            padding: 12px 16px;
        }}
        /* High-contrast Inputs, Textareas, Selectboxes, Number inputs */
        input, textarea,
        [data-baseweb="input"],
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"],
        [data-baseweb="textarea"] > div,
        [data-baseweb="base-input"],
        [data-baseweb="select"] > div {{
            background-color: var(--input-bg) !important;
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            border-color: var(--border-col) !important;
            caret-color: var(--text-main) !important;
        }}
        input::placeholder,
        textarea::placeholder {{
            color: var(--text-placeholder) !important;
            -webkit-text-fill-color: var(--text-placeholder) !important;
            opacity: 1 !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="select"] svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}
        [data-baseweb="tag"] {{
            background-color: {tag_bg} !important;
            color: var(--text-main) !important;
            border: 1px solid var(--border-col) !important;
        }}
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li,
        [role="listbox"],
        [role="option"] {{
            background-color: var(--input-bg) !important;
            color: var(--text-main) !important;
        }}
        [role="option"]:hover,
        [role="option"][aria-selected="true"] {{
            background-color: {hover_opt_bg} !important;
            color: var(--text-main) !important;
        }}
        [data-testid="stNumberInput"] button {{
            background-color: var(--surface-bg) !important;
            color: var(--text-main) !important;
            border-color: var(--border-col) !important;
        }}
        [data-testid="stNumberInput"] svg {{
            fill: var(--text-main) !important;
        }}
        /* File Uploader & Uploaded File Box */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--surface-bg) !important;
            border: 1.5px dashed var(--border-col) !important;
            color: var(--text-main) !important;
            border-radius: 10px;
        }}
        [data-testid="stFileUploader"] ul,
        [data-testid="stFileUploader"] li,
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploader"] [class*="uploadedFile"] {{
            background-color: var(--surface-bg) !important;
            color: var(--text-main) !important;
            border-radius: 8px !important;
        }}
        [data-testid="stFileUploader"] li {{
            border: 1px solid var(--border-col) !important;
            padding: 6px 12px !important;
            margin-top: 6px !important;
        }}
        [data-testid="stFileUploader"] div,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploader"] strong,
        [data-testid="stFileUploader"] a,
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderFileData"] {{
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
        }}
        [data-testid="stFileUploader"] svg {{
            fill: var(--text-main) !important;
            color: var(--text-main) !important;
        }}
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stFileUploader"] button {{
            background-color: {btn_sec_bg} !important;
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            border: 1px solid var(--border-col) !important;
        }}
        [data-testid="stFileUploaderDeleteBtn"] button {{
            background-color: transparent !important;
            border: none !important;
        }}
        /* Expanders & Alerts */
        [data-testid="stExpander"] {{
            background-color: var(--surface-bg) !important;
            border: 1px solid var(--border-col) !important;
            border-radius: 10px;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-baseweb="notification"] {{
            background-color: {alert_bg} !important;
            border: 1px solid {alert_border} !important;
            border-radius: 10px !important;
            color: var(--text-main) !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
            background-color: {alert_info_bg} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
            background-color: {alert_success_bg} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
            background-color: {alert_warn_bg} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
            background-color: {alert_err_bg} !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] strong,
        [data-testid="stAlert"] b,
        [data-testid="stAlert"] code,
        [data-testid="stAlertContainer"] p,
        [data-testid="stAlertContainer"] div,
        [data-testid="stAlertContainer"] span,
        [data-testid="stAlertContainer"] strong,
        [data-testid="stAlertContainer"] b,
        [data-testid="stAlertContainer"] code {{
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
        }}
        [data-testid="stAlert"] code,
        [data-testid="stAlertContainer"] code {{
            background-color: {code_bg} !important;
        }}
        [data-testid="stAlert"] svg,
        [data-testid="stAlertContainer"] svg {{
            fill: var(--text-main) !important;
            color: var(--text-main) !important;
        }}
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid var(--border-col);
        }}
        .stTabs [data-baseweb="tab"] {{
            color: var(--text-muted) !important;
            background-color: transparent !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--text-main) !important;
            font-weight: 700 !important;
        }}
        /* Buttons */
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {{
            background-color: {btn_primary} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }}
        .stButton > button[kind="primary"] p,
        .stDownloadButton > button[kind="primary"] p,
        button[data-testid="stBaseButton-primary"] p {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {{
            background-color: {btn_primary_hover} !important;
        }}
        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"] {{
            background-color: {btn_sec_bg} !important;
            color: var(--text-main) !important;
            border: 1px solid var(--border-col) !important;
            border-radius: 8px;
            font-weight: 600;
        }}
        .stButton > button[kind="secondary"] p,
        .stDownloadButton > button[kind="secondary"] p,
        button[data-testid="stBaseButton-secondary"] p {{
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: {btn_sec_hover} !important;
        }}
        .stDownloadButton > button {{
            width: 100%;
        }}
        .stance-badge {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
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
        f"<span class='stance-badge' style='background:{bg};color:#FFFFFF;padding:5px 14px;border-radius:16px;"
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
# Sidebar: Language + Theme Switchers + Model + Target & Rubric
# ------------------------------------------------------------------
lang_choice = st.sidebar.radio(
    "Interface Language / زبان برنامه",
    ["English", "فارسی"],
    horizontal=True,
)
lang = "fa" if lang_choice == "فارسی" else "en"
T = TRANSLATIONS[lang]

if "ui_theme" not in st.session_state:
    st.session_state["ui_theme"] = "light"

theme_options = [T["theme_light"], T["theme_dark"]]
theme_idx = 1 if st.session_state["ui_theme"] == "dark" else 0
theme_choice = st.sidebar.radio(
    T["sidebar_theme"],
    theme_options,
    index=theme_idx,
    horizontal=True,
)
ui_theme = "dark" if theme_choice == T["theme_dark"] else "light"
st.session_state["ui_theme"] = ui_theme

inject_theme_css(is_rtl=(lang == "fa"), theme=ui_theme)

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

if "subject_domain" not in st.session_state:
    st.session_state["subject_domain"] = "non_political"

domain_options = [T["domain_non_political"], T["domain_political"]]
domain_idx = 1 if st.session_state["subject_domain"] == "political" else 0
domain_choice = st.sidebar.radio(
    T["domain_label"],
    domain_options,
    index=domain_idx,
    horizontal=True,
)
subject_domain = "political" if domain_choice == T["domain_political"] else "non_political"
st.session_state["subject_domain"] = subject_domain

target_entity = st.sidebar.text_input(
    T["target_label"],
    value="Jensen Huang",
    help=T["target_help"],
)

presets = T["presets_political"] if subject_domain == "political" else T["presets_non_political"]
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
        domain=subject_domain,
        target=target_entity,
        language="Auto-detect (English / Persian / Other languages)",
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

        c_txt, c_id = st.columns(2)
        text_col = c_txt.selectbox(T["text_col_label"], df_loaded.columns, index=default_text_idx)
        id_col_choice = c_id.selectbox(T["id_col_label"], id_options, index=id_select_idx)

        sampling_mode = st.radio(
            T["sampling_mode_label"],
            [T["mode_all"], T["mode_cochran"], T["mode_custom"]],
            horizontal=True,
        )

        sampling_meta: Optional[Dict] = None
        if sampling_mode == T["mode_cochran"]:
            sc1, sc2, sc3 = st.columns(3)
            conf_level = sc1.selectbox(T["cochran_conf_label"], [90, 95, 99], index=1, format_func=lambda x: f"{x}%")
            moe_pct = sc2.selectbox(T["cochran_moe_label"], [3, 5, 7, 10], index=1, format_func=lambda x: f"±{x}%")
            rand_seed = int(sc3.number_input(T["cochran_seed_label"], min_value=0, max_value=99999, value=42))
            coch = cochran_sample_size(
                population_size=len(df_loaded),
                confidence_level=conf_level,
                margin_of_error=moe_pct / 100.0,
            )
            st.info(
                T["cochran_info"].format(
                    n=coch["sample_size"],
                    N=coch["population_size"],
                    red=coch["reduction_pct"],
                    moe=moe_pct,
                    conf=conf_level,
                )
            )
            preview_work_df = df_loaded.sample(n=coch["sample_size"], random_state=rand_seed)
            sampling_meta = {
                "is_cochran": True,
                "sample_n": coch["sample_size"],
                "population_n": coch["population_size"],
                "confidence_level": conf_level,
                "margin_of_error_pct": moe_pct,
            }
        elif sampling_mode == T["mode_custom"]:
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
            if sample_mode == T["sample_random"]:
                preview_work_df = df_loaded.sample(n=n_rows, random_state=42)
            else:
                preview_work_df = df_loaded.head(n_rows)
        else:
            preview_work_df = df_loaded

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
                st.session_state["last_batch_sampling_meta"] = sampling_meta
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

            s_meta = st.session_state.get("last_batch_sampling_meta")
            if s_meta and s_meta.get("is_cochran"):
                st.info(
                    T["cochran_result_note"].format(
                        n=s_meta["sample_n"],
                        N=s_meta["population_n"],
                        conf=s_meta["confidence_level"],
                    )
                )

            vc = res_df["Predicted_Stance"].value_counts()
            m1, m2, m3, m4 = st.columns(4)

            def _fmt_stance_metric(cls_name: str) -> str:
                cnt = int(vc.get(cls_name, 0))
                if s_meta and s_meta.get("is_cochran"):
                    pct, moe = estimate_stance_confidence_interval(
                        cnt,
                        len(res_df),
                        s_meta["population_n"],
                        s_meta["confidence_level"],
                    )
                    return f"{pct:.1f}% ± {moe:.1f}% ({cnt:,})"
                return f"{cnt:,} ({cnt * 100 / max(len(res_df), 1):.1f}%)"

            m1.metric(T["m_favor"], _fmt_stance_metric("FAVOR"))
            m2.metric(T["m_against"], _fmt_stance_metric("AGAINST"))
            m3.metric(T["m_neutral"], _fmt_stance_metric("NEUTRAL"))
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
            "Jensen Huang built NVIDIA into the backbone of modern AI; reinstating him was the only rational call for shareholders and engineers. 🚀"
        )
    if col_ex2.button(T["ex_2"]):
        st.session_state["single_tweet"] = (
            "Reinstating Jensen Huang after only 11 days without finishing an independent governance investigation is a massive failure by the NVIDIA board. 👎"
        )
    if col_ex3.button(T["ex_3"]):
        st.session_state["single_tweet"] = (
            "NVIDIA's board announced today that Jensen Huang will return as CEO with a $1 annual base salary through fiscal 2028."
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
