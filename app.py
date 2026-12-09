"""
Bilingual (English / Farsi) Local Stance Detection Application.

Run locally with:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import io
import time
import pandas as pd
import streamlit as st

from stance_engine import (
    CLASSES,
    STANCE_TO_PERSIAN,
    StanceConfig,
    StanceDetector,
    list_local_ollama_models,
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
        "batch_hint": "Upload an Excel (.xlsx), CSV, or Parquet file. Batch mode skips per-tweet explanations for maximum speed.",
        "uploader_label": "Upload Excel (.xlsx), CSV, or Parquet file",
        "loaded_msg": "Loaded **{name}** — `{rows:,}` rows detected.",
        "preview_expander": "Preview Uploaded Data (first 5 rows)",
        "text_col_label": "Tweet Text Column",
        "limit_toggle": "Tag only a subset of rows (for quick testing)",
        "n_rows_label": "Number of rows to tag",
        "sample_mode_label": "Selection method",
        "sample_first": "First N rows",
        "sample_random": "Random sample",
        "start_batch_btn": "Start Tagging",
        "starting_msg": "Initializing local model...",
        "prog_text": "Tagged {done:,} / {total:,} tweets ({pct:.0f}%) — Elapsed: {elapsed}",
        "prog_caption": "Elapsed: **{elapsed}**  |  Est. Remaining: **{eta}**  |  Avg Speed: **{speed:.2f}s / tweet**",
        "done_msg": "Completed tagging **{n:,}** tweets in **{elapsed}** (avg **{speed:.2f}s / tweet**).",
        "batch_err": "Tagging failed: {err}",
        "results_header": "Tagging Results",
        "m_favor": "FAVOR",
        "m_against": "AGAINST",
        "m_neutral": "NEUTRAL",
        "m_conf": "Mean Confidence",
        "m_time": "Total Time",
        "dl_excel": "Download Tagged Excel (.xlsx)",
        "dl_csv": "Download Tagged CSV (.csv)",
        "filter_label": "Filter Results by Stance",
        "empty_upload": "Upload an Excel (.xlsx) or CSV file above to begin.",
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
        "batch_hint": "فایل اکسل (.xlsx)، CSV یا Parquet خود را بارگذاری کنید. در حالت گروهی برای حداکثر سرعت، تنها برچسب و درصد اطمینان تولید می‌شود.",
        "uploader_label": "فایل اکسل (.xlsx)، CSV یا Parquet را انتخاب کنید",
        "loaded_msg": "فایل **{name}** با موفقیت بارگذاری شد — تعداد کل ردیف‌ها: `{rows:,}`",
        "preview_expander": "پیش‌نمایش داده‌های بارگذاری‌شده (۵ ردیف اول)",
        "text_col_label": "ستون متن توییت",
        "limit_toggle": "برچسب‌گذاری تنها بخشی از ردیف‌ها (برای تست سریع)",
        "n_rows_label": "تعداد ردیف برای پردازش",
        "sample_mode_label": "روش انتخاب ردیف‌ها",
        "sample_first": "ردیف‌های ابتدایی",
        "sample_random": "نمونه‌گیری تصادفی",
        "start_batch_btn": "شروع برچسب‌گذاری",
        "starting_msg": "در حال آماده‌سازی مدل محلی...",
        "prog_text": "پردازش {done:,} از {total:,} توییت ({pct:.0f}%) — زمان سپری‌شده: {elapsed}",
        "prog_caption": "زمان سپری‌شده: **{elapsed}**  |  زمان تخمینی باقی‌مانده: **{eta}**  |  میانگین سرعت: **{speed:.2f} ثانیه / توییت**",
        "done_msg": "برچسب‌گذاری **{n:,}** توییت در مدت **{elapsed}** به پایان رسید (میانگین **{speed:.2f} ثانیه** به ازای هر توییت).",
        "batch_err": "خطا در اجرای پردازش گروهی: {err}",
        "results_header": "نتایج برچسب‌گذاری",
        "m_favor": "همسو (FAVOR)",
        "m_against": "غیرهمسو (AGAINST)",
        "m_neutral": "خنثی یا میانه",
        "m_conf": "میانگین اطمینان",
        "m_time": "زمان کل اجرا",
        "dl_excel": "دانلود خروجی اکسل (.xlsx)",
        "dl_csv": "دانلود خروجی CSV (.csv)",
        "filter_label": "فیلتر نتایج بر اساس موضع‌گیری",
        "empty_upload": "برای شروع، فایل اکسل (.xlsx) یا CSV خود را در کادر بالا بارگذاری کنید.",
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


def load_uploaded_dataframe(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    return pd.read_csv(uploaded_file)


def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="stance_results")
    return buf.getvalue()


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
# TAB 1 (PRIMARY): Batch Excel / CSV Tagging (Fast No-Reason Mode)
# ------------------------------------------------------------------
with tab_batch:
    st.subheader(T["batch_header"])
    st.caption(T["batch_hint"])

    uploaded = st.file_uploader(
        T["uploader_label"],
        type=["xlsx", "xls", "csv", "parquet"],
    )

    if uploaded is not None:
        df_loaded = load_uploaded_dataframe(uploaded)
        st.success(T["loaded_msg"].format(name=uploaded.name, rows=len(df_loaded)))

        with st.expander(T["preview_expander"], expanded=False):
            st.dataframe(df_loaded.head(5), use_container_width=True)

        default_text_col = 0
        for cand in ["text", "raw_text", "arabic_tweet", "cleaned_text", "text_with_emojis"]:
            if cand in df_loaded.columns:
                default_text_col = list(df_loaded.columns).index(cand)
                break

        c_col, c_lim = st.columns([2, 2])
        text_col = c_col.selectbox(T["text_col_label"], df_loaded.columns, index=default_text_col)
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

        if st.button(T["start_batch_btn"], type="primary"):
            if use_limit and sample_mode == T["sample_random"]:
                work_df = df_loaded.sample(n=n_rows, random_state=42).copy()
            else:
                work_df = df_loaded.head(n_rows).copy()

            try:
                # Batch mode disables per-tweet reasoning for 2x-3x faster throughput
                detector = StanceDetector(make_config(include_reason=False))
                t_start = time.perf_counter()
                prog = st.progress(0.0, text=T["starting_msg"])
                status_txt = st.empty()

                def on_prog(done, total):
                    elapsed = time.perf_counter() - t_start
                    avg_per_item = elapsed / max(done, 1)
                    eta = avg_per_item * (total - done)
                    prog.progress(
                        done / total,
                        text=T["prog_text"].format(
                            done=done,
                            total=total,
                            pct=done * 100 / total,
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

                preds = detector.predict_batch(work_df[text_col].tolist(), progress_cb=on_prog)
                total_elapsed = time.perf_counter() - t_start
                prog.empty()
                status_txt.empty()

                work_df["target_entity"] = target_entity
                work_df["predicted_stance"] = [p["stance"] for p in preds]
                work_df["predicted_stance_persian"] = [p["stance_persian"] for p in preds]
                work_df["predicted_confidence"] = [p["confidence"] for p in preds]

                st.session_state["last_batch_df"] = work_df
                st.session_state["last_batch_elapsed_sec"] = total_elapsed
                avg_sec = total_elapsed / max(len(work_df), 1)
                st.success(
                    T["done_msg"].format(
                        n=len(work_df),
                        elapsed=format_duration(total_elapsed, lang),
                        speed=avg_sec,
                    )
                )
            except Exception as e:
                st.error(T["batch_err"].format(err=e))

        if "last_batch_df" in st.session_state:
            res_df = st.session_state["last_batch_df"]
            batch_elapsed = st.session_state.get("last_batch_elapsed_sec", 0.0)
            st.markdown(f"### {T['results_header']}")

            vc = res_df["predicted_stance"].value_counts()
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(T["m_favor"], f"{vc.get('FAVOR', 0)} ({vc.get('FAVOR', 0)*100/len(res_df):.1f}%)")
            m2.metric(T["m_against"], f"{vc.get('AGAINST', 0)} ({vc.get('AGAINST', 0)*100/len(res_df):.1f}%)")
            m3.metric(T["m_neutral"], f"{vc.get('NEUTRAL', 0)} ({vc.get('NEUTRAL', 0)*100/len(res_df):.1f}%)")
            m4.metric(T["m_conf"], f"{res_df['predicted_confidence'].mean():.2f}")
            m5.metric(T["m_time"], format_duration(batch_elapsed, lang))

            # Download buttons prominently right below KPIs
            d1, d2 = st.columns(2)
            safe_target = target_entity.strip().replace(" ", "_") or "target"
            d1.download_button(
                T["dl_excel"],
                data=df_to_excel_bytes(res_df),
                file_name=f"stance_{safe_target}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
            d2.download_button(
                T["dl_csv"],
                data=res_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"stance_{safe_target}.csv",
                mime="text/csv",
            )

            st.bar_chart(vc.reindex(CLASSES, fill_value=0))

            filter_st = st.multiselect(T["filter_label"], CLASSES + ["ERROR"], default=CLASSES)
            st.dataframe(res_df[res_df["predicted_stance"].isin(filter_st)], use_container_width=True)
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
