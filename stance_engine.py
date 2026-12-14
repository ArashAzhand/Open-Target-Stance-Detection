"""
Unified Open-Target Multilingual Stance Detection Engine.

Supports:
- Local Ollama server (RTX 3060 laptop / company GPU server, OpenAI-compatible API)
- OpenRouter API (test open-weight models before pulling locally)
- Dynamic target entity, customizable stance definitions/rubrics, and multi-language
  support (English, Persian, Arabic, and other languages).
"""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
import requests

load_dotenv()

CLASSES = ["FAVOR", "AGAINST", "NEUTRAL"]

PERSIAN_TO_STANCE = {
    "همسو": "FAVOR",
    "غیرهمسو": "AGAINST",
    "خنثی یا میانه": "NEUTRAL",
    "موافق": "FAVOR",
    "مخالف": "AGAINST",
    "خنثی": "NEUTRAL",
}
STANCE_TO_PERSIAN = {
    "FAVOR": "همسو",
    "AGAINST": "غیرهمسو",
    "NEUTRAL": "خنثی یا میانه",
}

EMOJI_GLOSS = {
    "🔴": " [Red Circle / Breaking Alert] ",
    "🔵": " [Blue Circle / News Update] ",
    "😂": " [Laughing / Sarcasm or Mockery] ",
    "🤣": " [Rolling Laughing / Strong Mockery] ",
    "🤡": " [Clown / Mockery] ",
    "🤦": " [Facepalm / Disappointment] ",
    "🤮": " [Disgust / Strong Rejection] ",
    "👎": " [Thumbs Down / Opposition] ",
    "👍": " [Thumbs Up / Support] ",
    "👏": " [Applause / Praise] ",
    "❤️": " [Heart / Endorsement] ",
    "🔥": " [Fire / Strong Emotion] ",
    "🚀": " [Rocket / Strong Enthusiasm] ",
    "📈": " [Chart Up / Positive Momentum] ",
    "📉": " [Chart Down / Negative Momentum] ",
    "❌": " [Cross / Rejection] ",
    "✅": " [Checkmark / Approval] ",
    "🤔": " [Thinking / Skeptical] ",
}

OPENROUTER_CANDIDATE_MODELS = [
    "qwen/qwen3.5-9b",
    "google/gemma-3-12b-it",
    "qwen/qwen3-14b",
    "qwen/qwen3-32b",
    "google/gemma-3-4b-it",
    "meta-llama/llama-3.1-8b-instruct",
    "google/gemma-3-27b-it",
]


@dataclass
class StanceConfig:
    backend: str = "ollama"  # "ollama" or "openrouter"
    model: str = "gemma3:12b"
    domain: str = "non_political"  # "non_political" or "political"
    target: str = "Jensen Huang"
    language: str = "Auto-detect (English / Persian / Arabic / Other languages)"
    favor_desc: str = (
        "Supports, praises, defends, justifies, or expresses alignment with {target}, "
        "its policies, leadership, or allies."
    )
    against_desc: str = (
        "Criticizes, opposes, condemns, mocks, or frames {target}, its actions, "
        "leadership, or policies negatively."
    )
    neutral_desc: str = (
        "Objective news reporting, balanced multi-sided summaries, or unrelated discussion "
        "with no clear stance for or against {target}."
    )
    extra_instructions: str = ""
    use_emoji_gloss: bool = True
    translate_to_english: bool = False
    include_reason: bool = True
    reason_language: str = "English"
    api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    max_workers: int = 6
    max_chars: int = 4500


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]+")
_EXCESS_SPACES_RE = re.compile(r"[ \t]{2,}")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_EXTREME_REPEAT_RE = re.compile(r"(.)\1{4,}")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|t\.co/\S+)", flags=re.IGNORECASE)
_RT_PREFIX_RE = re.compile(r"^\s*RT\s+@[A-Za-z0-9_]+:\s*", flags=re.IGNORECASE)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u0640]+")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ALNUM_OR_WORD_RE = re.compile(r"[\w\u0600-\u06FF\u0590-\u05FF]", flags=re.UNICODE)


def sanitize_and_trim_tweet(text, max_chars: int = 4500) -> str:
    """Clean corrupt/noisy tweets and apply smart head+tail trimming for long threads."""
    if text is None:
        return ""
    s = str(text)
    if s.strip().lower() in ("", "nan", "none", "null"):
        return ""
    s = _CONTROL_CHARS_RE.sub("", s)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _EXTREME_REPEAT_RE.sub(r"\1\1\1", s)
    s = _EXCESS_SPACES_RE.sub(" ", s)
    s = _EXCESS_NEWLINES_RE.sub("\n\n", s).strip()
    if len(s) > max_chars:
        head_len = int(max_chars * 0.67)
        tail_len = max_chars - head_len
        s = f"{s[:head_len]}\n\n[...middle section omitted for length...]\n\n{s[-tail_len:]}"
    return s


def preprocess_tweet_for_inference(text, max_chars: int = 4500) -> str:
    """
    Fast token-saving preprocessing before LLM inference:
    - Removes corrupt control chars, zero-width chars, and Arabic tatweel
    - Strips RT @user: prefixes and URLs (which add input tokens without stance signal)
    - Preserves emojis, hashtags, inline mentions, and original language
    """
    s = sanitize_and_trim_tweet(text, max_chars=max_chars)
    if not s:
        return ""
    s = _RT_PREFIX_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _EXCESS_SPACES_RE.sub(" ", s)
    s = _EXCESS_NEWLINES_RE.sub("\n\n", s).strip()
    return s


def is_non_informative_tweet(cleaned_text: str) -> bool:
    """Return True if a cleaned tweet has no meaningful words (e.g., empty or URL-only)."""
    if not cleaned_text:
        return True
    meaningful = _ALNUM_OR_WORD_RE.findall(cleaned_text)
    has_emoji_signal = any(ch in cleaned_text for ch in EMOJI_GLOSS)
    return len(meaningful) < 2 and not has_emoji_signal


def make_dedup_key(cleaned_text: str) -> str:
    """Canonical key for lossless deduplication of identical/near-identical reposts."""
    k = cleaned_text.lower()
    k = _ARABIC_DIACRITICS_RE.sub("", k)
    k = k.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    k = k.replace("ى", "ي").replace("ة", "ه")
    k = re.sub(r"\s+", " ", k).strip()
    return k


def prepare_batch_plan(texts: List, max_chars: int = 4500) -> Dict:
    """
    Preprocess a batch of tweets and build a lossless deduplication plan.

    Empty or URL-only tweets are skipped (assigned NEUTRAL without an LLM call),
    and identical normalized tweets are sent to the LLM only once and mapped back
    to every original row.
    """
    total_rows = len(texts)
    unique_texts: List[str] = []
    key_to_uidx: Dict[str, int] = {}
    row_to_unique_idx: List[int] = []
    skipped_empty_count = 0
    duplicate_count = 0

    for raw in texts:
        cleaned = preprocess_tweet_for_inference(raw, max_chars=max_chars)
        if is_non_informative_tweet(cleaned):
            row_to_unique_idx.append(-1)
            skipped_empty_count += 1
            continue
        key = make_dedup_key(cleaned)
        if key in key_to_uidx:
            row_to_unique_idx.append(key_to_uidx[key])
            duplicate_count += 1
        else:
            uidx = len(unique_texts)
            key_to_uidx[key] = uidx
            unique_texts.append(cleaned)
            row_to_unique_idx.append(uidx)

    saved_calls = skipped_empty_count + duplicate_count
    saved_pct = (saved_calls * 100.0 / total_rows) if total_rows else 0.0
    return {
        "total_rows": total_rows,
        "unique_count": len(unique_texts),
        "unique_texts": unique_texts,
        "row_to_unique_idx": row_to_unique_idx,
        "duplicate_count": duplicate_count,
        "skipped_empty_count": skipped_empty_count,
        "saved_calls": saved_calls,
        "saved_pct": round(saved_pct, 1),
    }


def list_local_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Return locally available Ollama model tags, or empty list if server is offline."""
    try:
        resp = requests.get(
            f"{base_url.rstrip('/')}/api/tags",
            timeout=2.5,
            proxies={"http": None, "https": None},
        )
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return []


def enrich_emojis(text: str) -> str:
    out = str(text)
    for ch, gloss in EMOJI_GLOSS.items():
        if ch in out:
            out = out.replace(ch, f"{ch}{gloss}")
    return out


def normalize_reference_label(val) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    if s in PERSIAN_TO_STANCE:
        return PERSIAN_TO_STANCE[s]
    up = s.upper()
    if up in CLASSES:
        return up
    if up in ("NONE", "NEUTRAL/NONE"):
        return "NEUTRAL"
    return None


def parse_stance_json(raw: str) -> Tuple[str, float, str]:
    txt = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.DOTALL).strip()
    m = re.search(r"\{.*?\}", txt, flags=re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            st = str(d.get("stance", "")).upper().strip()
            if st in CLASSES:
                conf = max(0.0, min(1.0, float(d.get("confidence", 0.5))))
                return st, round(conf, 3), str(d.get("reason", "")).strip()
        except Exception:
            pass
    up = txt.upper()
    for c in CLASSES:
        if re.search(rf"\b{c}\b", up):
            return c, 0.5, txt[:140]
    return "NEUTRAL", 0.0, f"Unparsed output: {txt[:120]}"


class StanceDetector:
    """Open-target stance detector supporting local Ollama and OpenRouter APIs."""

    def __init__(self, cfg: StanceConfig):
        self.cfg = cfg
        self.client: Optional[OpenAI] = None
        if cfg.backend == "openrouter":
            key = cfg.api_key.strip() or os.environ.get("OPENROUTER_API_KEY", "")
            if not key:
                raise ValueError("OpenRouter API key is required for OpenRouter backend.")
            self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)

    def _build_prompt(self, text: str) -> str:
        t = self.cfg.target.strip()
        favor = self.cfg.favor_desc.replace("{target}", t)
        against = self.cfg.against_desc.replace("{target}", t)
        neutral = self.cfg.neutral_desc.replace("{target}", t)
        extra = f"\nAdditional Guidelines: {self.cfg.extra_instructions.strip()}\n" if self.cfg.extra_instructions.strip() else ""
        if self.cfg.include_reason:
            out_spec = (
                f'Return ONLY a valid JSON object with keys: "stance" ("FAVOR", "AGAINST", or "NEUTRAL"), '
                f'"confidence" (float 0.0 to 1.0), and "reason" (concise 1-sentence justification in {self.cfg.reason_language}).'
            )
        else:
            out_spec = (
                'Return ONLY a compact valid JSON object with exactly two keys: '
                '"stance" ("FAVOR", "AGAINST", or "NEUTRAL") and "confidence" (float 0.0 to 1.0). '
                'Do NOT include any explanation or extra text.'
            )
        if self.cfg.domain == "political":
            analyst_role = (
                "You are an expert political analyst performing target-oriented stance detection on social media posts.\n"
            )
            guidance = (
                f"Important: Distinguish STANCE toward '{t}' from general sentiment or journalistic style. "
                f"Pay close attention to lexical framing, partisan cues, sarcasm, emojis, and implicit criticism or endorsement.\n\n"
            )
        else:
            analyst_role = (
                "You are an expert social media and discourse analyst performing target-oriented stance detection on posts.\n"
            )
            guidance = (
                f"Important: Distinguish STANCE toward '{t}' from general sentiment or news reporting style. "
                f"Pay close attention to contextual framing, sarcasm, emojis, and implicit criticism or endorsement.\n\n"
            )
        return (
            f"{analyst_role}"
            f"Input Language: {self.cfg.language}\n"
            f"Target Entity: {t}\n\n"
            f"Stance Rubric:\n"
            f"- FAVOR: {favor}\n"
            f"- AGAINST: {against}\n"
            f"- NEUTRAL: {neutral}\n"
            f"{extra}\n"
            f"{guidance}"
            f"Post:\n\"\"\"\n{text}\n\"\"\"\n\n"
            f"{out_spec}"
        )

    def _chat_once(self, prompt: str, max_tokens: int = 160) -> str:
        if self.cfg.backend == "ollama":
            payload = {
                "model": self.cfg.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "keep_alive": "15m",
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }
            if "qwen3" in self.cfg.model.lower():
                payload["think"] = False
            resp = requests.post(
                f"{self.cfg.ollama_base_url.rstrip('/')}/api/chat",
                json=payload,
                timeout=180,
                proxies={"http": None, "https": None},
            )
            resp.raise_for_status()
            return (resp.json().get("message", {}).get("content", "") or "").strip()

        assert self.client is not None
        kwargs = dict(
            model=self.cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        if "qwen3" in self.cfg.model.lower():
            kwargs["extra_body"] = {"reasoning": {"effort": "none"}}
        resp = self.client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    def predict_one(self, text: str) -> Dict:
        t0 = time.time()
        clean_text = preprocess_tweet_for_inference(text, max_chars=self.cfg.max_chars)
        if is_non_informative_tweet(clean_text):
            return {
                "stance": "NEUTRAL",
                "stance_persian": STANCE_TO_PERSIAN["NEUTRAL"],
                "confidence": 0.0,
                "reason": "Empty or non-informative tweet text.",
                "english_translation": "",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "error": "",
            }
        if self.cfg.use_emoji_gloss:
            clean_text = enrich_emojis(clean_text)

        translated = ""
        work_text = clean_text
        if self.cfg.translate_to_english:
            try:
                tr_prompt = (
                    "Translate the following social media post accurately into English, "
                    "preserving contextual framing, tone, sarcasm, and emojis. Output ONLY the translation.\n\n"
                    f"{clean_text}"
                )
                translated = self._chat_once(tr_prompt, max_tokens=400)
                if translated:
                    work_text = translated
            except Exception:
                translated = ""

        prompt = self._build_prompt(work_text)
        out_tokens = 160 if self.cfg.include_reason else 32
        last_err = None
        for attempt in range(3):
            try:
                raw = self._chat_once(prompt, max_tokens=out_tokens)
                stance, conf, reason = parse_stance_json(raw)
                return {
                    "stance": stance,
                    "stance_persian": STANCE_TO_PERSIAN[stance],
                    "confidence": conf,
                    "reason": reason if self.cfg.include_reason else "",
                    "english_translation": translated,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "error": "",
                }
            except Exception as e:
                last_err = str(e)
                time.sleep(1.0 * (attempt + 1))

        return {
            "stance": "ERROR",
            "stance_persian": "خطا",
            "confidence": 0.0,
            "reason": "",
            "english_translation": translated,
            "latency_ms": round((time.time() - t0) * 1000, 1),
            "error": last_err or "unknown error",
        }

    def predict_batch(
        self,
        texts: List[str],
        progress_cb: Optional[Callable[[int, int], None]] = None,
        deduplicate: bool = True,
    ) -> List[Dict]:
        if not texts:
            return []

        if not deduplicate:
            results: List[Optional[Dict]] = [None] * len(texts)
            workers = max(1, self.cfg.max_workers if self.cfg.backend == "openrouter" else 1)
            done = 0
            if workers == 1:
                for i, tx in enumerate(texts):
                    results[i] = self.predict_one(tx)
                    done += 1
                    if progress_cb:
                        progress_cb(done, len(texts))
            else:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {ex.submit(self.predict_one, tx): i for i, tx in enumerate(texts)}
                    for fut in as_completed(futs):
                        i = futs[fut]
                        results[i] = fut.result()
                        done += 1
                        if progress_cb:
                            progress_cb(done, len(texts))
            return [r for r in results if r is not None]

        # Fast lossless batch plan: skip empty/URL-only rows & infer once per unique tweet
        plan = prepare_batch_plan(texts, max_chars=self.cfg.max_chars)
        unique_texts = plan["unique_texts"]
        total_unique = len(unique_texts)
        unique_results: List[Optional[Dict]] = [None] * total_unique

        workers = max(1, self.cfg.max_workers if self.cfg.backend == "openrouter" else 1)
        done = 0
        if total_unique == 0:
            if progress_cb:
                progress_cb(1, 1)
        elif workers == 1:
            for u_idx, tx in enumerate(unique_texts):
                unique_results[u_idx] = self.predict_one(tx)
                done += 1
                if progress_cb:
                    progress_cb(done, total_unique)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(self.predict_one, tx): u_idx for u_idx, tx in enumerate(unique_texts)}
                for fut in as_completed(futs):
                    u_idx = futs[fut]
                    unique_results[u_idx] = fut.result()
                    done += 1
                    if progress_cb:
                        progress_cb(done, total_unique)

        empty_pred = {
            "stance": "NEUTRAL",
            "stance_persian": STANCE_TO_PERSIAN["NEUTRAL"],
            "confidence": 0.0,
            "reason": "Empty or non-informative tweet text.",
            "english_translation": "",
            "latency_ms": 0.0,
            "error": "",
        }
        mapped: List[Dict] = []
        for u_idx in plan["row_to_unique_idx"]:
            if u_idx == -1:
                mapped.append(dict(empty_pred))
            else:
                pred = unique_results[u_idx]
                mapped.append(dict(pred) if pred is not None else dict(empty_pred))
        return mapped


COCHRAN_Z_SCORES = {
    90: 1.6449,
    95: 1.9600,
    99: 2.5758,
}


def cochran_sample_size(
    population_size: int,
    confidence_level: int = 95,
    margin_of_error: float = 0.05,
    p: float = 0.5,
) -> Dict:
    """
    Calculate statistically representative random sample size using Cochran's formula
    with Finite Population Correction (FPC):
        n0 = (Z^2 * p * (1 - p)) / e^2
        n  = ceil(n0 / (1 + (n0 - 1) / N))
    """
    n_pop = max(int(population_size), 0)
    z = COCHRAN_Z_SCORES.get(int(confidence_level), 1.9600)
    e = max(float(margin_of_error), 0.005)
    p_val = min(max(float(p), 0.01), 0.99)

    if n_pop == 0:
        return {
            "population_size": 0,
            "n0": 0.0,
            "sample_size": 0,
            "confidence_level": int(confidence_level),
            "z_score": z,
            "margin_of_error": e,
            "reduction_pct": 0.0,
        }

    n0 = (z * z * p_val * (1.0 - p_val)) / (e * e)
    n_fpc = n0 / (1.0 + ((n0 - 1.0) / n_pop))
    sample_n = min(n_pop, max(1, int(math.ceil(n_fpc))))
    reduction_pct = (1.0 - sample_n / n_pop) * 100.0
    return {
        "population_size": n_pop,
        "n0": round(n0, 1),
        "sample_size": sample_n,
        "confidence_level": int(confidence_level),
        "z_score": z,
        "margin_of_error": e,
        "reduction_pct": round(reduction_pct, 1),
    }


def estimate_stance_confidence_interval(
    count: int,
    sample_n: int,
    population_n: int,
    confidence_level: int = 95,
) -> Tuple[float, float]:
    """Return (proportion_pct, fpc_margin_of_error_pct) for a sampled stance count."""
    if sample_n <= 0:
        return 0.0, 0.0
    z = COCHRAN_Z_SCORES.get(int(confidence_level), 1.9600)
    p_hat = max(0.0, min(1.0, count / sample_n))
    fpc = (
        math.sqrt(max(0.0, (population_n - sample_n) / max(population_n - 1, 1)))
        if population_n > sample_n
        else 0.0
    )
    se = math.sqrt((p_hat * (1.0 - p_hat)) / sample_n) * fpc
    return round(p_hat * 100.0, 1), round(z * se * 100.0, 1)


def compute_classification_metrics(y_true: List[str], y_pred: List[str]) -> Dict:
    valid = [(t, p) for t, p in zip(y_true, y_pred) if t in CLASSES]
    n = len(valid)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}}
    acc = sum(t == p for t, p in valid) / n
    per_class = {}
    f1s, sups = [], []
    for c in CLASSES:
        tp = sum(t == c and p == c for t, p in valid)
        fp = sum(t != c and p == c for t, p in valid)
        fn = sum(t == c and p != c for t, p in valid)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[c] = {
            "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1),
            "f1": round(f1 * 100, 1),
            "support": sup,
            "predicted": tp + fp,
        }
        f1s.append(f1)
        sups.append(sup)
    macro_f1 = sum(f1s) / len(CLASSES)
    weighted_f1 = sum(f * s for f, s in zip(f1s, sups)) / sum(sups) if sum(sups) else 0.0
    return {
        "n": n,
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "weighted_f1": round(weighted_f1 * 100, 2),
        "per_class": per_class,
    }
