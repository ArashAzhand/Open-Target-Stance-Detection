"""
Arabic Target-Oriented Stance Detection Pipeline using MarBERT.

Combines:
1. Arabic Emoji Semantic Gloss Injection (preserving non-verbal stance cues).
2. Stage 1: Fine-tuned MarBERT Sentiment Classifier (Ammar-alhaj-ali/arabic-MARBERT-sentiment).
3. Stage 2a: Base MARBERTv2 Zero-Shot Cloze Stance Scorer (UBC-NLP/MARBERTv2).
4. Stage 2b: Target-Aware Arabic Stance Classifier (alighabusaleh/CLASP-Ar-Arabic-Stance)
   conditioned on MarBERT Sentiment.
"""

import argparse
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if "--online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertForMaskedLM,
)

# Arabic semantic glosses so non-Arabic regex stripping in downstream models preserves emoji cues
EMOJI_ARABIC_GLOSS: Dict[str, str] = {
    "🔴": " رمز الحزب الجمهوري ",
    "🟥": " رمز الحزب الجمهوري ",
    "🔵": " رمز الحزب الديمقراطي ",
    "🟦": " رمز الحزب الديمقراطي ",
    "😂": " ضحك وسخرية واستهزاء ",
    "🤣": " ضحك وسخرية شديدة ",
    "🤮": " اشمئزاز ورفض ",
    "👎": " رفض ومعارضة ",
    "👍": " تأييد وموافقة ",
    "👏": " تصفيق وتشجيع ",
    "❤": " حب وتأييد ",
    "❤️": " حب وتأييد ",
    "🔥": " حماس وتأييد ",
    "🚨": " خبر عاجل وتحذير ",
    "⚠": " تحذير ",
    "⚠️": " تحذير ",
    "❌": " رفض وخطأ ",
    "🛑": " توقف ومعارضة ",
    "✅": " تأكيد ونجاح ",
    "🇺🇸": " علم أمريكا ",
    "🇮🇷": " علم إيران ",
    "🇸🇦": " علم السعودية ",
    "🇵🇸": " علم فلسطين ",
    "🇮🇱": " علم إسرائيل ",
    "📊": " رسم بياني اقتصادي ",
    "🗳": " صندوق اقتراع انتخابات ",
    "🗳️": " صندوق اقتراع انتخابات ",
    "👤": " شخص مرشح ",
    "🏛": " الكونغرس ",
    "🏛️": " الكونغرس ",
}

ARABIC_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
NON_ARABIC_ALNUM_RE = re.compile(r"[^\u0600-\u06FF0-9\s]+")
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
MULTI_SPACE_RE = re.compile(r"\s+")

MARBERT_SENTIMENT_ID = "Ammar-alhaj-ali/arabic-MARBERT-sentiment"
MARBERTV2_ID = "UBC-NLP/MARBERTv2"
CLASP_AR_ID = "alighabusaleh/CLASP-Ar-Arabic-Stance"

CLASP_LABELS = ["AGAINST", "FAVOR", "NEUTRAL"]
CLASP_VERBALIZER = {"AGAINST": "ضد", "FAVOR": "مع", "NEUTRAL": "وسط"}

PERSIAN_TO_STANCE = {
    "همسو": "FAVOR",
    "غیرهمسو": "AGAINST",
    "خنثی یا میانه": "NEUTRAL",
}
STANCE_TO_PERSIAN = {v: k for k, v in PERSIAN_TO_STANCE.items()}


def inject_arabic_emoji_gloss(text: str) -> str:
    """Replace key political/affective emojis with Arabic semantic phrases before cleaning."""
    out = str(text)
    for emoji_char, gloss in EMOJI_ARABIC_GLOSS.items():
        if emoji_char in out:
            out = out.replace(emoji_char, gloss)
    return out


def clean_for_clasp(text: str) -> str:
    """Normalize Arabic tweet text while retaining digits and injected Arabic emoji glosses."""
    t = inject_arabic_emoji_gloss(text)
    t = ARABIC_DIACRITICS_RE.sub("", t)
    t = NON_ARABIC_ALNUM_RE.sub(" ", t)
    t = REPEATED_CHAR_RE.sub(r"\1\1", t)
    return MULTI_SPACE_RE.sub(" ", t).strip()


class MarbertStanceAnalyzer:
    """Two-stage Arabic Stance Analyzer powered by MarBERT and Cloze stance prompting."""

    def __init__(self, device: Optional[str] = None, include_marbertv2_cloze: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.sent_tok = AutoTokenizer.from_pretrained(MARBERT_SENTIMENT_ID)
        self.sent_model = (
            AutoModelForSequenceClassification.from_pretrained(MARBERT_SENTIMENT_ID)
            .to(self.device)
            .eval()
        )

        self.clasp_tok = AutoTokenizer.from_pretrained(CLASP_AR_ID)
        self.clasp_model = BertForMaskedLM.from_pretrained(CLASP_AR_ID).to(self.device).eval()
        self.clasp_token_ids = [
            self.clasp_tok.convert_tokens_to_ids(CLASP_VERBALIZER[lbl]) for lbl in CLASP_LABELS
        ]

        self.include_cloze = include_marbertv2_cloze
        if include_marbertv2_cloze:
            self.mb_tok = AutoTokenizer.from_pretrained(MARBERTV2_ID)
            self.mb_model = AutoModelForMaskedLM.from_pretrained(MARBERTV2_ID).to(self.device).eval()
            self.mb_verb_ids = {
                "FAVOR": [self.mb_tok.encode(w, add_special_tokens=False)[0] for w in ["مؤيد", "داعم", "مع"]],
                "AGAINST": [self.mb_tok.encode(w, add_special_tokens=False)[0] for w in ["معارض", "رافض", "ضد"]],
                "NEUTRAL": [self.mb_tok.encode(w, add_special_tokens=False)[0] for w in ["محايد", "حيادي"]],
            }

    @torch.no_grad()
    def predict_sentiment(self, texts: List[str], batch_size: int = 32) -> List[Tuple[str, Dict[str, float]]]:
        """Run Stage-1 MarBERT Sentiment classification on Arabic texts."""
        enriched = [inject_arabic_emoji_gloss(t) for t in texts]
        results: List[Tuple[str, Dict[str, float]]] = []
        id2label = self.sent_model.config.id2label
        for i in range(0, len(enriched), batch_size):
            enc = self.sent_tok(
                enriched[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(self.device)
            probs = self.sent_model(**enc).logits.softmax(dim=-1).cpu()
            for row_probs in probs:
                idx = int(row_probs.argmax())
                lbl = id2label[idx].capitalize()
                pdict = {id2label[j]: round(float(p), 4) for j, p in enumerate(row_probs)}
                results.append((lbl, pdict))
        return results

    @torch.no_grad()
    def predict_marbertv2_cloze(
        self, texts: List[str], target_ar: str = "دونالد ترامب", batch_size: int = 32
    ) -> List[Tuple[str, Dict[str, float]]]:
        """Zero-shot Cloze stance scoring directly using base UBC-NLP/MARBERTv2."""
        if not self.include_cloze:
            return []
        prompts = [
            f"موقف الكاتب تجاه {target_ar} هو موقف {self.mb_tok.mask_token}. التغريدة: {inject_arabic_emoji_gloss(t)}"
            for t in texts
        ]
        classes = ["FAVOR", "AGAINST", "NEUTRAL"]
        results: List[Tuple[str, Dict[str, float]]] = []
        for i in range(0, len(prompts), batch_size):
            enc = self.mb_tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self.device)
            logits = self.mb_model(**enc).logits
            mask_pos = (enc["input_ids"] == self.mb_tok.mask_token_id).int().argmax(dim=-1)
            for b_idx, mp in enumerate(mask_pos):
                ml = logits[b_idx, mp]
                scores = torch.tensor([ml[self.mb_verb_ids[c]].max() for c in classes])
                probs = F.softmax(scores, dim=-1).cpu()
                pred = classes[int(probs.argmax())]
                pdict = {c.lower(): round(float(p), 4) for c, p in zip(classes, probs)}
                results.append((pred, pdict))
        return results

    @torch.no_grad()
    def predict_clasp_stance(
        self,
        texts: List[str],
        sentiments: List[str],
        target_ar: str = "ترامب",
        batch_size: int = 32,
    ) -> List[Tuple[str, Dict[str, float]]]:
        """Stage-2 target-aware Cloze stance classification conditioned on MarBERT sentiment."""
        prompts = [
            f"Target:{target_ar}\nSentiment:{s}\nStance: {self.clasp_tok.mask_token}\nText: {clean_for_clasp(tx)}"
            for tx, s in zip(texts, sentiments)
        ]
        results: List[Tuple[str, Dict[str, float]]] = []
        for i in range(0, len(prompts), batch_size):
            enc = self.clasp_tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            logits = self.clasp_model(**enc).logits
            mask_pos = (enc["input_ids"] == self.clasp_tok.mask_token_id).int().argmax(dim=-1)
            mask_logits = logits[torch.arange(len(mask_pos), device=self.device), mask_pos][
                :, self.clasp_token_ids
            ]
            probs = F.softmax(mask_logits, dim=-1).cpu()
            for row_probs in probs:
                pred = CLASP_LABELS[int(row_probs.argmax())]
                pdict = {lbl.lower(): round(float(p), 4) for lbl, p in zip(CLASP_LABELS, row_probs)}
                results.append((pred, pdict))
        return results


def run_validation_benchmark(
    sample_csv: str = "kev_validation_sample.csv",
    out_csv: str = "marbert_validation_results.csv",
) -> pd.DataFrame:
    """Evaluate MarBERT pipeline on the curated 12-tweet benchmark and export comparison table."""
    df = pd.read_csv(sample_csv)
    analyzer = MarbertStanceAnalyzer(include_marbertv2_cloze=True)
    print(f"Running MarBERT Stance Pipeline on {len(df)} tweets (device={analyzer.device})...")

    texts = df["arabic_tweet"].tolist()

    t0 = time.time()
    sent_out = analyzer.predict_sentiment(texts)
    sent_ms = round((time.time() - t0) * 1000 / len(df), 2)
    sent_labels = [s[0] for s in sent_out]

    t1 = time.time()
    mb_out = analyzer.predict_marbertv2_cloze(texts, target_ar="دونالد ترامب")
    mb_ms = round((time.time() - t1) * 1000 / len(df), 2)

    t2 = time.time()
    clasp_out = analyzer.predict_clasp_stance(texts, sentiments=sent_labels, target_ar="ترامب")
    clasp_ms = round((time.time() - t2) * 1000 / len(df), 2)

    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        expected = row["kev_stance_choice"]
        s_lbl, s_probs = sent_out[i]
        m_lbl, m_probs = mb_out[i]
        c_lbl, c_probs = clasp_out[i]
        rows.append(
            {
                "sample_id": row["sample_id"],
                "arabic_tweet": row["arabic_tweet"],
                "english_translation": row["english_translation"],
                "emojis": row["emojis"],
                "target": row["target"],
                "expected_stance": expected,
                "marbert_sentiment": s_lbl,
                "marbertv2_cloze_choice": m_lbl,
                "marbertv2_match": m_lbl == expected,
                "marbert_clasp_choice": c_lbl,
                "marbert_clasp_match": c_lbl == expected,
                "clasp_prob_favor": c_probs["favor"],
                "clasp_prob_against": c_probs["against"],
                "clasp_prob_neutral": c_probs["neutral"],
                "sentiment_ms_per_tweet": sent_ms,
                "cloze_ms_per_tweet": mb_ms,
                "clasp_ms_per_tweet": clasp_ms,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    mb_acc = out_df["marbertv2_match"].mean() * 100
    clasp_acc = out_df["marbert_clasp_match"].mean() * 100
    print(f"Saved validation results to {out_csv}")
    print(f"MARBERTv2 Zero-Shot Cloze Accuracy: {mb_acc:.1f}% ({out_df['marbertv2_match'].sum()}/{len(out_df)}) | {mb_ms} ms/tweet")
    print(f"MARBERT-Sent + CLASP-Ar Accuracy:   {clasp_acc:.1f}% ({out_df['marbert_clasp_match'].sum()}/{len(out_df)}) | {sent_ms + clasp_ms:.2f} ms/tweet")
    return out_df


def run_batch_inference(
    input_path: str,
    output_path: str,
    target_ar: str = "ترامب",
    text_col: str = "raw_text",
    batch_size: int = 32,
    limit: Optional[int] = None,
) -> None:
    """Run scalable MarBERT+CLASP-Ar stance inference on CSV or Parquet dataset."""
    df = pd.read_parquet(input_path) if input_path.endswith(".parquet") else pd.read_csv(input_path)
    if limit is not None:
        df = df.head(limit).copy()

    analyzer = MarbertStanceAnalyzer(include_marbertv2_cloze=False)
    texts = df[text_col].astype(str).tolist()
    print(f"Running inference on {len(texts):,} tweets (device={analyzer.device}, batch_size={batch_size})...")

    t0 = time.time()
    sent_out = analyzer.predict_sentiment(texts, batch_size=batch_size)
    sent_labels = [s[0] for s in sent_out]
    clasp_out = analyzer.predict_clasp_stance(texts, sentiments=sent_labels, target_ar=target_ar, batch_size=batch_size)
    elapsed = time.time() - t0

    df["marbert_sentiment"] = sent_labels
    df["stance_choice"] = [c[0] for c in clasp_out]
    df["prob_favor"] = [c[1]["favor"] for c in clasp_out]
    df["prob_against"] = [c[1]["against"] for c in clasp_out]
    df["prob_neutral"] = [c[1]["neutral"] for c in clasp_out]

    if output_path.endswith(".parquet"):
        df.to_parquet(output_path, index=False)
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Completed {len(df):,} tweets in {elapsed:.1f}s ({len(df)/max(elapsed, 1e-6):.1f} tweets/s) -> {output_path}")


def evaluate_jev_excel(
    excel_path: str = "sample-01.xlsx",
    out_csv: str = "sample_01_marbert_results.csv",
    target_ar: str = "إسرائيل",
    batch_size: int = 64,
) -> pd.DataFrame:
    """Evaluate the MarBERT + CLASP-Ar pipeline against Jev Persian-labeled Excel data."""
    df = pd.read_excel(excel_path)
    df["jev_stance"] = df["stance"].astype(str).str.strip().map(PERSIAN_TO_STANCE)
    texts = df["text"].astype(str).tolist()
    y_true = df["jev_stance"].tolist()

    analyzer = MarbertStanceAnalyzer(include_marbertv2_cloze=False)
    sent_out = analyzer.predict_sentiment(texts, batch_size=batch_size)
    sent_labels = [s[0] for s in sent_out]
    clasp_out = analyzer.predict_clasp_stance(
        texts, sentiments=sent_labels, target_ar=target_ar, batch_size=batch_size
    )
    preds = [c[0] for c in clasp_out]

    df["marbert_sentiment"] = sent_labels
    df["marbert_clasp_ar_stance"] = preds
    df["marbert_clasp_ar_persian"] = [STANCE_TO_PERSIAN[c] for c in preds]
    df["clasp_ar_prob_favor"] = [c[1]["favor"] for c in clasp_out]
    df["clasp_ar_prob_against"] = [c[1]["against"] for c in clasp_out]
    df["clasp_ar_prob_neutral"] = [c[1]["neutral"] for c in clasp_out]
    df["match_clasp_ar"] = [t == p for t, p in zip(y_true, preds)]
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    acc = df["match_clasp_ar"].mean() * 100
    print(f"Evaluated {len(df)} rows against Jev labels -> Accuracy: {acc:.2f}% ({df['match_clasp_ar'].sum()}/{len(df)})")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MarBERT Arabic Stance Detection Pipeline")
    parser.add_argument("--mode", choices=["validate", "evaluate-excel", "infer"], default="validate")
    parser.add_argument("--input", default="cleaned_stance_tweets.parquet")
    parser.add_argument("--output", default="marbert_validation_results.csv")
    parser.add_argument("--target", default="ترامب")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--online", action="store_true", help="Allow HF Hub network requests instead of local cache")
    args = parser.parse_args()

    if args.mode == "validate":
        run_validation_benchmark(out_csv=args.output)
    elif args.mode == "evaluate-excel":
        evaluate_jev_excel(
            excel_path=args.input,
            out_csv=args.output,
            target_ar=args.target,
            batch_size=args.batch_size,
        )
    else:
        run_batch_inference(
            input_path=args.input,
            output_path=args.output,
            target_ar=args.target,
            batch_size=args.batch_size,
            limit=args.limit,
        )
