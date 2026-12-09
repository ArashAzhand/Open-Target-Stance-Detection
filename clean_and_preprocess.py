"""
Arabic Tweet Dataset Cleaning and Preprocessing Pipeline for Stance Detection
Project: Stance Detection on Arabic Tweets about Donald Trump
"""

import os
import sys
import time
import json
import re
import unicodedata
from collections import Counter
import pandas as pd

# -------------------------------------------------------------
# 1. COMPILED REGEX PATTERNS FOR ARABIC & SOCIAL MEDIA CLEANING
# -------------------------------------------------------------
# Arabic Tashkeel (diacritics)
TASHKEEL_RE = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
# Arabic Tatweel (Kashida)
TATWEEL_RE = re.compile(r'\u0640')
# Alif normalization (أ إ آ ٱ -> ا)
ALIF_RE = re.compile(r'[إأآٱ]')
# Taa Marbuta normalization (ة at word end -> ه)
TAA_MARBUTA_RE = re.compile(r'ة\b')
# Yaa / Alif Maqsura normalization (ى at word end -> ي)
YAA_RE = re.compile(r'ى\b')
# Elongation reduction: reduce repeated characters of 3+ to 2
ELONGATION_RE = re.compile(r'(.)\1{2,}')
# URLs
URL_RE = re.compile(r'https?://\S+|www\.\S+')
# Twitter user mentions
MENTION_RE = re.compile(r'@\w+')
# Variation selectors and zero-width characters to strip
ZERO_WIDTH_RE = re.compile(r'[\uFE00-\uFE0F\u200B-\u200D\u200E\u200F\u202A-\u202E]')
# Trump mention pattern (in Arabic and Latin characters)
TRUMP_RE = re.compile(r'ترامب|ترمب|trump', re.IGNORECASE)

# Comprehensive Unicode Emoji Regex
# Covers Regional Indicators (flags), Emoticons, Dingbats, Transport, Pictographs, Supplemental Symbols
EMOJI_TOKEN_RE = re.compile(
    r'('
    r'[\U0001F1E6-\U0001F1FF]{2}'  # Flag pairs
    r'|[\U0001F300-\U0001FAFF]'    # Main emojis
    r'|[\u2600-\u27BF]'            # Dingbats & Misc
    r')'
)

# -------------------------------------------------------------
# 2. DOMAIN EMOJI KNOWLEDGE BASE (POLITICAL, STANCE, SENTIMENT)
# -------------------------------------------------------------
# Detailed mapping: emoji -> (English Tag, Arabic Name, Sentiment Score, Stance Category)
EMOJI_KB = {
    # Geopolitical Flags
    '🇺🇸': ('[FLAG:USA]', 'علم أمريكا', 0.0, 'pro_us'),
    '🇮🇱': ('[FLAG:Israel]', 'علم إسرائيل', 0.0, 'pro_israel'),
    '🇵🇸': ('[FLAG:Palestine]', 'علم فلسطين', 0.0, 'pro_palestine'),
    '🇸🇦': ('[FLAG:Saudi_Arabia]', 'علم السعودية', 0.0, 'pro_saudi'),
    '🇮🇷': ('[FLAG:Iran]', 'علم إيران', 0.0, 'pro_iran'),
    '🇷🇺': ('[FLAG:Russia]', 'علم روسيا', 0.0, 'pro_russia'),
    '🇺🇦': ('[FLAG:Ukraine]', 'علم أوكرانيا', 0.0, 'pro_ukraine'),
    '🇪🇬': ('[FLAG:Egypt]', 'علم مصر', 0.0, 'regional_flag'),
    '🇦🇪': ('[FLAG:UAE]', 'علم الإمارات', 0.0, 'regional_flag'),
    '🇶🇦': ('[FLAG:Qatar]', 'علم قطر', 0.0, 'regional_flag'),
    '🇹🇷': ('[FLAG:Turkey]', 'علم تركيا', 0.0, 'regional_flag'),
    '🇯🇴': ('[FLAG:Jordan]', 'علم الأردن', 0.0, 'regional_flag'),
    '🇱🇧': ('[FLAG:Lebanon]', 'علم لبنان', 0.0, 'regional_flag'),
    '🇸🇾': ('[FLAG:Syria]', 'علم سوريا', 0.0, 'regional_flag'),
    '🇾🇪': ('[FLAG:Yemen]', 'علم اليمن', 0.0, 'regional_flag'),
    '🇮🇶': ('[FLAG:Iraq]', 'علم العراق', 0.0, 'regional_flag'),
    
    # Political Party & Civic Symbols
    '🔴': ('[EMOJI:Red_Circle_Republican]', 'دائرة حمراء (جمهوري/ترامب)', 0.0, 'republican'),
    '🔵': ('[EMOJI:Blue_Circle_Democrat]', 'دائرة زرقاء (ديمقراطي/معارضة)', 0.0, 'democrat'),
    '🗳': ('[EMOJI:Ballot_Box_Voting]', 'صندوق اقتراع (انتخابات/تصويت)', 0.0, 'election'),
    '🏛': ('[EMOJI:Capitol_Government]', 'الكابيتول (الكونغرس/الحكومة)', 0.0, 'civic'),
    '🦅': ('[EMOJI:American_Eagle]', 'النسر الأمريكي (وطنية أمريكية)', 0.2, 'patriotic'),
    '🐘': ('[EMOJI:Republican_Elephant]', 'فيل الحزب الجمهوري', 0.0, 'republican'),
    '🐴': ('[EMOJI:Democrat_Donkey]', 'حمار الحزب الديمقراطي', 0.0, 'democrat'),
    '⚖': ('[EMOJI:Scales_of_Justice]', 'ميزان العدالة (قضاء/محاكم)', 0.0, 'legal'),
    
    # Positive / Favor / Endorsement
    '👍': ('[EMOJI:Thumbs_Up_Favor]', 'إبهام لأعلى (تأييد/إعجاب)', 1.0, 'favor'),
    '👏': ('[EMOJI:Clapping_Hands_Praise]', 'تصفيق (مديح/تأييد)', 0.8, 'favor'),
    '❤️': ('[EMOJI:Red_Heart_Favor]', 'قلب أحمر (محبة/تأييد)', 1.0, 'favor'),
    '❤': ('[EMOJI:Red_Heart_Favor]', 'قلب أحمر (محبة/تأييد)', 1.0, 'favor'),
    '🔥': ('[EMOJI:Fire_Strong]', 'نار (حماس/قوة/اشتعال)', 0.5, 'high_energy'),
    '💪': ('[EMOJI:Flexed_Biceps_Strength]', 'عضلات (قوة/نصر)', 0.8, 'favor'),
    '✌': ('[EMOJI:Victory_Hand]', 'علامة النصر (فوز/تأييد)', 0.8, 'favor'),
    '🏆': ('[EMOJI:Trophy_Winner]', 'كأس فوز (انتصار)', 0.9, 'favor'),
    '✅': ('[EMOJI:Check_Mark_Approved]', 'علامة صح (موافقة/تأييد)', 0.7, 'favor'),
    '⭐': ('[EMOJI:Star_Excellence]', 'نجمة (تميز/إعجاب)', 0.6, 'favor'),
    '🎉': ('[EMOJI:Party_Popper_Celebration]', 'احتفال/فرح', 0.8, 'favor'),
    '😍': ('[EMOJI:Heart_Eyes_Admiration]', 'إعجاب شديد', 1.0, 'favor'),
    '💯': ('[EMOJI:Hundred_Points_Full_Agreement]', 'اتفاق كامل (100%)', 0.9, 'favor'),
    
    # Negative / Against / Mockery
    '👎': ('[EMOJI:Thumbs_Down_Against]', 'إبهام لأسفل (رفض/معارضة)', -1.0, 'against'),
    '🤮': ('[EMOJI:Vomiting_Disgust_Against]', 'تقيؤ (اشمئزاز شديد/معارضة)', -1.0, 'against'),
    '💩': ('[EMOJI:Pile_of_Poo_Derogatory]', 'إهانة وازدراء شديد', -1.0, 'against'),
    '🤡': ('[EMOJI:Clown_Face_Mockery]', 'مهرج (سخرية واستهزاء)', -0.9, 'mockery'),
    '😡': ('[EMOJI:Angry_Face_Against]', 'وجه غاضب (استياء ومعارضة)', -0.8, 'against'),
    '🤬': ('[EMOJI:Cursing_Face_Outrage]', 'شتيمة وغضب شديد', -1.0, 'against'),
    '❌': ('[EMOJI:Cross_Mark_Disapproval]', 'علامة خطأ (رفض واعتراض)', -0.7, 'against'),
    '🛑': ('[EMOJI:Stop_Sign_Cease]', 'علامة توقف (تحذير ورفض)', -0.5, 'against'),
    '🤦': ('[EMOJI:Facepalm_Disappointment]', 'خيبة أمل واستغراب', -0.6, 'against'),
    '🤦‍♂️': ('[EMOJI:Man_Facepalm]', 'خيبة أمل واستغراب', -0.6, 'against'),
    '🤦‍♀️': ('[EMOJI:Woman_Facepalm]', 'خيبة أمل واستغراب', -0.6, 'against'),
    '🤥': ('[EMOJI:Lying_Face_Deception]', 'كذاب (خداع وكذب)', -0.9, 'against'),
    '🤢': ('[EMOJI:Nauseated_Face_Disgust]', 'اشمئزاز واعتراض', -0.8, 'against'),
    '💀': ('[EMOJI:Skull_Doom]', 'جمجمة (هلاك/سخرية قاتلة)', -0.6, 'negative'),
    
    # Irony / Sarcasm / Ambiguity
    '😂': ('[EMOJI:Tears_of_Joy_Laughter]', 'ضحك/سخرية (تهكم)', 0.0, 'mockery'),
    '🤣': ('[EMOJI:ROFL_Heavy_Mockery]', 'ضحك واستهزاء شديد', 0.0, 'mockery'),
    '🤔': ('[EMOJI:Thinking_Face_Doubt]', 'تفكير/تشكيك وتساؤل', 0.0, 'skeptical'),
    '🤷': ('[EMOJI:Shrug_Indifference]', 'حيرة أو عدم مبالاة', 0.0, 'neutral'),
    '🤷‍♂️': ('[EMOJI:Man_Shrug]', 'حيرة أو عدم مبالاة', 0.0, 'neutral'),
    '🤷‍♀️': ('[EMOJI:Woman_Shrug]', 'حيرة أو عدم مبالاة', 0.0, 'neutral'),
    '😐': ('[EMOJI:Neutral_Face]', 'وجه محايد تماماً', 0.0, 'neutral'),
    '👀': ('[EMOJI:Eyes_Watching]', 'مراقبة وترقب', 0.0, 'neutral'),
    
    # News / Urgency / Highlighting
    '🚨': ('[EMOJI:Police_Light_Alert]', 'إنذار عاجل/خبر', 0.0, 'alert'),
    '📌': ('[EMOJI:Pushpin_Important]', 'تثبيت/نقطة مهمة', 0.0, 'highlight'),
    '⚡': ('[EMOJI:Lightning_Urgent]', 'برق/خبر عاجل', 0.0, 'urgent'),
    '💥': ('[EMOJI:Collision_Breaking]', 'انفجار/حدث ضخم', 0.0, 'alert'),
    '📢': ('[EMOJI:Loudspeaker_Announcement]', 'مكبر صوت/إعلان', 0.0, 'announcement'),
}

# -------------------------------------------------------------
# 3. TEXT PROCESSING FUNCTION
# -------------------------------------------------------------
def process_single_tweet(text):
    """
    Cleans raw Arabic tweet text, extracts emojis, transforms them into
    semantic stance tokens, and produces:
    - cleaned_text (pure text without emojis or noisy markup)
    - text_with_emojis (text with expressive semantic emoji tokens)
    - emojis_str (comma-separated emojis)
    - emoji_descriptions (human-readable / LLM-readable description)
    - emoji_score (numerical stance/sentiment polarity [-1, +1])
    - emoji_stance (dominant categorical stance signal)
    """
    if not isinstance(text, str) or not text.strip():
        return '', '', '', '', 0.0, 'none'
    
    emojis_found = []
    descriptions = []
    scores = []
    stances = []
    
    def _emoji_replacer(match):
        raw_e = match.group(0)
        # Strip variation selectors
        clean_e = ZERO_WIDTH_RE.sub('', raw_e)
        if not clean_e:
            return ' '
        
        emojis_found.append(clean_e)
        
        # Check direct or stripped KB
        if clean_e in EMOJI_KB:
            tag, ar_name, score, stance_cat = EMOJI_KB[clean_e]
        elif raw_e in EMOJI_KB:
            tag, ar_name, score, stance_cat = EMOJI_KB[raw_e]
        else:
            # Fallback to unicodedata
            try:
                first_char = clean_e[0]
                uname = unicodedata.name(first_char)
            except Exception:
                uname = 'SYMBOL'
            uname_clean = uname.replace(' ', '_')
            tag = f'[EMOJI:{uname_clean}]'
            ar_name = uname
            
            # Heuristic score & stance
            pos_words = ['HEART', 'SMILE', 'JOY', 'THUMBS_UP', 'CHECK', 'TROPHY', 'STAR', 'CELEBRAT']
            neg_words = ['ANGRY', 'VOMIT', 'SAD', 'THUMBS_DOWN', 'POOP', 'SKULL', 'DISAPPOINT']
            
            if any(w in uname_clean for w in pos_words):
                score = 0.5
                stance_cat = 'favor'
            elif any(w in uname_clean for w in neg_words):
                score = -0.5
                stance_cat = 'against'
            else:
                score = 0.0
                stance_cat = 'neutral'
                
        descriptions.append(f"{clean_e}: {tag} ({ar_name})")
        scores.append(score)
        stances.append(stance_cat)
        return f' {tag} '

    # 1. Substitute emojis with semantic tokens
    text_with_semantics = EMOJI_TOKEN_RE.sub(_emoji_replacer, text)
    
    # 2. Normalize text_with_semantics
    t_sem = URL_RE.sub(' [URL] ', text_with_semantics)
    t_sem = MENTION_RE.sub(' [USER] ', t_sem)
    t_sem = TASHKEEL_RE.sub('', t_sem)
    t_sem = TATWEEL_RE.sub('', t_sem)
    t_sem = ALIF_RE.sub('ا', t_sem)
    t_sem = TAA_MARBUTA_RE.sub('ه', t_sem)
    t_sem = YAA_RE.sub('ي', t_sem)
    t_sem = ELONGATION_RE.sub(r'\1\1', t_sem)
    t_sem = ZERO_WIDTH_RE.sub('', t_sem)
    t_sem = re.sub(r'\s+', ' ', t_sem).strip()
    
    # 3. Create cleaned_text (pure text, without emoji tags)
    t_clean = EMOJI_TOKEN_RE.sub(' ', text)
    t_clean = URL_RE.sub(' [URL] ', t_clean)
    t_clean = MENTION_RE.sub(' [USER] ', t_clean)
    t_clean = TASHKEEL_RE.sub('', t_clean)
    t_clean = TATWEEL_RE.sub('', t_clean)
    t_clean = ALIF_RE.sub('ا', t_clean)
    t_clean = TAA_MARBUTA_RE.sub('ه', t_clean)
    t_clean = YAA_RE.sub('ي', t_clean)
    t_clean = ELONGATION_RE.sub(r'\1\1', t_clean)
    t_clean = ZERO_WIDTH_RE.sub('', t_clean)
    t_clean = re.sub(r'\s+', ' ', t_clean).strip()
    
    # Calculate aggregated emoji stance metrics
    if scores:
        avg_score = round(sum(scores) / len(scores), 3)
    else:
        avg_score = 0.0
        
    dominant_stance = 'none'
    if stances:
        if any(s in ('against', 'mockery') for s in stances) and not any(s == 'favor' for s in stances):
            dominant_stance = 'against_signal'
        elif any(s == 'favor' for s in stances) and not any(s in ('against', 'mockery') for s in stances):
            dominant_stance = 'favor_signal'
        elif 'republican' in stances:
            dominant_stance = 'pro_republican'
        elif 'democrat' in stances:
            dominant_stance = 'pro_democrat'
        elif any(s in ('against', 'mockery') for s in stances) and any(s == 'favor' for s in stances):
            dominant_stance = 'mixed_signals'
        else:
            dominant_stance = 'neutral_or_civic'
            
    emojis_str = ', '.join(emojis_found)
    desc_str = ' | '.join(descriptions)
    
    return t_clean, t_sem, emojis_str, desc_str, avg_score, dominant_stance

# -------------------------------------------------------------
# 4. MAIN BATCH PROCESSING PIPELINE
# -------------------------------------------------------------
def run_pipeline(input_csv='b0cafa3f93880705.csv', 
                 output_csv='cleaned_tweets.csv', 
                 output_parquet='cleaned_tweets.parquet',
                 chunk_size=25000):
    start_time = time.time()
    print("=" * 70)
    print("STARTING DATA CLEANING & PREPROCESSING PIPELINE")
    print(f"Input: {input_csv}")
    print(f"Output CSV: {output_csv}")
    print(f"Output Parquet: {output_parquet}")
    print("=" * 70)

    # Columns to select from raw CSV
    USE_COLS = [
        'tweet_id', 'text', 'gregorian_created_at',
        'likes_count', 'retweets_count', 'hashtags', 'user_mentions',
        'user.name', 'user.user_name', 'user.followers_count', 'user.verified', 'user.location',
        'retweeted_tweet_id', 'retweeted_username',
        'sentiment', 'emotions', 'offensive'
    ]

    total_rows = 0
    total_trump_mentions = 0
    total_retweets = 0
    total_with_emojis = 0
    emoji_frequency = Counter()
    stance_signal_counts = Counter()

    first_chunk = True
    processed_dfs = []

    print("\nReading and processing chunks...")
    for chunk_idx, chunk in enumerate(pd.read_csv(input_csv, usecols=USE_COLS, chunksize=chunk_size, low_memory=False)):
        c_len = len(chunk)
        total_rows += c_len

        # 1. Identify retweets
        is_retweet = chunk['retweeted_tweet_id'].notnull() | chunk['text'].astype(str).str.startswith('RT @')
        total_retweets += is_retweet.sum()

        # 2. Identify Trump mentions
        has_trump = chunk['text'].astype(str).str.contains(TRUMP_RE)
        total_trump_mentions += has_trump.sum()

        # 3. Vectorized/List comprehension processing of tweets
        processed_tuples = [process_single_tweet(t) for t in chunk['text']]
        
        # Unpack results
        c_clean, c_sem, c_em_str, c_em_desc, c_em_score, c_dom_stance = zip(*processed_tuples)

        # Track statistics
        for em_str, stance_sig in zip(c_em_str, c_dom_stance):
            if em_str:
                total_with_emojis += 1
                for e in em_str.split(', '):
                    if e.strip():
                        emoji_frequency[e.strip()] += 1
            stance_signal_counts[stance_sig] += 1

        # Build clean chunk DataFrame
        clean_df = pd.DataFrame({
            'tweet_id': chunk['tweet_id'],
            'created_at': chunk['gregorian_created_at'],
            'user_name': chunk['user.name'],
            'user_screen_name': chunk['user.user_name'],
            'user_followers': chunk['user.followers_count'],
            'user_verified': chunk['user.verified'],
            'user_location': chunk['user.location'],
            'likes_count': chunk['likes_count'],
            'retweets_count': chunk['retweets_count'],
            'hashtags': chunk['hashtags'],
            'user_mentions': chunk['user_mentions'],
            'is_retweet': is_retweet,
            'retweeted_username': chunk['retweeted_username'],
            'mentions_trump': has_trump,
            'raw_text': chunk['text'],
            'cleaned_text': c_clean,
            'text_with_emojis': c_sem,
            'emojis': c_em_str,
            'emoji_descriptions': c_em_desc,
            'emoji_sentiment_score': c_em_score,
            'emoji_stance_signal': c_dom_stance,
            'existing_sentiment': chunk['sentiment'],
            'existing_emotion': chunk['emotions'],
            'existing_offensive': chunk['offensive'],
        })

        # Append to CSV
        mode = 'w' if first_chunk else 'a'
        header = first_chunk
        clean_df.to_csv(output_csv, mode=mode, header=header, index=False, encoding='utf-8-sig')
        
        processed_dfs.append(clean_df)
        first_chunk = False

        print(f"Processed chunk {chunk_idx + 1:2d}: {total_rows:7d} rows so far (Elapsed: {time.time() - start_time:.1f}s)")

    # Concatenate for Parquet export
    print("\nExporting full dataset to Apache Parquet format...")
    full_df = pd.concat(processed_dfs, ignore_index=True)
    full_df.to_parquet(output_parquet, index=False, engine='pyarrow')
    del processed_dfs  # free memory

    elapsed = time.time() - start_time
    input_size_mb = os.path.getsize(input_csv) / (1024 * 1024)
    out_csv_mb = os.path.getsize(output_csv) / (1024 * 1024)
    out_pq_mb = os.path.getsize(output_parquet) / (1024 * 1024)

    summary = {
        'total_rows': total_rows,
        'retweet_count': int(total_retweets),
        'retweet_pct': round(float(total_retweets) / total_rows * 100, 2),
        'trump_mentions': int(total_trump_mentions),
        'trump_mentions_pct': round(float(total_trump_mentions) / total_rows * 100, 2),
        'tweets_with_emojis': int(total_with_emojis),
        'tweets_with_emojis_pct': round(float(total_with_emojis) / total_rows * 100, 2),
        'unique_emojis_found': len(emoji_frequency),
        'top_25_emojis': emoji_frequency.most_common(25),
        'stance_signal_distribution': dict(stance_signal_counts),
        'original_csv_size_mb': round(input_size_mb, 2),
        'cleaned_csv_size_mb': round(out_csv_mb, 2),
        'cleaned_parquet_size_mb': round(out_pq_mb, 2),
        'processing_time_seconds': round(elapsed, 2),
        'throughput_rows_per_sec': round(total_rows / elapsed, 1)
    }

    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Total Rows Processed:       {total_rows:,}")
    print(f"Retweets:                   {total_retweets:,} ({summary['retweet_pct']}%)")
    print(f"Direct Trump Mentions:      {total_trump_mentions:,} ({summary['trump_mentions_pct']}%)")
    print(f"Tweets Containing Emojis:   {total_with_emojis:,} ({summary['tweets_with_emojis_pct']}%)")
    print(f"Unique Emoji Types:         {len(emoji_frequency):,}")
    print(f"Original CSV Size:          {input_size_mb:.2f} MB")
    print(f"Cleaned CSV Size:           {out_csv_mb:.2f} MB")
    print(f"Cleaned Parquet Size:       {out_pq_mb:.2f} MB")
    print(f"Total Time Taken:           {elapsed:.2f} seconds ({summary['throughput_rows_per_sec']} rows/s)")
    print("=" * 70)

    # Save summary stats to json
    with open('preprocessing_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary

if __name__ == '__main__':
    run_pipeline()
