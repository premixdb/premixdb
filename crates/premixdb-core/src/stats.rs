//! Single-pass native Rust text & word statistics and Gopher/C4 heuristic filters.
//!
//! Replaces DataTrove (`DocStats`, `WordStats`, `GopherQualityFilter`, `GopherRepetitionFilter`,
//! `C4QualityFilter`), spaCy, tldextract, regex, and fsspec.

use std::collections::HashMap;

use ahash::{AHashMap, AHashSet};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

use crate::columns::ColumnData;

/// All 16 document and word statistics corresponding to `datatrove.*` fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextStats {
    pub length: i64,
    pub white_space_ratio: Option<f64>,
    pub non_alpha_digit_ratio: Option<f64>,
    pub digit_ratio: Option<f64>,
    pub uppercase_ratio: Option<f64>,
    pub elipsis_ratio: Option<f64>,
    pub punctuation_ratio: Option<f64>,
    pub n_words: i64,
    pub avg_word_length: Option<f64>,
    pub avg_words_per_line: Option<f64>,
    pub short_word_ratio_3: Option<f64>,
    pub long_word_ratio_7: Option<f64>,
    pub type_token_ratio: Option<f64>,
    pub uppercase_word_ratio: Option<f64>,
    pub capitalized_word_ratio: Option<f64>,
    pub stop_word_ratio: Option<f64>,
}

/// All 16 `datatrove.*` field names in canonical order.
pub const STAT_FIELD_NAMES: [&str; 16] = [
    "datatrove.length",
    "datatrove.white_space_ratio",
    "datatrove.non_alpha_digit_ratio",
    "datatrove.digit_ratio",
    "datatrove.uppercase_ratio",
    "datatrove.elipsis_ratio",
    "datatrove.punctuation_ratio",
    "datatrove.n_words",
    "datatrove.avg_word_length",
    "datatrove.avg_words_per_line",
    "datatrove.short_word_ratio_3",
    "datatrove.long_word_ratio_7",
    "datatrove.type_token_ratio",
    "datatrove.uppercase_word_ratio",
    "datatrove.capitalized_word_ratio",
    "datatrove.stop_word_ratio",
];

/// Compute all 16 text and word statistics for a single document in one pass.
pub fn compute_text_stats(text: &str) -> TextStats {
    if text.is_empty() {
        return TextStats {
            length: 0,
            white_space_ratio: None,
            non_alpha_digit_ratio: None,
            digit_ratio: None,
            uppercase_ratio: None,
            elipsis_ratio: None,
            punctuation_ratio: None,
            n_words: 0,
            avg_word_length: None,
            avg_words_per_line: None,
            short_word_ratio_3: None,
            long_word_ratio_7: None,
            type_token_ratio: None,
            uppercase_word_ratio: None,
            capitalized_word_ratio: None,
            stop_word_ratio: None,
        };
    }

    let mut length = 0usize;
    let mut ws = 0usize;
    let mut non_alnum = 0usize;
    let mut digits = 0usize;
    let mut upper = 0usize;
    let mut punct = 0usize;
    let mut ellipsis_chars = 0usize;
    let mut dot_run = 0usize;

    for ch in text.chars() {
        length += 1;
        if ch.is_whitespace() {
            ws += 1;
        }
        if !ch.is_alphabetic() && !ch.is_numeric() {
            non_alnum += 1;
        }
        if ch.is_numeric() {
            digits += 1;
        }
        if ch.is_uppercase() {
            upper += 1;
        }
        if is_punctuation(ch) {
            punct += 1;
        }
        if ch == '.' {
            dot_run += 1;
        } else {
            if dot_run >= 3 {
                ellipsis_chars += (dot_run / 3) * 3;
            }
            dot_run = 0;
            if ch == '…' {
                ellipsis_chars += 1;
            }
        }
    }
    if dot_run >= 3 {
        ellipsis_chars += (dot_run / 3) * 3;
    }

    let len_f = length as f64;
    let white_space_ratio = Some(ws as f64 / len_f);
    let non_alpha_digit_ratio = Some(non_alnum as f64 / len_f);
    let digit_ratio = Some(digits as f64 / len_f);
    let uppercase_ratio = Some(upper as f64 / len_f);
    let elipsis_ratio = Some(ellipsis_chars as f64 / len_f);
    let punctuation_ratio = Some(punct as f64 / len_f);

    if text.trim().is_empty() {
        return TextStats {
            length: length as i64,
            white_space_ratio,
            non_alpha_digit_ratio,
            digit_ratio,
            uppercase_ratio,
            elipsis_ratio,
            punctuation_ratio,
            n_words: 0,
            avg_word_length: None,
            avg_words_per_line: None,
            short_word_ratio_3: None,
            long_word_ratio_7: None,
            type_token_ratio: None,
            uppercase_word_ratio: None,
            capitalized_word_ratio: None,
            stop_word_ratio: None,
        };
    }

    // Word tokenization via UAX #29 word boundaries (skipping pure whitespace), matching spaCy's
    // inclusion of punctuation tokens in DataTrove's WordStats.
    let mut n_words = 0usize;
    let mut word_char_sum = 0usize;
    let mut short_3 = 0usize;
    let mut long_7 = 0usize;
    let mut upper_words = 0usize;
    let mut cap_words = 0usize;
    let mut stop_words = 0usize;
    let mut unique_words: AHashSet<&str> = AHashSet::new();

    for tok in text.split_word_bounds() {
        if tok.chars().all(char::is_whitespace) {
            continue;
        }
        n_words += 1;
        let wlen = tok.chars().count();
        word_char_sum += wlen;
        if wlen <= 3 {
            short_3 += 1;
        }
        if wlen >= 7 {
            long_7 += 1;
        }
        if is_word_upper(tok) {
            upper_words += 1;
        }
        if is_word_title(tok) {
            cap_words += 1;
        }
        if is_english_stopword(tok) {
            stop_words += 1;
        }
        unique_words.insert(tok);
    }

    let line_count = text.lines().count().max(1);
    if n_words == 0 {
        return TextStats {
            length: length as i64,
            white_space_ratio,
            non_alpha_digit_ratio,
            digit_ratio,
            uppercase_ratio,
            elipsis_ratio,
            punctuation_ratio,
            n_words: 0,
            avg_word_length: None,
            avg_words_per_line: None,
            short_word_ratio_3: None,
            long_word_ratio_7: None,
            type_token_ratio: None,
            uppercase_word_ratio: None,
            capitalized_word_ratio: None,
            stop_word_ratio: None,
        };
    }

    let nw_f = n_words as f64;
    TextStats {
        length: length as i64,
        white_space_ratio,
        non_alpha_digit_ratio,
        digit_ratio,
        uppercase_ratio,
        elipsis_ratio,
        punctuation_ratio,
        n_words: n_words as i64,
        avg_word_length: Some(word_char_sum as f64 / nw_f),
        avg_words_per_line: Some(nw_f / line_count as f64),
        short_word_ratio_3: Some(short_3 as f64 / nw_f),
        long_word_ratio_7: Some(long_7 as f64 / nw_f),
        type_token_ratio: Some(unique_words.len() as f64 / nw_f),
        uppercase_word_ratio: Some(upper_words as f64 / nw_f),
        capitalized_word_ratio: Some(cap_words as f64 / nw_f),
        stop_word_ratio: Some(stop_words as f64 / nw_f),
    }
}

/// Compute all 16 `TextStats` in parallel across a slice of documents.
pub fn compute_text_stats_batch(texts: &[String]) -> Vec<TextStats> {
    texts.par_iter().map(|t| compute_text_stats(t)).collect()
}

/// Transpose a batch of `TextStats` into typed `ColumnData` entries keyed by `datatrove.*` field name.
pub fn stats_to_columns(stats: &[TextStats]) -> HashMap<String, ColumnData> {
    let n = stats.len();
    let mut length = Vec::with_capacity(n);
    let mut white_space_ratio = Vec::with_capacity(n);
    let mut non_alpha_digit_ratio = Vec::with_capacity(n);
    let mut digit_ratio = Vec::with_capacity(n);
    let mut uppercase_ratio = Vec::with_capacity(n);
    let mut elipsis_ratio = Vec::with_capacity(n);
    let mut punctuation_ratio = Vec::with_capacity(n);
    let mut n_words = Vec::with_capacity(n);
    let mut avg_word_length = Vec::with_capacity(n);
    let mut avg_words_per_line = Vec::with_capacity(n);
    let mut short_word_ratio_3 = Vec::with_capacity(n);
    let mut long_word_ratio_7 = Vec::with_capacity(n);
    let mut type_token_ratio = Vec::with_capacity(n);
    let mut uppercase_word_ratio = Vec::with_capacity(n);
    let mut capitalized_word_ratio = Vec::with_capacity(n);
    let mut stop_word_ratio = Vec::with_capacity(n);

    for s in stats {
        length.push(Some(s.length));
        white_space_ratio.push(s.white_space_ratio);
        non_alpha_digit_ratio.push(s.non_alpha_digit_ratio);
        digit_ratio.push(s.digit_ratio);
        uppercase_ratio.push(s.uppercase_ratio);
        elipsis_ratio.push(s.elipsis_ratio);
        punctuation_ratio.push(s.punctuation_ratio);
        n_words.push(Some(s.n_words));
        avg_word_length.push(s.avg_word_length);
        avg_words_per_line.push(s.avg_words_per_line);
        short_word_ratio_3.push(s.short_word_ratio_3);
        long_word_ratio_7.push(s.long_word_ratio_7);
        type_token_ratio.push(s.type_token_ratio);
        uppercase_word_ratio.push(s.uppercase_word_ratio);
        capitalized_word_ratio.push(s.capitalized_word_ratio);
        stop_word_ratio.push(s.stop_word_ratio);
    }

    let mut map = HashMap::with_capacity(16);
    map.insert("datatrove.length".into(), ColumnData::Int64(length));
    map.insert(
        "datatrove.white_space_ratio".into(),
        ColumnData::Float64(white_space_ratio),
    );
    map.insert(
        "datatrove.non_alpha_digit_ratio".into(),
        ColumnData::Float64(non_alpha_digit_ratio),
    );
    map.insert(
        "datatrove.digit_ratio".into(),
        ColumnData::Float64(digit_ratio),
    );
    map.insert(
        "datatrove.uppercase_ratio".into(),
        ColumnData::Float64(uppercase_ratio),
    );
    map.insert(
        "datatrove.elipsis_ratio".into(),
        ColumnData::Float64(elipsis_ratio),
    );
    map.insert(
        "datatrove.punctuation_ratio".into(),
        ColumnData::Float64(punctuation_ratio),
    );
    map.insert("datatrove.n_words".into(), ColumnData::Int64(n_words));
    map.insert(
        "datatrove.avg_word_length".into(),
        ColumnData::Float64(avg_word_length),
    );
    map.insert(
        "datatrove.avg_words_per_line".into(),
        ColumnData::Float64(avg_words_per_line),
    );
    map.insert(
        "datatrove.short_word_ratio_3".into(),
        ColumnData::Float64(short_word_ratio_3),
    );
    map.insert(
        "datatrove.long_word_ratio_7".into(),
        ColumnData::Float64(long_word_ratio_7),
    );
    map.insert(
        "datatrove.type_token_ratio".into(),
        ColumnData::Float64(type_token_ratio),
    );
    map.insert(
        "datatrove.uppercase_word_ratio".into(),
        ColumnData::Float64(uppercase_word_ratio),
    );
    map.insert(
        "datatrove.capitalized_word_ratio".into(),
        ColumnData::Float64(capitalized_word_ratio),
    );
    map.insert(
        "datatrove.stop_word_ratio".into(),
        ColumnData::Float64(stop_word_ratio),
    );
    map
}

// ---- Native Gopher Quality + Repetition Heuristics (MassiveWeb Table A1) ----

const GOPHER_STOP_WORDS: &[&str] = &["the", "be", "to", "of", "and", "that", "have", "with"];

/// Apply Gopher / MassiveWeb quality + Table A1 repetition heuristics to a single document.
pub fn gopher_filter_pass(text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }

    // 1. Quality heuristics (GopherQualityFilter).
    let words: Vec<&str> = text
        .split_word_bounds()
        .filter(|w| !w.chars().all(char::is_whitespace))
        .collect();
    let word_count = words.len();
    if !(50..=100_000).contains(&word_count) {
        return false;
    }

    // Exclude pure punctuation tokens for mean word length & non-alpha ratio checks.
    let non_punct_words: Vec<&str> = words
        .iter()
        .copied()
        .filter(|w| !w.chars().all(is_punctuation))
        .collect();
    let alpha_or_word_count = non_punct_words.len();
    if alpha_or_word_count == 0 {
        return false;
    }
    let mean_len = non_punct_words
        .iter()
        .map(|w| w.chars().count())
        .sum::<usize>() as f64
        / alpha_or_word_count as f64;
    if !(3.0..=10.0).contains(&mean_len) {
        return false;
    }

    let hash_count = text.matches('#').count();
    let ellipsis_count = text.matches("...").count() + text.matches('…').count();
    let symbol_ratio = (hash_count + ellipsis_count) as f64 / word_count as f64;
    if symbol_ratio > 0.1 {
        return false;
    }

    let non_alpha_words = words
        .iter()
        .filter(|w| !w.chars().any(char::is_alphabetic))
        .count();
    if (non_alpha_words as f64 / word_count as f64) > 0.8 {
        return false;
    }

    let mut stop_hits = 0usize;
    for w in &words {
        let lower = w.to_lowercase();
        if GOPHER_STOP_WORDS.contains(&lower.as_str()) {
            stop_hits += 1;
            if stop_hits >= 2 {
                break;
            }
        }
    }
    if stop_hits < 2 {
        return false;
    }

    let lines: Vec<&str> = text.lines().collect();
    if !lines.is_empty() {
        let bullet_lines = lines
            .iter()
            .filter(|l| {
                let t = l.trim_start();
                t.starts_with('-') || t.starts_with('•') || t.starts_with('*')
            })
            .count();
        if (bullet_lines as f64 / lines.len() as f64) > 0.9 {
            return false;
        }
        let ellipsis_lines = lines
            .iter()
            .filter(|l| {
                let t = l.trim_end();
                t.ends_with("...") || t.ends_with('…')
            })
            .count();
        if (ellipsis_lines as f64 / lines.len() as f64) > 0.3 {
            return false;
        }
    }

    // 2. Repetition heuristics (GopherRepetitionFilter Table A1).
    let total_chars = text.chars().count().max(1) as f64;

    if lines.len() > 1 {
        let mut line_counts: AHashMap<&str, usize> = AHashMap::new();
        for l in &lines {
            *line_counts.entry(*l).or_insert(0) += 1;
        }
        let dup_lines: usize = line_counts.values().filter(|&&c| c > 1).sum();
        let dup_line_chars: usize = line_counts
            .iter()
            .filter(|&(_, &c)| c > 1)
            .map(|(l, &c)| l.chars().count() * c)
            .sum();
        if (dup_lines as f64 / lines.len() as f64) > 0.3 {
            return false;
        }
        if (dup_line_chars as f64 / total_chars) > 0.2 {
            return false;
        }
    }

    let paras: Vec<&str> = text
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .collect();
    if paras.len() > 1 {
        let mut para_counts: AHashMap<&str, usize> = AHashMap::new();
        for p in &paras {
            *para_counts.entry(*p).or_insert(0) += 1;
        }
        let dup_paras: usize = para_counts.values().filter(|&&c| c > 1).sum();
        let dup_para_chars: usize = para_counts
            .iter()
            .filter(|&(_, &c)| c > 1)
            .map(|(p, &c)| p.chars().count() * c)
            .sum();
        if (dup_paras as f64 / paras.len() as f64) > 0.3 {
            return false;
        }
        if (dup_para_chars as f64 / total_chars) > 0.2 {
            return false;
        }
    }

    let lower_words: Vec<String> = non_punct_words.iter().map(|w| w.to_lowercase()).collect();
    let word_char_total: usize = lower_words
        .iter()
        .map(|w| w.chars().count())
        .sum::<usize>()
        .max(1);

    for (n, threshold) in [(2usize, 0.20f64), (3, 0.18), (4, 0.16)] {
        if lower_words.len() >= n {
            let mut counts: AHashMap<Vec<&str>, usize> = AHashMap::new();
            for win in lower_words.windows(n) {
                let key: Vec<&str> = win.iter().map(String::as_str).collect();
                *counts.entry(key).or_insert(0) += 1;
            }
            let max_chars = counts
                .iter()
                .filter(|&(_, &c)| c > 1)
                .map(|(k, &c)| k.iter().map(|w| w.chars().count()).sum::<usize>() * c)
                .max()
                .unwrap_or(0);
            if (max_chars as f64 / word_char_total as f64) > threshold {
                return false;
            }
        }
    }

    for (n, threshold) in [
        (5usize, 0.15f64),
        (6, 0.14),
        (7, 0.13),
        (8, 0.12),
        (9, 0.11),
        (10, 0.10),
    ] {
        if lower_words.len() >= n {
            let mut counts: AHashMap<Vec<&str>, usize> = AHashMap::new();
            for win in lower_words.windows(n) {
                let key: Vec<&str> = win.iter().map(String::as_str).collect();
                *counts.entry(key).or_insert(0) += 1;
            }
            let mut covered = vec![false; lower_words.len()];
            for (i, win) in lower_words.windows(n).enumerate() {
                let key: Vec<&str> = win.iter().map(String::as_str).collect();
                if counts.get(&key).copied().unwrap_or(0) > 1 {
                    for flag in &mut covered[i..i + n] {
                        *flag = true;
                    }
                }
            }
            let dup_chars: usize = lower_words
                .iter()
                .zip(covered)
                .filter(|&(_, cov)| cov)
                .map(|(w, _)| w.chars().count())
                .sum();
            if (dup_chars as f64 / word_char_total as f64) > threshold {
                return false;
            }
        }
    }

    true
}

/// Apply Gopher quality + repetition heuristics in parallel over a batch of texts.
pub fn gopher_filter_batch(texts: &[String]) -> Vec<bool> {
    texts.par_iter().map(|t| gopher_filter_pass(t)).collect()
}

// ---- Native C4 / T5 Line Cleaning & Quality Filter ----

const C4_POLICY_SUBSTRINGS: &[&str] = &[
    "terms of use",
    "privacy policy",
    "cookie policy",
    "uses cookies",
    "use of cookies",
    "use cookies",
];

/// Clean a document according to T5/C4 §2.2 line & document quality rules.
/// Returns `Some(cleaned_text)` if kept, or `None` if dropped.
pub fn c4_clean_text(
    text: &str,
    min_num_sentences: usize,
    min_words_per_line: usize,
    badwords: Option<&Regex>,
) -> Option<String> {
    if text.trim().is_empty() {
        return None;
    }
    if let Some(re) = badwords
        && re.is_match(text)
    {
        return None;
    }
    if text.contains('{') || text.contains('}') {
        return None;
    }
    let lower_all = text.to_lowercase();
    if lower_all.contains("lorem ipsum") {
        return None;
    }

    let mut kept_lines: Vec<&str> = Vec::new();
    let mut sentence_count = 0usize;

    for raw_line in text.splitlines_like_python() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // Require terminal punctuation (., !, ?, ", ”).
        let Some(last) = line.chars().last() else {
            continue;
        };
        if !matches!(last, '.' | '!' | '?' | '"' | '\u{201D}') {
            continue;
        }
        let lower = line.to_lowercase();
        if lower.contains("javascript") || C4_POLICY_SUBSTRINGS.iter().any(|p| lower.contains(p)) {
            continue;
        }
        let words = line.split_whitespace().count();
        if words < min_words_per_line {
            continue;
        }
        // Count sentence-ending punctuation chunks in the line.
        let line_sentences = count_sentences(line).max(1);
        sentence_count += line_sentences;
        kept_lines.push(line);
    }

    if kept_lines.is_empty() || sentence_count < min_num_sentences {
        return None;
    }
    Some(kept_lines.join("\n"))
}

/// Apply C4/T5 cleaning in parallel over a batch of texts.
pub fn c4_filter_batch(
    texts: &[String],
    min_num_sentences: usize,
    min_words_per_line: usize,
    badwords_pattern: Option<&str>,
) -> Result<Vec<Option<String>>, String> {
    let re = match badwords_pattern {
        Some(pat) if !pat.is_empty() => {
            Some(Regex::new(pat).map_err(|e| format!("invalid badwords regex: {e}"))?)
        }
        _ => None,
    };
    Ok(texts
        .par_iter()
        .map(|t| c4_clean_text(t, min_num_sentences, min_words_per_line, re.as_ref()))
        .collect())
}

trait SplitLinesLikePython {
    fn splitlines_like_python(&self) -> Vec<&str>;
}

impl SplitLinesLikePython for str {
    fn splitlines_like_python(&self) -> Vec<&str> {
        self.lines().collect()
    }
}

fn count_sentences(line: &str) -> usize {
    let mut count = 0usize;
    let mut prev_term = false;
    for ch in line.chars() {
        let is_term = matches!(ch, '.' | '!' | '?');
        if is_term && !prev_term {
            count += 1;
        }
        prev_term = is_term;
    }
    count
}

fn is_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '…' | '—' | '–' | '“' | '”' | '‘' | '’' | '«' | '»' | '•' | '·'
        )
}

fn is_word_upper(word: &str) -> bool {
    let mut has_cased = false;
    for ch in word.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

fn is_word_title(word: &str) -> bool {
    let mut prev_cased = false;
    let mut has_cased = false;
    for ch in word.chars() {
        if ch.is_uppercase() {
            if prev_cased {
                return false;
            }
            prev_cased = true;
            has_cased = true;
        } else if ch.is_lowercase() {
            if !prev_cased {
                return false;
            }
            has_cased = true;
        } else {
            prev_cased = false;
        }
    }
    has_cased && !is_word_upper(word)
}

fn is_english_stopword(word: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "ain",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "couldn",
        "d",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "ll",
        "m",
        "ma",
        "me",
        "mightn",
        "more",
        "most",
        "mustn",
        "my",
        "myself",
        "needn",
        "no",
        "nor",
        "not",
        "now",
        "o",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "shan",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "ve",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won",
        "wouldn",
        "y",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ];
    STOPWORDS.binary_search(&word).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_stats_matches_datatrove_expectations() {
        let paper = "Scientific paper text. ".repeat(30);
        let stats = compute_text_stats(&paper);
        assert_eq!(stats.length, 690);
        assert_eq!(stats.n_words, 120);
        assert_eq!(stats.avg_word_length, Some(5.0));
        assert_eq!(stats.avg_words_per_line, Some(120.0));
        assert_eq!(stats.short_word_ratio_3, Some(0.25));
        assert_eq!(stats.long_word_ratio_7, Some(0.25));
        assert_eq!(stats.capitalized_word_ratio, Some(0.25));

        let empty = compute_text_stats("");
        assert_eq!(empty.length, 0);
        assert_eq!(empty.n_words, 0);
        assert_eq!(empty.white_space_ratio, None);

        let ws = compute_text_stats("   \n\t  ");
        assert_eq!(ws.length, 7);
        assert_eq!(ws.n_words, 0);
        assert_eq!(ws.white_space_ratio, Some(1.0));
        assert_eq!(ws.avg_word_length, None);
    }

    #[test]
    fn gopher_and_c4_heuristics_work_natively() {
        let good = "The researchers mapped distant stars and measured changes in their brightness across \
            several nights. A telescope gathered images while observers compared the signals with \
            earlier records of neighboring galaxies. Careful analysis revealed differences between \
            young clusters and older systems with cooler planets. These findings offer useful \
            evidence about how matter moves through space, why certain patterns persist, and where \
            future instruments might uncover additional details about our universe.";
        assert!(gopher_filter_pass(good));
        assert!(!gopher_filter_pass("A tiny page."));
        assert!(!gopher_filter_pass(
            &"the telescope measured the sky. ".repeat(80)
        ));
        assert!(!gopher_filter_pass(&"# ".repeat(100)));

        let clean = "The telescope reveals distant stars.\nThese observations explain changing brightness.\nOur research uncovers interesting patterns.";
        let noisy = format!("Navigation\n{clean}\nOur privacy policy uses cookies.");
        let bad = Regex::new(r"\bblocked\b").unwrap();
        assert_eq!(
            c4_clean_text(&noisy, 3, 5, Some(&bad)).as_deref(),
            Some(clean)
        );
        assert_eq!(
            c4_clean_text(
                &format!("{clean}\nThis page contains a blocked word."),
                3,
                5,
                Some(&bad)
            ),
            None
        );
        assert_eq!(
            c4_clean_text(
                &format!("{clean}\nHere is some code {{ example."),
                3,
                5,
                Some(&bad)
            ),
            None
        );
    }
}
