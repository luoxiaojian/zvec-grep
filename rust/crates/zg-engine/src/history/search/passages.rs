//! Stable, non-overlapping spans in the decoded UTF-8 body of a history part.

use std::ops::Range;

use super::Member;
use crate::{EngineError, EngineResult};

pub(super) const MAX_PASSAGE_BYTES: usize = 1024;

impl Member {
    /// Keep short speaker/time headers in the embedding. An arbitrarily large
    /// metadata value cannot consume the entire embedding input.
    pub(super) fn embedding_header(&self, budget: usize) -> String {
        if self.session_block {
            // The block transcript already contains every supplied speaker label.
            return String::new();
        }
        let speaker = self.actor.as_deref().unwrap_or(&self.role);
        let speaker_missing = !self
            .text
            .strip_prefix(speaker)
            .is_some_and(|s| s.starts_with(':'));
        let mut header = self
            .recorded_time
            .as_ref()
            .map_or_else(String::new, |t| format!("[{}] ", t.literal));
        if self.actor.is_some() && speaker != self.role {
            header.push_str(&self.role);
            header.push_str(" | ");
        }
        if speaker_missing {
            header.push_str(speaker);
            header.push_str(": ");
        }
        if header.len() > budget / 3 {
            header.clear();
        }
        header
    }

    pub(super) fn span(&self, range: &Range<usize>) -> Self {
        let mut evidence = self.evidence.clone();
        evidence.byte_start = range.start;
        evidence.byte_end = range.end;
        Self {
            session_block: self.session_block,
            evidence,
            role: self.role.clone(),
            actor: self.actor.clone(),
            recorded_time: self.recorded_time.clone(),
            text: self.text[range.clone()].into(),
            lexical: None,
            vector: None,
            related: None,
            rare_term_peak: None,
            record_cosine: None,
        }
    }
}

pub(super) fn ranges(text: &str, budget: usize) -> EngineResult<Vec<Range<usize>>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = start.saturating_add(budget).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            return Err(EngineError::invalid_argument(
                "embedding input limit cannot fit a UTF-8 character",
            ));
        }
        if end < text.len() {
            let fragment = &text[start..end];
            // Avoid tiny passages. Prefer complete paragraphs, then lines, then words.
            let mid = fragment.len() / 2;
            let boundary = fragment
                .rfind("\n\n")
                .map(|i| i + 2)
                .filter(|&i| i >= mid)
                .or_else(|| fragment.rfind('\n').map(|i| i + 1).filter(|&i| i >= mid))
                .or_else(|| {
                    fragment
                        .char_indices()
                        .rev()
                        .find(|(i, c)| *i >= mid && c.is_whitespace())
                        .map(|(i, c)| i + c.len_utf8())
                });
            if let Some(offset) = boundary {
                end = start + offset;
            }
        }
        ranges.push(start..end);
        start = end;
    }
    Ok(ranges)
}

pub(super) fn lexical_span(member: &Member, query: &str, budget: usize) -> EngineResult<Member> {
    if member.session_block {
        return Ok(member.clone());
    }
    let spans = ranges(&member.text, budget - member.embedding_header(budget).len())?;
    if let [span] = spans.as_slice() {
        return Ok(member.span(span));
    }
    let terms = super::super::store::terms(query);
    // The part is ranked by scope-local BM25. Pick its most relevant source
    // span separately so a keyword at the end of a long tool result can be read.
    let mut best = None;
    let mut best_score = 0;
    for span in spans {
        let words = super::super::store::terms(&member.text[span.clone()]);
        let score: usize = terms
            .keys()
            .filter(|term| words.contains_key(*term))
            .map(String::len)
            .sum();
        if best.is_none() || score > best_score {
            best = Some(span);
            best_score = score;
        }
    }
    Ok(member.span(&best.unwrap_or(0..0)))
}
