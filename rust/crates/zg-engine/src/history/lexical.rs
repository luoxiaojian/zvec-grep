//! Scoped BM25 over zvec scalar posting lists.
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    backend::{Backend, Row},
    events,
    types::{HistoryError, HistoryFilter, HistoryMessage, HistoryResult},
};
// Split Han ideographs independently so a Chinese query can find a phrase
// inside a longer unsegmented turn. Keep alphanumeric terms for other scripts.
pub(super) fn terms(text: &str) -> BTreeMap<String, i64> {
    let mut counts = BTreeMap::new();
    let mut word = String::new();
    let flush = |word: &mut String, counts: &mut BTreeMap<String, i64>| {
        if !word.is_empty() {
            *counts.entry(std::mem::take(word)).or_default() += 1;
        }
    };
    for c in text.chars() {
        if matches!(c as u32, 0x3400..=0x4dbf|0x4e00..=0x9fff|0x20000..=0x2fa1f) {
            flush(&mut word, &mut counts);
            *counts.entry(c.to_string()).or_default() += 1;
        } else if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        } else {
            flush(&mut word, &mut counts);
        }
    }
    flush(&mut word, &mut counts);
    counts
}

// The hash narrows the inverted-index lookup. Exact source terms below
// determine both document frequencies and scores, including hash collisions.
fn term_key(term: &str) -> u32 {
    let bytes = Sha256::digest(term.as_bytes());
    u32::from_le_bytes(bytes[..4].try_into().expect("four digest bytes"))
}

pub(super) fn lexical_rows(msg: &HistoryMessage) -> HistoryResult<Vec<Row>> {
    let revision = msg.revision.to_string();
    let mut rows = Vec::new();
    for part in &msg.parts {
        let counts = terms(&part.text);
        if counts.is_empty() {
            continue;
        }
        let mut keys: Vec<_> = counts.keys().map(|word| term_key(word)).collect();
        keys.sort_unstable();
        keys.dedup();
        rows.push(Row {
            id: events::key(
                "lexical",
                &[&msg.scope, &msg.event_id, &revision, &part.part_id],
            ),
            kind: "lexical".into(),
            scope: msg.scope.clone(),
            branch: Some(msg.branch.clone()),
            event: Some(msg.event_id.clone()),
            revision: Some(msg.revision),
            seq: Some(msg.seq),
            part: Some(part.part_id.clone()),
            session_instance: Some(msg.session_instance.clone()),
            role: Some(msg.role.clone()),
            actor: msg.actor.clone(),
            recorded_ms: msg
                .recorded_time
                .as_ref()
                .and_then(|t| t.normalized_unix_ms),
            source_order: Some(msg.source_order),
            reply_to: msg.reply_to.clone(),
            tool_call_id: msg.tool_call_id.clone(),
            term_count: Some(counts.values().sum()),
            term_keys: keys,
            payload: serde_json::to_string(&counts)?,
            ..Row::default()
        });
    }
    Ok(rows)
}

#[derive(Default)]
pub(super) struct LexicalMatches {
    pub parts: Vec<(HistoryMessage, String, f64)>,
    document_count: f64,
    document_frequencies: HashMap<String, usize>,
}

impl LexicalMatches {
    /// Include terms absent from the visible, filtered corpus in the denominator.
    #[allow(clippy::cast_precision_loss)]
    pub fn query_idfs(&self, query: &str) -> BTreeMap<String, f64> {
        terms(query)
            .into_keys()
            .map(|word| {
                let df = self.document_frequencies.get(&word).copied().unwrap_or(0) as f64;
                let idf = ((self.document_count - df + 0.5) / (df + 0.5)).ln_1p();
                (word, idf)
            })
            .collect()
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn search(
    db: &Backend,
    scope: &str,
    branch: &str,
    snapshot: i64,
    query: &str,
    limit: usize,
    filter: &HistoryFilter,
) -> HistoryResult<LexicalMatches> {
    filter.validate()?;
    events::snapshot(db, scope, branch, Some(snapshot))?;
    let query_terms = terms(query);
    if query_terms.is_empty() || limit == 0 {
        return Ok(LexicalMatches::default());
    }
    // BM25 length and IDF statistics belong to the visible, filtered corpus.
    // The first query reads only metadata; no unrelated message bodies are loaded.
    let stats = events::visible_rows(db, scope, branch, snapshot, filter, "lexical", None)?;
    if stats.is_empty() {
        return Ok(LexicalMatches::default());
    }
    let n = stats.len() as f64;
    let mut total = 0.;
    for row in &stats {
        total += row
            .term_count
            .ok_or_else(|| HistoryError::Storage("missing lexical length".into()))?
            as f64;
    }
    if total <= 0. {
        return Err(HistoryError::Storage("invalid lexical length".into()));
    }
    let mean = total / n;
    let mut ids = HashSet::new();
    let keys: Vec<_> = query_terms
        .keys()
        .map(|term| term_key(term).to_string())
        .collect();
    // zvec permits at most 32 values in one CONTAIN_ANY predicate.
    const MAX_CONTAIN_ANY_VALUES: usize = 32;
    for block in keys.chunks(MAX_CONTAIN_ANY_VALUES) {
        let expr = format!("term_keys CONTAIN_ANY ({})", block.join(","));
        let matches =
            events::visible_rows(db, scope, branch, snapshot, filter, "lexical", Some(&expr))?;
        ids.extend(matches.into_iter().map(|r| r.id));
    }
    let rows = db.get_many(&ids.into_iter().collect::<Vec<_>>())?;
    let mut df = HashMap::<String, usize>::new();
    let mut docs = Vec::with_capacity(rows.len());
    for row in rows.into_values() {
        let counts: BTreeMap<String, i64> = serde_json::from_str(&row.payload)?;
        let matched: Vec<_> = counts
            .into_iter()
            .filter(|(word, _)| query_terms.contains_key(word))
            .collect();
        if matched.is_empty() {
            continue;
        }
        for (word, _) in &matched {
            *df.entry(word.clone()).or_default() += 1;
        }
        docs.push((row, matched));
    }

    let mut ranked = Vec::with_capacity(docs.len());
    for (row, matched) in docs {
        let length = row
            .term_count
            .ok_or_else(|| HistoryError::Storage("missing lexical length".into()))?
            as f64;
        let mut relevance = 0.0;
        for (word, tf) in matched {
            let frequency = df[&word] as f64;
            let idf = (1.0 + (n - frequency + 0.5) / (frequency + 0.5)).ln();
            let tf = tf as f64;
            relevance -= idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / mean));
        }
        let (Some(event), Some(revision), Some(part)) = (row.event, row.revision, row.part) else {
            return Err(HistoryError::Storage(
                "invalid lexical source reference".into(),
            ));
        };
        ranked.push(((event, revision, part), relevance));
    }
    ranked.sort_by(|(ka, va), (kb, vb)| va.total_cmp(vb).then_with(|| ka.cmp(kb)));
    ranked.truncate(limit);
    let ids: Vec<_> = ranked
        .iter()
        .map(|((e, r, _), _)| events::revision_id(scope, e, *r))
        .collect();
    let sources = db.get_many(&ids)?;
    let parts = ranked
        .into_iter()
        .zip(ids)
        .map(|(((_, _, part), relevance), id)| {
            let row = sources
                .get(&id)
                .ok_or_else(|| HistoryError::Storage("missing lexical source".into()))?;
            Ok((
                events::decode_revision(row, branch, snapshot)?,
                part,
                relevance,
            ))
        })
        .collect::<HistoryResult<_>>()?;
    Ok(LexicalMatches {
        parts,
        document_count: n,
        document_frequencies: df,
    })
}
