//! Query-local fusion of original passage nominations. Sparse BM25 costs are negative.
use super::Member;
use crate::history::lexical::terms;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum HistoryFusion {
    #[default]
    ReciprocalRank,
    /// Scale each route to [0, 1], then add 0.70 vector, 0.30 lexical and 0.25 related.
    MinMax,
}

impl HistoryFusion {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::ReciprocalRank
    }

    pub(super) fn score(self, members: Vec<Member>, record_percent: u8) -> Vec<(f64, Member)> {
        if self == Self::ReciprocalRank {
            return members
                .into_iter()
                .map(|m| (m.reciprocal_rank_score(), m))
                .collect();
        }
        let routes = |m: &Member| {
            [
                m.lexical.as_ref().map(|x| -x.score),
                m.vector.as_ref().map(|x| x.score),
                m.related.as_ref().map(|x| x.score),
            ]
        };
        let mut ranges = [(f64::INFINITY, f64::NEG_INFINITY); 3];
        for m in &members {
            for (bounds, v) in ranges.iter_mut().zip(routes(m)) {
                if let Some(score) = v {
                    bounds.0 = bounds.0.min(score);
                    bounds.1 = bounds.1.max(score);
                }
            }
        }
        let record_range = (record_percent > 0).then(|| {
            members
                .iter()
                .filter_map(|m| m.record_cosine)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v), hi.max(v))
                })
        });
        let fraction = f64::from(record_percent) / 100.0;
        let normalized = |opt: Option<f64>, (lo, hi): (f64, f64)| {
            opt.map_or(0., |s| if hi > lo { (s - lo) / (hi - lo) } else { 1.0 })
        };
        members
            .into_iter()
            .map(|m| {
                let [lexical, vector, related] = routes(&m);
                let v = normalized(vector, ranges[1]);
                let mut score = (1.0 - 0.70) * normalized(lexical, ranges[0])
                    + 0.70 * v
                    + 0.25 * normalized(related, ranges[2])
                    + 0.10 * m.rare_term_peak.unwrap_or_default();
                if let Some(range) = record_range {
                    score += 0.70 * fraction * (normalized(m.record_cosine, range) - v);
                }
                (score, m)
            })
            .collect()
    }
}

/// The IDF denominator includes all distinct query terms, even ones outside the candidate pool.
/// Examine the exact candidate text so a match elsewhere in its parent cannot boost this span.
pub(super) fn score_rare_terms<'a>(
    members: impl Iterator<Item = &'a mut Member>,
    query_idf: &BTreeMap<String, f64>,
) {
    let max_idf = query_idf.values().copied().fold(0., f64::max);
    for m in members {
        let peak = if max_idf > 0. {
            terms(&m.text)
                .keys()
                .filter_map(|q| query_idf.get(q))
                .copied()
                .fold(0., f64::max)
                / max_idf
        } else {
            0.
        };
        m.rare_term_peak = Some(peak);
    }
}
