//! Budgeted source-event expansion for hosts that already have ranked evidence.
use std::collections::HashMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::{
    search::HistoryHit,
    store::HistoryStore,
    types::{EvidenceRef, HistoryMessage, HistoryTime},
};
use crate::{EngineError, EngineResult};

const MAX_EVENTS: usize = 20;
const MAX_SEEDS: usize = 1000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryContextRequest {
    pub scope: String,
    #[serde(default = "main_branch")]
    pub branch: String,
    pub snapshot: i64,
    /// Evidence from already-returned hits, in their original rank order.
    pub seeds: Vec<EvidenceRef>,
    pub max_bytes: usize,
}

fn main_branch() -> String {
    "main".into()
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssemblyAction {
    WholeEvent,
    SeedSpans,
    ByteBudget,
    EventLimit,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AssemblyDecision {
    pub event_id: String,
    pub revision: i64,
    /// One-based positions in the original hit list, before grouping by event.
    pub seed_ranks: Vec<usize>,
    pub action: AssemblyAction,
    pub remaining_before: usize,
    /// Incremental UTF-8 bytes to deliver every nonempty source part here.
    pub whole_bytes: usize,
    pub delivered: Vec<EvidenceRef>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistoryAssembly {
    pub context: String,
    pub hits: Vec<HistoryHit>,
    pub returned_bytes: usize,
    pub decisions: Vec<AssemblyDecision>,
}

fn prefix(speaker: &str, time: Option<&HistoryTime>, text: &str) -> String {
    let mut prefix = String::new();
    if let Some(time) = time {
        prefix.push('[');
        prefix.push_str(&time.literal);
        prefix.push_str("] ");
    }
    if !speaker.is_empty()
        && !text
            .strip_prefix(speaker)
            .is_some_and(|rest| rest.starts_with(':'))
    {
        prefix.push_str(speaker);
        prefix.push_str(": ");
    }
    prefix
}

pub(super) fn render_hit(speaker: &str, time: Option<&HistoryTime>, text: &str) -> String {
    let mut rendered = prefix(speaker, time, text);
    rendered.push_str(text);
    rendered
}

type RankedSeed<'a> = (usize, &'a EvidenceRef);

fn group_seeds(request: &HistoryContextRequest) -> EngineResult<Vec<Vec<RankedSeed<'_>>>> {
    if request.seeds.len() > MAX_SEEDS {
        return Err(EngineError::invalid_argument(
            "history context accepts at most 1000 seeds",
        ));
    }
    let mut by_event = HashMap::new();
    let mut groups = Vec::<Vec<RankedSeed<'_>>>::new();
    for (index, seed) in request.seeds.iter().enumerate() {
        if seed.scope != request.scope
            || seed.branch != request.branch
            || seed.snapshot != request.snapshot
        {
            return Err(EngineError::invalid_argument(
                "history context seed must match the requested scope, branch and snapshot",
            ));
        }
        let group = *by_event.entry(&seed.event_id).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[group].push((index + 1, seed));
    }
    Ok(groups)
}

/// Return the pieces of a ranked seed that have not already been delivered.
fn uncovered(range: Range<usize>, delivered: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut missing = Vec::new();
    let mut start = range.start;
    for keep in delivered {
        if keep.end <= start {
            continue;
        }
        if keep.start >= range.end {
            break;
        }
        if start < keep.start {
            missing.push(start..keep.start);
        }
        start = start.max(keep.end);
    }
    if start < range.end {
        missing.push(start..range.end);
    }
    missing
}

impl HistoryAssembly {
    fn add(
        &mut self,
        source: &HistoryMessage,
        base: &EvidenceRef,
        part_id: &str,
        range: Range<usize>,
        text: &str,
        max_bytes: usize,
    ) -> bool {
        let speaker = source.transcript_speaker();
        let prefix = prefix(speaker, source.recorded_time.as_ref(), text);
        let separator = usize::from(!self.context.is_empty());
        let bytes = separator
            .saturating_add(prefix.len())
            .saturating_add(text.len());
        if bytes > max_bytes.saturating_sub(self.context.len()) {
            return false;
        }
        if separator > 0 {
            self.context.push('\n');
        }
        self.context.push_str(&prefix);
        self.context.push_str(text);
        self.hits.push(HistoryHit {
            session_block: super::session::managed(source),
            evidence: EvidenceRef {
                part_id: part_id.into(),
                byte_start: range.start,
                byte_end: range.end,
                ..base.clone()
            },
            role: source.role.clone(),
            actor: source.actor.clone(),
            recorded_time: source.recorded_time.clone(),
            text: text.into(),
        });
        true
    }

    fn pack_event(
        &mut self,
        source: &HistoryMessage,
        seeds: &[RankedSeed<'_>],
        max_bytes: usize,
        at_event_limit: bool,
    ) -> EngineResult<bool> {
        let base = seeds[0].1;
        let speaker = source.transcript_speaker();
        let mut parts = HashMap::new();
        let mut whole_bytes: usize = 0;
        for part in source.parts.iter().filter(|p| !p.text.is_empty()) {
            let separator = usize::from(!self.context.is_empty() || !parts.is_empty());
            let prefix = prefix(speaker, source.recorded_time.as_ref(), &part.text);
            whole_bytes = whole_bytes
                .saturating_add(separator)
                .saturating_add(prefix.len())
                .saturating_add(part.text.len());
            parts.insert(&part.part_id, &part.text);
        }
        for (_, seed) in seeds {
            if seed.revision != source.revision {
                return Err(EngineError::not_found(
                    "history context revision unavailable",
                ));
            }
            let text = parts
                .get(&seed.part_id)
                .ok_or_else(|| EngineError::not_found("history context part unavailable"))?;
            if seed.byte_start >= seed.byte_end
                || text.get(seed.byte_start..seed.byte_end).is_none()
            {
                return Err(EngineError::invalid_argument(
                    "history context seed must be a nonempty UTF-8 source range",
                ));
            }
        }

        let before = self.hits.len();
        let remaining_before = max_bytes.saturating_sub(self.context.len());
        let action = if at_event_limit {
            AssemblyAction::EventLimit
        } else if whole_bytes <= remaining_before {
            for part in source.parts.iter().filter(|p| !p.text.is_empty()) {
                self.add(
                    source,
                    base,
                    &part.part_id,
                    0..part.text.len(),
                    &part.text,
                    max_bytes,
                );
            }
            AssemblyAction::WholeEvent
        } else {
            let mut included = HashMap::<&str, Vec<Range<usize>>>::new();
            for (_, seed) in seeds {
                let text = parts[&seed.part_id];
                let intervals = included.entry(&seed.part_id).or_default();
                for range in uncovered(seed.byte_start..seed.byte_end, intervals) {
                    if self.add(
                        source,
                        base,
                        &seed.part_id,
                        range.clone(),
                        &text[range.clone()],
                        max_bytes,
                    ) {
                        intervals.push(range);
                    }
                }
                intervals.sort_unstable_by_key(|r| r.start);
            }
            if self.hits.len() > before {
                AssemblyAction::SeedSpans
            } else {
                AssemblyAction::ByteBudget
            }
        };
        self.decisions.push(AssemblyDecision {
            event_id: source.event_id.clone(),
            revision: source.revision,
            seed_ranks: seeds.iter().map(|(rank, _)| *rank).collect(),
            remaining_before,
            whole_bytes,
            action,
            delivered: self.hits[before..]
                .iter()
                .map(|h| h.evidence.clone())
                .collect(),
        });
        Ok(self.hits.len() > before)
    }
}

pub(crate) fn assemble(
    store: &HistoryStore,
    request: &HistoryContextRequest,
) -> EngineResult<HistoryAssembly> {
    let db = store.backend()?;
    super::events::snapshot(&db, &request.scope, &request.branch, Some(request.snapshot))?;
    let mut answer = HistoryAssembly {
        context: String::new(),
        hits: Vec::new(),
        returned_bytes: 0,
        decisions: Vec::new(),
    };
    let mut count = 0;
    for group in group_seeds(request)? {
        let source = super::events::event(
            &db,
            &request.scope,
            &request.branch,
            request.snapshot,
            &group[0].1.event_id,
        )?;
        if answer.pack_event(&source, &group, request.max_bytes, count == MAX_EVENTS)? {
            count += 1;
        }
    }
    answer.returned_bytes = answer.context.len();
    Ok(answer)
}

#[cfg(test)]
#[path = "assembly_tests.rs"]
mod tests;
