//! Authoritative, ordered session snapshots stored as length-bounded transcript blocks.
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::store::HistoryStore;
use super::types::{
    EventEnvelope, EventKind, HistoryError, HistoryFilter, HistoryMessage, HistoryPart,
    HistoryResult, HistoryTime,
};
use super::{backend::Backend, events};

pub(crate) const BLOCK_BYTES: usize = 1500;
const PREFIX: &str = "session-block-v1:";

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HistorySessionWrite {
    pub scope: String,
    #[serde(default = "super::types::main_branch")]
    pub branch: String,
    pub session_instance: String,
    pub recorded_time: Option<HistoryTime>,
    pub expected_snapshot: Option<i64>,
    pub turns: Vec<SessionTurn>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SessionTurn {
    pub id: String,
    pub speaker: Option<String>,
    pub text: String,
    pub caption: Option<String>,
}

/// Half-open UTF-8 ranges in both the source field and the rendered block body.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct BlockMember {
    pub turn_id: String,
    pub part: SourcePart,
    pub source_start: usize,
    pub source_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourcePart {
    Body,
    Caption,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct BlockReceipt {
    pub event_id: String,
    pub revision: i64,
    pub members: Vec<BlockMember>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SessionWriteResult {
    pub snapshot: i64,
    pub blocks: Vec<BlockReceipt>,
    pub changed_blocks: usize,
}

#[derive(Default)]
struct Block {
    text: String,
    members: Vec<BlockMember>,
}

impl Block {
    fn render(turn: &SessionTurn) -> Self {
        let mut block = Self::default();
        if let Some(speaker) = turn.speaker.as_deref().filter(|s| !s.is_empty())
            && !turn
                .text
                .strip_prefix(speaker)
                .is_some_and(|rest| rest.starts_with(':'))
        {
            block.text.push_str(speaker);
            block.text.push_str(": ");
        }
        block.field(&turn.id, SourcePart::Body, &turn.text);
        if let Some(caption) = &turn.caption {
            if !turn.text.is_empty() {
                block.text.push(' ');
            }
            block.text.push_str("[image: ");
            block.field(&turn.id, SourcePart::Caption, caption);
            block.text.push(']');
        }
        block
    }

    fn field(&mut self, id: &str, part: SourcePart, value: &str) {
        let start = self.text.len();
        self.text.push_str(value);
        self.members.push(BlockMember {
            turn_id: id.to_owned(),
            part,
            source_start: 0,
            source_end: value.len(),
            byte_start: start,
            byte_end: self.text.len(),
        });
    }

    fn append_slice(&mut self, turn: &Self, slice: Range<usize>) {
        if !self.members.is_empty() || !self.text.is_empty() {
            self.text.push('\n');
        }
        let offset = self.text.len();
        self.text.push_str(&turn.text[slice.clone()]);
        for member in &turn.members {
            let start = member.byte_start.max(slice.start);
            let end = member.byte_end.min(slice.end);
            let empty_here = member.byte_start == member.byte_end
                && (slice.contains(&start) || start == turn.text.len() && start == slice.end);
            if start < end || (start == end && empty_here) {
                self.members.push(BlockMember {
                    turn_id: member.turn_id.clone(),
                    part: member.part,
                    source_start: start - member.byte_start,
                    source_end: end - member.byte_start,
                    byte_start: offset + start - slice.start,
                    byte_end: offset + end - slice.start,
                });
            }
        }
    }
}

fn blocks(turns: &[SessionTurn]) -> HistoryResult<Vec<Block>> {
    let mut ids = HashSet::new();
    let mut blocks = Vec::new();
    let mut current = Block::default();
    for turn in turns {
        if turn.id.trim().is_empty() || !ids.insert(&turn.id) {
            return Err(HistoryError::Invalid(
                "session turn IDs must be nonempty and unique".into(),
            ));
        }
        let line = Block::render(turn);
        if (!current.members.is_empty() || !current.text.is_empty())
            && current.text.len() + 1 + line.text.len() > BLOCK_BYTES
        {
            blocks.push(std::mem::take(&mut current));
        }
        let mut start = 0;
        while line.text.len() - start > BLOCK_BYTES {
            let mut end = start + BLOCK_BYTES;
            while !line.text.is_char_boundary(end) {
                end -= 1;
            }
            // Split exceptionally long turns at a nearby whitespace boundary when possible.
            if let Some((i, c)) = line.text[start..end]
                .char_indices()
                .rev()
                .take_while(|(i, _)| *i >= BLOCK_BYTES / 2)
                .find(|(_, c)| c.is_whitespace())
            {
                end = start + i + c.len_utf8();
            }
            current.append_slice(&line, start..end);
            blocks.push(std::mem::take(&mut current));
            start = end;
        }
        current.append_slice(&line, start..line.text.len());
    }
    if !current.members.is_empty() || !current.text.is_empty() {
        blocks.push(current);
    }
    Ok(blocks)
}

pub(super) fn block_id(branch: &str, session: &str, ordinal: i64) -> String {
    format!(
        "{PREFIX}{}",
        events::key("block", &[branch, session, &ordinal.to_string()])
    )
}

pub(super) fn managed_id(id: &str) -> bool {
    id.strip_prefix(PREFIX).is_some_and(|hash| {
        hash.len() == 64
            && hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

pub(super) fn marker(role: Option<&str>, metadata: &Value) -> bool {
    role == Some("session")
        && metadata["session_block_version"] == 1
        && metadata["members"].is_array()
}

pub(super) fn managed(msg: &HistoryMessage) -> bool {
    managed_id(&msg.event_id) && marker(Some(&msg.role), &msg.metadata)
}

impl HistoryMessage {
    pub(super) fn transcript_speaker(&self) -> &str {
        if managed(self) {
            ""
        } else {
            self.actor.as_deref().unwrap_or(&self.role)
        }
    }
}

pub(super) fn retired(msg: &HistoryMessage) -> bool {
    managed(msg) && msg.parts.is_empty()
}

fn write_event(
    request: &HistorySessionWrite,
    head: i64,
    ordinal: i64,
    id: String,
    revision: Option<i64>,
    parts: Vec<HistoryPart>,
    members: &[BlockMember],
) -> EventEnvelope {
    let key = events::key(
        "apply-session-v1",
        &[&request.branch, &id, &head.to_string()],
    );
    EventEnvelope {
        scope: request.scope.clone(),
        branch: request.branch.clone(),
        kind: if revision.is_some() {
            EventKind::Revise
        } else {
            EventKind::Append
        },
        idempotency_key: key,
        event_id: Some(id),
        expected_revision: revision,
        session_instance: Some(request.session_instance.clone()),
        source_order: Some(ordinal),
        role: Some("session".into()),
        actor: None,
        recorded_time: request.recorded_time.clone(),
        reply_to: None,
        tool_call_id: None,
        parts,
        metadata: json!({"session_block_version":1,"members":members}),
        parent_branch: None,
        fork_seq: None,
        extra: BTreeMap::new(),
    }
}

fn previous_blocks(
    db: &Backend,
    request: &HistorySessionWrite,
    head: i64,
) -> HistoryResult<BTreeMap<i64, HistoryMessage>> {
    let filter = HistoryFilter {
        session_instance: Some(request.session_instance.clone()),
        ..Default::default()
    };
    let mut previous = BTreeMap::new();
    for msg in HistoryStore::load_messages(db, &request.scope, &request.branch, head, &filter)? {
        if !managed(&msg) {
            return Err(HistoryError::Invalid(
                "session contains individual history events; import into a fresh scope or session"
                    .into(),
            ));
        }
        if previous.insert(msg.source_order, msg).is_some() {
            return Err(HistoryError::Storage(
                "duplicate session block ordinal".into(),
            ));
        }
    }
    Ok(previous)
}

pub(crate) fn apply(
    store: &HistoryStore,
    request: &HistorySessionWrite,
) -> HistoryResult<SessionWriteResult> {
    if request.session_instance.trim().is_empty() {
        return Err(HistoryError::Invalid(
            "history session_instance is required".into(),
        ));
    }
    let wanted = blocks(&request.turns)?;
    // The lock covers the read/compare/write, including stale-snapshot and no-op checks.
    let mut db = store.backend()?;
    let head = events::snapshot(&db, &request.scope, &request.branch, None)?;
    let mut previous = previous_blocks(&db, request, head)?;
    let mut result = SessionWriteResult {
        snapshot: head,
        blocks: Vec::new(),
        changed_blocks: 0,
    };
    let mut writes = Vec::new();
    for (i, block) in wanted.into_iter().enumerate() {
        let ordinal = i64::try_from(i)
            .map_err(|_| HistoryError::Invalid("session has too many blocks".into()))?;
        let old = previous.remove(&ordinal);
        let id = old.as_ref().map_or_else(
            || block_id(&request.branch, &request.session_instance, ordinal),
            |msg| msg.event_id.clone(),
        );
        let revision = old.as_ref().map(|m| m.revision);
        let part = HistoryPart {
            part_id: "body".into(),
            kind: "text".into(),
            text: block.text,
            metadata: Value::Null,
            extra: BTreeMap::new(),
        };
        let event = write_event(
            request,
            head,
            ordinal,
            id.clone(),
            revision,
            vec![part],
            &block.members,
        );
        if old.as_ref().is_none_or(|msg| {
            msg.parts != event.parts
                || msg.metadata != event.metadata
                || msg.recorded_time != event.recorded_time
        }) {
            writes.push(event);
        }
        result.blocks.push(BlockReceipt {
            event_id: id,
            revision: revision.unwrap_or_default(),
            members: block.members,
        });
    }
    // Empty-parts revisions retire blocks at this snapshot only. Erase/retract
    // hide all historical versions across branches, so cannot represent a shrink.
    for (ordinal, msg) in previous {
        if !retired(&msg) {
            writes.push(write_event(
                request,
                head,
                ordinal,
                msg.event_id,
                Some(msg.revision),
                vec![],
                &[],
            ));
        }
    }
    if let Some(expected) = request.expected_snapshot
        && (expected < 0 || expected > head || expected != head && !writes.is_empty())
    {
        return Err(HistoryError::Invalid(format!(
            "history snapshot conflict: expected {expected}, current {head}"
        )));
    }
    if !writes.is_empty() {
        result.changed_blocks = writes.len();
        let receipts = events::commit_batch(&mut db, &writes, Some(head))?;
        let mut revisions = BTreeMap::new();
        for receipt in receipts {
            result.snapshot = receipt.visible_seq;
            if let (Some(id), Some(rev)) = (receipt.event_id, receipt.revision) {
                revisions.insert(id, rev);
            }
        }
        for block in &mut result.blocks {
            if let Some(revision) = revisions.get(&block.event_id) {
                block.revision = *revision;
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
