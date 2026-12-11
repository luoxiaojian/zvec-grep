//! Revision and branch semantics shared by native history writers and readers.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    backend::{Backend, Row, eq},
    store::lexical_rows,
    types::{
        EventEnvelope, EventKind, ExtraFields, HistoryError, HistoryFilter, HistoryMessage,
        HistoryPart, HistoryResult, HistoryTime, WriteReceipt,
    },
};

/// Length prefixes allow any source identifier to participate in a native ASCII PK.
pub(super) fn key(kind: &str, components: &[&str]) -> String {
    let mut hash = Sha256::new();
    for part in std::iter::once(kind).chain(components.iter().copied()) {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part.as_bytes());
    }
    hex::encode(hash.finalize())
}

pub(super) fn revision_id(scope: &str, event: &str, revision: i64) -> String {
    key("revision", &[scope, event, &revision.to_string()])
}

pub(super) fn event_state_id(scope: &str, event: &str) -> String {
    key("event", &[scope, event])
}

pub(super) fn scope_row(scope: &str, head: i64) -> Row {
    Row {
        id: key("scope", &[scope]),
        kind: "scope".into(),
        scope: scope.into(),
        seq: Some(head),
        ..Row::default()
    }
}

pub(super) fn branch_row(
    scope: &str,
    name: &str,
    parent: &str,
    fork_seq: i64,
    created: i64,
) -> Row {
    Row {
        id: key("branch", &[scope, name]),
        kind: "branch".into(),
        scope: scope.into(),
        branch: Some(name.into()),
        revision: Some(fork_seq),
        seq: Some(created),
        // JSON encoding makes the parent reversible even if its name contains NUL.
        payload: serde_json::Value::String(parent.into()).to_string(),
        ..Row::default()
    }
}

pub(super) fn event_row(scope: &str, event: &str, latest_revision: i64, hidden: i64) -> Row {
    Row {
        id: event_state_id(scope, event),
        kind: "event".into(),
        scope: scope.into(),
        event: Some(event.into()),
        revision: Some(latest_revision),
        seq: Some(hidden),
        ..Row::default()
    }
}

// Fields used in native predicates live on the row. Retain variable source structures,
// attachments and original spellings separately for lossless readback.
#[derive(Serialize, Deserialize)]
struct SourceContent {
    recorded_time: Option<HistoryTime>,
    parts: Vec<HistoryPart>,
    metadata: Value,
    extra: ExtraFields,
}

pub(super) fn revision_row(msg: &HistoryMessage) -> HistoryResult<Row> {
    let mut recorded_time = msg.recorded_time.clone();
    let recorded_ms = recorded_time
        .as_mut()
        .and_then(|t| t.normalized_unix_ms.take());
    Ok(Row {
        id: revision_id(&msg.scope, &msg.event_id, msg.revision),
        kind: "revision".into(),
        scope: msg.scope.clone(),
        branch: Some(msg.branch.clone()),
        event: Some(msg.event_id.clone()),
        revision: Some(msg.revision),
        seq: Some(msg.seq),
        session_instance: Some(msg.session_instance.clone()),
        role: Some(msg.role.clone()),
        actor: msg.actor.clone(),
        recorded_ms,
        reply_to: msg.reply_to.clone(),
        tool_call_id: msg.tool_call_id.clone(),
        source_order: Some(msg.source_order),
        payload: serde_json::to_string(&SourceContent {
            recorded_time,
            parts: msg.parts.clone(),
            metadata: msg.metadata.clone(),
            extra: msg.extra.clone(),
        })?,
        ..Row::default()
    })
}

pub(super) fn decode_revision(
    row: &Row,
    branch: &str,
    snapshot: i64,
) -> HistoryResult<HistoryMessage> {
    let mut body: SourceContent = serde_json::from_str(&row.payload)?;
    if let Some(time) = &mut body.recorded_time {
        time.normalized_unix_ms = row.recorded_ms;
    }
    Ok(HistoryMessage {
        scope: row.scope.clone(),
        branch: branch.into(),
        snapshot,
        event_id: row.event.clone().ok_or_else(unavailable)?,
        revision: row.revision.ok_or_else(unavailable)?,
        seq: row.seq.ok_or_else(unavailable)?,
        session_instance: row.session_instance.clone().ok_or_else(unavailable)?,
        source_order: row.source_order.ok_or_else(unavailable)?,
        role: row.role.clone().ok_or_else(unavailable)?,
        actor: row.actor.clone(),
        recorded_time: body.recorded_time,
        reply_to: row.reply_to.clone(),
        tool_call_id: row.tool_call_id.clone(),
        parts: body.parts,
        metadata: body.metadata,
        extra: body.extra,
    })
}

pub(super) fn receipt_row(
    idempotency_key: &str,
    digest: &[u8],
    receipt: &WriteReceipt,
) -> HistoryResult<Row> {
    if digest.len() != 32 {
        return Err(HistoryError::Invalid(
            "invalid history receipt digest".into(),
        ));
    }
    Ok(Row {
        id: key("receipt", &[&receipt.scope, idempotency_key]),
        kind: "receipt".into(),
        scope: receipt.scope.clone(),
        branch: Some(receipt.branch.clone()),
        event: receipt.event_id.clone(),
        revision: receipt.revision,
        seq: Some(receipt.visible_seq),
        payload: hex::encode(digest),
        ..Row::default()
    })
}

fn unavailable() -> HistoryError {
    HistoryError::Unavailable("history evidence unavailable".into())
}

fn required<'a>(value: Option<&'a str>, field: &str) -> HistoryResult<&'a str> {
    value
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| HistoryError::Invalid(format!("history {field} is required")))
}

// Validation during a batch sees earlier staged writes. Readers use exactly the same
// snapshot and ancestry rules against committed rows.
trait Lookup {
    fn get_row(&self, id: &str) -> HistoryResult<Option<Row>>;

    fn checked_snapshot(
        &self,
        scope: &str,
        branch: &str,
        cutoff: Option<i64>,
    ) -> HistoryResult<i64> {
        required(Some(scope), "scope")?;
        required(Some(branch), "branch")?;
        let head = self
            .get_row(&key("scope", &[scope]))?
            .map_or(Ok(0), |r| r.seq.ok_or_else(unavailable))?;
        let seq = cutoff.unwrap_or(head);
        if seq < 0 || seq > head {
            return Err(HistoryError::Invalid(
                "history snapshot outside known sequence".into(),
            ));
        }
        if branch != "main" {
            let record = self.get_row(&key("branch", &[scope, branch]))?;
            if record
                .and_then(|r| r.seq)
                .is_none_or(|created| created > seq)
            {
                return Err(HistoryError::Unavailable(
                    "history branch unavailable at snapshot".into(),
                ));
            }
        }
        Ok(seq)
    }

    fn ancestry(
        &self,
        scope: &str,
        branch: &str,
        cutoff: i64,
    ) -> HistoryResult<Vec<(String, i64)>> {
        let mut current = branch.to_owned();
        let mut limit = self.checked_snapshot(scope, branch, Some(cutoff))?;
        let mut ancestors = Vec::new();
        let mut seen = HashSet::new();
        loop {
            ancestors.push((current.clone(), limit));
            if current == "main" {
                return Ok(ancestors);
            }
            if !seen.insert(current.clone()) {
                return Err(HistoryError::Invalid(
                    "history branch ancestry contains a cycle".into(),
                ));
            }
            let row = self
                .get_row(&key("branch", &[scope, &current]))?
                .ok_or_else(unavailable)?;
            limit = limit.min(row.revision.ok_or_else(unavailable)?);
            current = serde_json::from_str(&row.payload)?;
        }
    }
}

impl Lookup for Backend {
    fn get_row(&self, id: &str) -> HistoryResult<Option<Row>> {
        self.get(id)
    }
}

pub(super) fn snapshot(
    db: &Backend,
    scope: &str,
    branch: &str,
    cutoff: Option<i64>,
) -> HistoryResult<i64> {
    db.checked_snapshot(scope, branch, cutoff)
}

fn lineage_filter(scope: &str, kind: &str, ancestry: &[(String, i64)]) -> String {
    let branches = ancestry
        .iter()
        .map(|(name, limit)| format!("({} AND seq <= {limit})", eq("branch", name)))
        .collect::<Vec<_>>()
        .join(" OR ");
    format!(
        "{} AND {} AND ({branches})",
        eq("scope", scope),
        eq("kind", kind)
    )
}

fn event_predicate(events: &[&str]) -> String {
    events
        .iter()
        .map(|id| eq("event", id))
        .collect::<Vec<_>>()
        .join(" OR ")
}

// Resolve winners using metadata only, including superseding revisions that fail the
// user's scalar filter. Otherwise a corrected actor/time could resurrect an old match.
fn latest_revisions(
    db: &Backend,
    lineage: &str,
    events: &[&str],
) -> HistoryResult<HashMap<String, i64>> {
    let mut latest = HashMap::new();
    for group in events.chunks(64) {
        let filter = format!("{lineage} AND ({})", event_predicate(group));
        for row in db.query_meta(&filter)? {
            let revision = row.revision.ok_or_else(unavailable)?;
            let id = row.event.ok_or_else(unavailable)?;
            latest
                .entry(id)
                .and_modify(|v: &mut i64| *v = (*v).max(revision))
                .or_insert(revision);
        }
    }
    Ok(latest)
}

pub(super) fn visible_rows(
    db: &Backend,
    scope: &str,
    branch: &str,
    snapshot: i64,
    filter: &HistoryFilter,
    kind: &str,
    extra: Option<&str>,
) -> HistoryResult<Vec<Row>> {
    filter.validate()?;
    let ancestry = db.ancestry(scope, branch, snapshot)?;
    let mut conditions = vec![lineage_filter(scope, kind, &ancestry)];
    conditions.extend(filter.predicates());
    if let Some(extra) = extra {
        conditions.push(format!("({extra})"));
    }
    let candidates = db.query_meta(&conditions.join(" AND "))?;
    let mut matched = BTreeMap::<&str, i64>::new();
    for row in &candidates {
        let event = row.event.as_deref().ok_or_else(unavailable)?;
        let revision = row.revision.ok_or_else(unavailable)?;
        matched
            .entry(event)
            .and_modify(|v| *v = (*v).max(revision))
            .or_insert(revision);
    }
    let ids: Vec<_> = matched.keys().map(|id| event_state_id(scope, id)).collect();
    let states = db.get_many(&ids)?;
    let mut winners = HashMap::new();
    let mut unresolved = Vec::new();
    for (event, matched_revision) in matched {
        let state = states
            .get(&event_state_id(scope, event))
            .ok_or_else(unavailable)?;
        if state.seq != Some(0) {
            continue;
        }
        if state.revision == Some(matched_revision)
            || (kind == "revision" && extra.is_none() && *filter == HistoryFilter::default())
        {
            winners.insert(event.to_owned(), matched_revision);
        } else {
            unresolved.push(event);
        }
    }
    if !unresolved.is_empty() {
        winners.extend(latest_revisions(
            db,
            &lineage_filter(scope, "revision", &ancestry),
            &unresolved,
        )?);
    }
    Ok(candidates
        .into_iter()
        .filter(|row| row.event.as_ref().and_then(|e| winners.get(e)).copied() == row.revision)
        .collect())
}

pub(super) fn verify_revisions(
    db: &Backend,
    scope: &str,
    branch: &str,
    snapshot: i64,
    revisions: &[(String, i64)],
) -> HistoryResult<()> {
    let ancestry = db.ancestry(scope, branch, snapshot)?;
    let ids = revisions
        .iter()
        .map(|(event, _)| event.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let states = db.get_many(
        &ids.iter()
            .map(|event| event_state_id(scope, event))
            .collect::<Vec<_>>(),
    )?;
    if ids.iter().any(|event| {
        states
            .get(&event_state_id(scope, event))
            .and_then(|r| r.seq)
            != Some(0)
    }) {
        return Err(unavailable());
    }
    let latest = latest_revisions(db, &lineage_filter(scope, "revision", &ancestry), &ids)?;
    if revisions
        .iter()
        .any(|(event, rev)| latest.get(event) != Some(rev))
    {
        return Err(unavailable());
    }
    Ok(())
}

pub(super) fn event(
    db: &Backend,
    scope: &str,
    branch: &str,
    snapshot: i64,
    id: &str,
) -> HistoryResult<HistoryMessage> {
    let rows = visible_rows(
        db,
        scope,
        branch,
        snapshot,
        &HistoryFilter::default(),
        "revision",
        Some(&eq("event", id)),
    )?;
    let row = rows.first().ok_or_else(unavailable)?;
    let full = db.get(&row.id)?.ok_or_else(unavailable)?;
    let message = decode_revision(&full, branch, snapshot)?;
    if super::session::retired(&message) {
        return Err(unavailable());
    }
    Ok(message)
}

struct PendingRevision {
    branch: String,
    seq: i64,
    revision: i64,
}

struct Batch<'a> {
    db: &'a mut Backend,
    puts: BTreeMap<String, Row>,
    initial: HashMap<String, Option<Row>>,
    deletes: BTreeSet<String>,
    // Revision numbers, source branches and sequences suffice for validating writes.
    // Keep this event-local index to avoid scanning a whole batch on every correction.
    revisions: HashMap<(String, String), Vec<PendingRevision>>,
    source_rows: HashMap<(String, String), Vec<String>>,
    checked_raw_sessions: HashSet<(String, String, String)>,
}

impl Lookup for Batch<'_> {
    fn get_row(&self, id: &str) -> HistoryResult<Option<Row>> {
        if let Some(row) = self.puts.get(id) {
            return Ok(Some(row.clone()));
        }
        if self.deletes.contains(id) {
            return Ok(None);
        }
        if let Some(row) = self.initial.get(id) {
            return Ok(row.clone());
        }
        self.db.get(id)
    }
}

impl Batch<'_> {
    fn put(&mut self, row: Row) {
        self.deletes.remove(&row.id);
        self.puts.insert(row.id.clone(), row);
    }

    fn put_source(&mut self, scope: &str, event: &str, row: Row) {
        self.source_rows
            .entry((scope.into(), event.into()))
            .or_default()
            .push(row.id.clone());
        self.put(row);
    }

    fn expected(&self, input: &EventEnvelope, event: &str, head: i64) -> HistoryResult<i64> {
        let expected = input.expected_revision.ok_or_else(|| {
            HistoryError::Invalid("history update requires expected_revision".into())
        })?;
        let ancestry = self.ancestry(&input.scope, &input.branch, head)?;
        let filter = format!(
            "{} AND {}",
            lineage_filter(&input.scope, "revision", &ancestry),
            eq("event", event)
        );
        let mut winner = self
            .db
            .query_meta(&filter)?
            .into_iter()
            .filter(|r| !self.deletes.contains(&r.id))
            .filter_map(|r| r.revision)
            .max();
        if let Some(revisions) = self.revisions.get(&(input.scope.clone(), event.into())) {
            for pending in revisions {
                if ancestry
                    .iter()
                    .any(|(b, cutoff)| b == &pending.branch && pending.seq <= *cutoff)
                {
                    winner = winner.max(Some(pending.revision));
                }
            }
        }
        let current = winner.ok_or_else(unavailable)?;
        if current != expected {
            return Err(HistoryError::Invalid("history revision conflict".into()));
        }
        Ok(current)
    }

    // Reject accidental message/block mixing through the low-level event API.
    // A raw import pays one prefetched identity lookup per distinct session on
    // main. Only a matching block identity needs the full lineage lookup.
    fn check_raw_session(&mut self, input: &EventEnvelope, head: i64) -> HistoryResult<()> {
        let Some(session) = &input.session_instance else {
            return Ok(());
        };
        let key = (input.scope.clone(), input.branch.clone(), session.clone());
        if !self.checked_raw_sessions.insert(key) {
            return Ok(());
        }
        let ancestry = self.ancestry(&input.scope, &input.branch, head)?;
        for (branch, cutoff) in &ancestry {
            let first = super::session::block_id(branch, session, 0);
            if self
                .get_row(&event_state_id(&input.scope, &first))?
                .is_none()
            {
                continue;
            }
            // A parent may have first imported this session after the fork.
            let filter = format!(
                "{} AND {} AND {}",
                lineage_filter(&input.scope, "revision", &[(branch.clone(), *cutoff)]),
                eq("role", "session"),
                eq("session_instance", session)
            );
            for row in self.db.query_meta(&filter)? {
                if row.event.as_deref().is_some_and(super::session::managed_id) {
                    let full = self.db.get(&row.id)?.ok_or_else(unavailable)?;
                    if super::session::managed(&decode_revision(&full, branch, *cutoff)?) {
                        return Err(HistoryError::Invalid(
                            "session is managed by apply-session; submit its ordered transcript"
                                .into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn check_raw_source(
        &mut self,
        input: &EventEnvelope,
        id: &str,
        head: i64,
    ) -> HistoryResult<()> {
        if !matches!(input.kind, EventKind::Append | EventKind::Revise) {
            return Ok(());
        }
        if super::session::managed_id(id) {
            // Before the session API, source IDs were unrestricted. A previously
            // stored plain event keeps its namespace, revisions and retry receipts.
            let original = self.get_row(&revision_id(&input.scope, id, 1))?;
            let legacy = original
                .as_ref()
                .map(|r| decode_revision(r, &input.branch, head))
                .transpose()?
                .is_some_and(|m| !super::session::managed(&m));
            if !legacy || super::session::marker(input.role.as_deref(), &input.metadata) {
                return Err(HistoryError::Invalid(
                    "session block IDs are reserved for apply-session".into(),
                ));
            }
        }
        self.check_raw_session(input, head)
    }

    fn mutate_source(
        &mut self,
        input: &EventEnvelope,
        id: &str,
        head: i64,
        seq: i64,
    ) -> HistoryResult<i64> {
        let existing = self.get_row(&event_state_id(&input.scope, id))?;
        if input.kind == EventKind::Append && input.expected_revision.is_some() {
            return Err(HistoryError::Invalid(
                "history append does not take expected_revision".into(),
            ));
        }
        let revision = match input.kind {
            EventKind::Append if existing.is_none() => 1,
            EventKind::Append => {
                return Err(HistoryError::Invalid(
                    "history event ID already exists".into(),
                ));
            }
            EventKind::Revise => {
                self.expected(input, id, head)?;
                let state = existing
                    .filter(|r| r.seq == Some(0))
                    .ok_or_else(unavailable)?;
                state
                    .revision
                    .and_then(|n| n.checked_add(1))
                    .ok_or_else(|| HistoryError::Invalid("history revision exhausted".into()))?
            }
            EventKind::Retract | EventKind::Erase => {
                let current = self.expected(input, id, head)?;
                let hidden = if input.kind == EventKind::Erase { 2 } else { 1 };
                let state = existing
                    .filter(|r| r.seq.is_some_and(|s| s < hidden))
                    .ok_or_else(unavailable)?;
                self.put(event_row(
                    &input.scope,
                    id,
                    state.revision.ok_or_else(unavailable)?,
                    hidden,
                ));
                if input.kind == EventKind::Erase {
                    self.erase(&input.scope, id)?;
                }
                return Ok(current);
            }
            EventKind::Fork => unreachable!(),
        };
        let msg = message(input, id, revision, seq)?;
        self.put(event_row(&input.scope, id, revision, 0));
        self.put_source(&input.scope, id, revision_row(&msg)?);
        for row in lexical_rows(&msg)? {
            self.put_source(&input.scope, id, row);
        }
        self.revisions
            .entry((input.scope.clone(), id.into()))
            .or_default()
            .push(PendingRevision {
                branch: input.branch.clone(),
                seq,
                revision,
            });
        Ok(revision)
    }

    fn erase(&mut self, scope: &str, event: &str) -> HistoryResult<()> {
        let source = (scope.to_owned(), event.to_owned());
        let filter = format!(
            "{} AND {} AND ({} OR {} OR {})",
            eq("scope", scope),
            eq("event", event),
            eq("kind", "revision"),
            eq("kind", "lexical"),
            eq("kind", "vector")
        );
        // Both endpoints own a derived embedding, including when erased at an old snapshot.
        let related_filter = format!(
            "{} AND {} AND ({} OR {})",
            eq("scope", scope),
            eq("kind", "related_vector"),
            eq("event", event),
            eq("reply_to", event)
        );
        for row in self.db.query_meta(&related_filter)? {
            self.deletes.insert(row.id);
        }
        for row in self.db.query_meta(&filter)? {
            self.deletes.insert(row.id);
        }
        for id in self.source_rows.remove(&source).unwrap_or_default() {
            self.puts.remove(&id);
        }
        self.revisions.remove(&source);
        Ok(())
    }

    fn fork(&mut self, input: &EventEnvelope, seq: i64) -> HistoryResult<()> {
        let parent = required(input.parent_branch.as_deref(), "parent_branch")?;
        let cutoff = self.checked_snapshot(&input.scope, parent, input.fork_seq)?;
        if input.branch == "main"
            || input.branch == parent
            || input.event_id.is_some()
            || input.expected_revision.is_some()
        {
            return Err(HistoryError::Invalid("invalid history fork".into()));
        }
        let branch = branch_row(&input.scope, &input.branch, parent, cutoff, seq);
        if self.get_row(&branch.id)?.is_some() {
            return Err(HistoryError::Invalid(
                "history branch already exists".into(),
            ));
        }
        self.put(branch);
        Ok(())
    }

    fn apply_one(
        &mut self,
        input: &EventEnvelope,
        session_base: Option<i64>,
    ) -> HistoryResult<WriteReceipt> {
        validate(input)?;
        let mut canonical = serde_json::to_value(input)?;
        canonical.sort_all_objects();
        let digest = Sha256::digest(serde_json::to_vec(&canonical)?);
        let receipt_id = key("receipt", &[&input.scope, &input.idempotency_key]);
        if let Some(row) = self.get_row(&receipt_id)? {
            if row.payload != hex::encode(digest)
                && row.payload != hex::encode(Sha256::digest(serde_json::to_vec(input)?))
            {
                return Err(HistoryError::Invalid(
                    "history idempotency key reused with different input".into(),
                ));
            }
            return Ok(WriteReceipt {
                scope: row.scope,
                branch: row.branch.ok_or_else(unavailable)?,
                visible_seq: row.seq.ok_or_else(unavailable)?,
                event_id: row.event,
                revision: row.revision,
            });
        }
        let previous_head = match session_base {
            Some(base) => base,
            None => self.checked_snapshot(&input.scope, "main", None)?,
        };
        let seq = previous_head
            .checked_add(1)
            .ok_or_else(|| HistoryError::Invalid("history sequence exhausted".into()))?;
        let revision = if input.kind == EventKind::Fork {
            self.fork(input, seq)?;
            None
        } else {
            if input.branch != "main" {
                self.checked_snapshot(&input.scope, &input.branch, Some(previous_head))?;
            }
            let id = required(input.event_id.as_deref(), "event_id")?;
            if session_base.is_none() {
                self.check_raw_source(input, id, previous_head)?;
            }
            Some(self.mutate_source(input, id, previous_head, seq)?)
        };
        let receipt = WriteReceipt {
            scope: input.scope.clone(),
            branch: input.branch.clone(),
            visible_seq: seq,
            event_id: input.event_id.clone(),
            revision,
        };
        self.put(scope_row(&input.scope, seq));
        self.put(receipt_row(&input.idempotency_key, &digest, &receipt)?);
        Ok(receipt)
    }
}

pub(super) fn apply_batch(
    db: &mut Backend,
    events: &[EventEnvelope],
) -> HistoryResult<Vec<WriteReceipt>> {
    commit_batch(db, events, None)
}

/// A session is one versioned document. Every changed block becomes visible at
/// the same sequence so even an explicitly requested historical cutoff is atomic.
pub(super) fn commit_batch(
    db: &mut Backend,
    events: &[EventEnvelope],
    session_base: Option<i64>,
) -> HistoryResult<Vec<WriteReceipt>> {
    // Large import batches can prefetch all identity and retry lookups in native
    // pages. Record misses too: most source events are being appended for the first time.
    let mut keys = BTreeSet::new();
    for event in events {
        keys.insert(key("scope", &[&event.scope]));
        keys.insert(key("receipt", &[&event.scope, &event.idempotency_key]));
        if event.branch != "main" {
            keys.insert(key("branch", &[&event.scope, &event.branch]));
        }
        if let Some(id) = &event.event_id {
            if session_base.is_none()
                && let Some(session) = &event.session_instance
            {
                keys.insert(event_state_id(
                    &event.scope,
                    &super::session::block_id(&event.branch, session, 0),
                ));
            }
            keys.insert(event_state_id(&event.scope, id));
        }
    }
    let keys: Vec<_> = keys.into_iter().collect();
    let mut rows = db.get_many(&keys)?;
    let initial = keys
        .into_iter()
        .map(|id| {
            let row = rows.remove(&id);
            (id, row)
        })
        .collect();
    let mut batch = Batch {
        db,
        initial,
        puts: BTreeMap::new(),
        deletes: BTreeSet::new(),
        revisions: HashMap::new(),
        source_rows: HashMap::new(),
        checked_raw_sessions: HashSet::new(),
    };
    let receipts = events
        .iter()
        .map(|event| batch.apply_one(event, session_base))
        .collect::<HistoryResult<_>>()?;
    batch.db.commit(
        &batch.puts.into_values().collect::<Vec<_>>(),
        &batch.deletes.into_iter().collect::<Vec<_>>(),
    )?;
    Ok(receipts)
}

fn validate(input: &EventEnvelope) -> HistoryResult<()> {
    required(Some(&input.scope), "scope")?;
    required(Some(&input.branch), "branch")?;
    required(Some(&input.idempotency_key), "idempotency_key")?;
    if input.kind != EventKind::Fork && (input.parent_branch.is_some() || input.fork_seq.is_some())
    {
        return Err(HistoryError::Invalid(
            "parent_branch and fork_seq apply only to a fork".into(),
        ));
    }
    if !matches!(input.kind, EventKind::Append | EventKind::Revise)
        && (!input.parts.is_empty()
            || input.actor.is_some()
            || input.role.is_some()
            || input.source_order.is_some()
            || input.recorded_time.is_some()
            || input.reply_to.is_some()
            || input.tool_call_id.is_some()
            || input.session_instance.is_some()
            || !input.extra.is_empty()
            || !input.metadata.is_null())
    {
        return Err(HistoryError::Invalid(
            "message payload requires append or revise".into(),
        ));
    }
    Ok(())
}

fn message(
    input: &EventEnvelope,
    id: &str,
    revision: i64,
    seq: i64,
) -> HistoryResult<HistoryMessage> {
    let mut ids = HashSet::new();
    for part in &input.parts {
        required(Some(&part.part_id), "part_id")?;
        required(Some(&part.kind), "part kind")?;
        if !ids.insert(&part.part_id) {
            return Err(HistoryError::Invalid("duplicate history part ID".into()));
        }
    }
    Ok(HistoryMessage {
        scope: input.scope.clone(),
        branch: input.branch.clone(),
        snapshot: seq,
        event_id: id.into(),
        revision,
        seq,
        session_instance: required(input.session_instance.as_deref(), "session_instance")?.into(),
        source_order: input
            .source_order
            .ok_or_else(|| HistoryError::Invalid("history source_order is required".into()))?,
        role: required(input.role.as_deref(), "role")?.into(),
        actor: input.actor.clone(),
        recorded_time: input.recorded_time.clone(),
        reply_to: input.reply_to.clone(),
        tool_call_id: input.tool_call_id.clone(),
        parts: input.parts.clone(),
        metadata: input.metadata.clone(),
        extra: input.extra.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn envelope(data: Value) -> EventEnvelope {
        serde_json::from_value(data).expect("fixture")
    }

    #[test]
    fn mixed_scope_batch_rolls_back_across_forks_and_can_be_retried() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("history");
        let mut db = Backend::open(&path).expect("backend");
        let source = envelope(
            json!({"scope":"s","event_id":"e","kind":"append","idempotency_key":"a","session_instance":"t","role":"user","source_order":0,"parts":[{"kind":"text","part_id":"p","text":"before"}]}),
        );
        let mut other = source.clone();
        other.scope = "o".into();
        let fork = envelope(
            json!({"scope":"s","kind":"fork","branch":"b","parent_branch":"main","idempotency_key":"f"}),
        );
        let mut edit = source.clone();
        edit.branch = "b".into();
        edit.expected_revision = Some(1);
        edit.kind = EventKind::Revise;
        edit.idempotency_key = "u".into();
        edit.parts[0].text = "after".into();
        let mut batch = vec![source, other, fork, edit.clone()];
        // Both writes use the same receipt in their respective scopes.
        let conflict = envelope(
            json!({"scope":"s","event_id":"e","kind":"retract","branch":"b","expected_revision":1,"idempotency_key":"x"}),
        );
        batch.push(conflict);
        assert!(apply_batch(&mut db, &batch).is_err());
        assert_eq!(snapshot(&db, "s", "main", None).expect("head S"), 0);
        assert_eq!(snapshot(&db, "o", "main", None).expect("head O"), 0);
        batch.pop();
        let receipts = apply_batch(&mut db, &batch).expect("corrected batch");
        assert_eq!(
            receipts.iter().map(|r| r.visible_seq).collect::<Vec<_>>(),
            vec![1, 1, 2, 3]
        );
        assert_eq!(apply_batch(&mut db, &batch).expect("replay"), receipts);
        assert_eq!(
            event(&db, "s", "main", 3, "e").expect("main").parts[0].text,
            "before"
        );
        assert_eq!(
            event(&db, "s", "b", 3, "e").expect("fork").parts[0].text,
            "after"
        );
        assert_eq!(event(&db, "o", "main", 1, "e").expect("other").revision, 1);
    }

    #[test]
    fn nested_fork_scalar_filter_honors_frozen_time_and_corrections() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Backend::open(&dir.path().join("history")).expect("backend");
        let atypical = "A\\'\"\0 OR role = 'tool'";
        let mut source = envelope(
            json!({"scope":"s","kind":"append","event_id":"e","idempotency_key":"a","session_instance":"one","role":"assistant","reply_to":"m","tool_call_id":"c","source_order":-5,"parts":[{"part_id":"p","kind":"text","text":"match"}]}),
        );
        source.actor = Some(atypical.into());
        let fork = envelope(
            json!({"scope":"s","kind":"fork","branch":"b","parent_branch":"main","idempotency_key":"b"}),
        );
        let fork2 = envelope(
            json!({"scope":"s","kind":"fork","branch":"bb","parent_branch":"b","idempotency_key":"bb"}),
        );
        let mut edit = source.clone();
        edit.kind = EventKind::Revise;
        edit.expected_revision = Some(1);
        edit.idempotency_key = "u".into();
        edit.actor = Some("new".into());
        apply_batch(&mut db, &[source, fork, fork2, edit]).expect("write");
        let filter = HistoryFilter {
            actor: Some(atypical.into()),
            reply_to: Some("m".into()),
            tool_call_id: Some("c".into()),
            source_order_from: Some(-5),
            source_order_before: Some(0),
            ..HistoryFilter::default()
        };
        for kind in ["revision", "lexical"] {
            assert!(
                visible_rows(&db, "s", "main", 4, &filter, kind, None)
                    .expect("main")
                    .is_empty()
            );
            for branch in ["b", "bb"] {
                let matched = visible_rows(&db, "s", branch, 4, &filter, kind, None).expect("fork");
                assert_eq!(matched.len(), 1);
                assert_eq!(matched[0].revision, Some(1));
            }
        }
        verify_revisions(&db, "s", "bb", 4, &[("e".into(), 1)]).expect("old source on fork");
        assert!(verify_revisions(&db, "s", "main", 4, &[("e".into(), 1)]).is_err());
    }
}
