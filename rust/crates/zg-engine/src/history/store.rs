//! Canonical events, queryable scalars, lexical postings and embedding cache in zvec.
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use super::{
    backend::{Backend, Row},
    events, legacy, lexical,
    types::{
        EventEnvelope, EvidenceRef, HistoryError, HistoryFilter, HistoryMessage, HistoryResult,
        VectorKey, WriteReceipt,
    },
};
pub(super) use lexical::{lexical_rows, terms};

pub(crate) struct HistoryStore {
    path: PathBuf,
}

impl HistoryStore {
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_owned(),
        }
    }

    // Open only for a synchronous operation. Release the lock before embedding;
    // an interrupted migration must be resumed before any rows are exposed.
    pub(super) fn backend(&self) -> HistoryResult<Backend> {
        let mut db = Backend::open(&self.path)?;
        legacy::migrate_if_needed(&mut db, &self.path.with_file_name("events.sqlite"))?;
        Ok(db)
    }

    #[cfg(test)]
    pub fn apply(&mut self, event: &EventEnvelope) -> HistoryResult<WriteReceipt> {
        Ok(self.apply_batch(std::slice::from_ref(event))?.remove(0))
    }

    pub fn apply_batch(&mut self, events: &[EventEnvelope]) -> HistoryResult<Vec<WriteReceipt>> {
        events::apply_batch(&mut self.backend()?, events)
    }

    pub fn snapshot(&self, scope: &str, branch: &str, cutoff: Option<i64>) -> HistoryResult<i64> {
        events::snapshot(&self.backend()?, scope, branch, cutoff)
    }

    pub fn event(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        id: &str,
    ) -> HistoryResult<HistoryMessage> {
        events::event(&self.backend()?, scope, branch, snapshot, id)
    }

    #[cfg(test)]
    pub fn messages(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
    ) -> HistoryResult<Vec<HistoryMessage>> {
        self.messages_filtered(scope, branch, snapshot, &HistoryFilter::default())
    }

    pub fn messages_filtered(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        filter: &HistoryFilter,
    ) -> HistoryResult<Vec<HistoryMessage>> {
        let mut messages = Self::load_messages(&self.backend()?, scope, branch, snapshot, filter)?;
        messages.retain(|msg| !super::session::retired(msg));
        Ok(messages)
    }

    pub(super) fn load_messages(
        db: &Backend,
        scope: &str,
        branch: &str,
        snapshot: i64,
        filter: &HistoryFilter,
    ) -> HistoryResult<Vec<HistoryMessage>> {
        let selected = events::visible_rows(db, scope, branch, snapshot, filter, "revision", None)?;
        let ids: Vec<_> = selected.into_iter().map(|r| r.id).collect();
        let mut messages = db
            .get_many(&ids)?
            .into_values()
            .map(|row| events::decode_revision(&row, branch, snapshot))
            .collect::<HistoryResult<Vec<_>>>()?;
        if messages.len() != ids.len() {
            return Err(HistoryError::Storage(
                "missing visible history revision".into(),
            ));
        }
        messages.sort_by(|a, b| {
            (&a.session_instance, a.source_order, &a.event_id).cmp(&(
                &b.session_instance,
                b.source_order,
                &b.event_id,
            ))
        });
        Ok(messages)
    }

    #[cfg(test)]
    pub fn lexical_parts(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        query: &str,
        limit: usize,
    ) -> HistoryResult<Vec<(HistoryMessage, String, f64)>> {
        self.lexical_parts_filtered(
            scope,
            branch,
            snapshot,
            query,
            limit,
            &HistoryFilter::default(),
        )
    }

    pub fn lexical_parts_filtered(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        query: &str,
        limit: usize,
        filter: &HistoryFilter,
    ) -> HistoryResult<Vec<(HistoryMessage, String, f64)>> {
        Ok(self
            .lexical_matches(scope, branch, snapshot, query, limit, filter)?
            .parts)
    }

    pub(super) fn lexical_matches(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        query: &str,
        limit: usize,
        filter: &HistoryFilter,
    ) -> HistoryResult<lexical::LexicalMatches> {
        lexical::search(
            &self.backend()?,
            scope,
            branch,
            snapshot,
            query,
            limit,
            filter,
        )
    }

    pub fn verify_revisions(
        &self,
        scope: &str,
        branch: &str,
        snapshot: i64,
        revisions: &[(String, i64)],
    ) -> HistoryResult<()> {
        events::verify_revisions(&self.backend()?, scope, branch, snapshot, revisions)
    }

    pub fn read(&self, scope: &str, branch: &str, evidence: &EvidenceRef) -> HistoryResult<String> {
        let unavailable = || HistoryError::Unavailable("history evidence unavailable".into());
        if scope != evidence.scope || branch != evidence.branch {
            return Err(unavailable());
        }
        let msg = self.event(scope, branch, evidence.snapshot, &evidence.event_id)?;
        if msg.revision != evidence.revision {
            return Err(unavailable());
        }
        let part = msg
            .parts
            .iter()
            .find(|p| p.part_id == evidence.part_id)
            .ok_or_else(unavailable)?;
        part.text
            .get(evidence.byte_start..evidence.byte_end)
            .map(str::to_owned)
            .ok_or_else(|| HistoryError::Invalid("invalid UTF-8 evidence range".into()))
    }

    pub fn cached_vectors(
        &self,
        scope: &str,
        profile: &str,
        keys: &[VectorKey],
    ) -> HistoryResult<HashMap<VectorKey, Vec<f32>>> {
        let db = self.backend()?;
        let states = db.get_many(
            &keys
                .iter()
                .map(|k| events::event_state_id(scope, &k.0))
                .collect::<Vec<_>>(),
        )?;
        let visible: Vec<_> = keys
            .iter()
            .filter(|k| live(&states, scope, &k.0))
            .map(|k| (k, vector_id(scope, profile, k)))
            .collect();
        let ids = visible.iter().map(|(_, id)| id.clone()).collect::<Vec<_>>();
        let mut rows = db.get_many(&ids)?;
        Ok(visible
            .into_iter()
            .filter_map(|(key, id)| rows.remove(&id).map(|r| (key.clone(), r.embedding_values)))
            .collect())
    }

    pub fn cache_vectors(
        &mut self,
        scope: &str,
        profile: &str,
        values: &[(VectorKey, Vec<f32>)],
    ) -> HistoryResult<()> {
        let mut db = self.backend()?;
        let states = db.get_many(
            &values
                .iter()
                .map(|(k, _)| events::event_state_id(scope, &k.0))
                .collect::<Vec<_>>(),
        )?;
        let sources = db.get_many(
            &values
                .iter()
                .filter(|(k, _)| live(&states, scope, &k.0))
                .map(|(k, _)| events::revision_id(scope, &k.0, k.1))
                .collect::<Vec<_>>(),
        )?;
        let existing = db.get_many(
            &values
                .iter()
                .map(|(k, _)| vector_id(scope, profile, k))
                .collect::<Vec<_>>(),
        )?;
        let mut rows = Vec::new();
        for (key, vector) in values {
            if existing.contains_key(&vector_id(scope, profile, key)) {
                continue;
            }
            if let Some(source) = sources.get(&events::revision_id(scope, &key.0, key.1)) {
                let msg = events::decode_revision(source, "", 0)?;
                if msg.parts.iter().any(|p| p.part_id == key.2) {
                    rows.push(vector_row(scope, profile, key, vector)?);
                }
            }
        }
        db.commit(&rows, &[])
    }
}

fn live(states: &HashMap<String, Row>, scope: &str, event: &str) -> bool {
    states
        .get(&events::event_state_id(scope, event))
        .is_some_and(|r| r.seq == Some(0))
}

fn vector_id(scope: &str, profile: &str, key: &VectorKey) -> String {
    events::key(
        "vector",
        &[scope, &key.0, &key.1.to_string(), &key.2, profile],
    )
}

pub(super) fn vector_row(
    scope: &str,
    profile: &str,
    key: &VectorKey,
    vector: &[f32],
) -> HistoryResult<Row> {
    if vector.iter().any(|v| !v.is_finite()) {
        return Err(HistoryError::Storage(
            "invalid history embedding value".into(),
        ));
    }
    Ok(Row {
        id: vector_id(scope, profile, key),
        kind: "vector".into(),
        scope: scope.into(),
        event: Some(key.0.clone()),
        revision: Some(key.1),
        part: Some(key.2.clone()),
        profile: Some(profile.into()),
        embedding_values: vector.to_vec(),
        ..Row::default()
    })
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
