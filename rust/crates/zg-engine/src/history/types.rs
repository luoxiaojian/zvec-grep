//! Source events and references for workspace-local conversation history.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub type HistoryResult<T> = Result<T, HistoryError>;
pub type VectorKey = (String, i64, String);
pub type ExtraFields = BTreeMap<String, Value>;

#[derive(Debug, thiserror::Error)]
pub enum HistoryError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("history storage: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("history storage: {0}")]
    Storage(String),
    #[error("history storage: {0}")]
    Io(#[from] std::io::Error),
    #[error("history data: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<HistoryError> for crate::error::EngineError {
    fn from(error: HistoryError) -> Self {
        match error {
            HistoryError::Invalid(message) => Self::invalid_argument(message),
            HistoryError::Unavailable(message) => Self::not_found(message),
            other => Self::storage_failure(other.to_string()),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Append,
    Revise,
    Retract,
    Erase,
    Fork,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryTime {
    pub literal: String,
    /// UTC milliseconds supplied by the source. No normalization is inferred from literal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalized_unix_ms: Option<i64>,
    pub timezone: Option<String>,
    pub precision: Option<String>,
    pub origin: Option<String>,
    #[serde(default, flatten)]
    pub extra: ExtraFields,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistoryFilter {
    pub event_id: Option<String>,
    pub session_instance: Option<String>,
    pub role: Option<String>,
    pub actor: Option<String>,
    pub reply_to: Option<String>,
    pub tool_call_id: Option<String>,
    /// Inclusive lower bound on the source's message order.
    pub source_order_from: Option<i64>,
    /// Exclusive upper bound on the source's message order.
    pub source_order_before: Option<i64>,
    /// Inclusive lower bound on the source's recorded time.
    pub recorded_from_ms: Option<i64>,
    /// Exclusive upper bound. Bounded queries exclude events with unknown time.
    pub recorded_before_ms: Option<i64>,
}

impl HistoryFilter {
    pub(super) fn predicates(&self) -> Vec<String> {
        let mut parts: Vec<_> = [
            ("event", &self.event_id),
            ("session_instance", &self.session_instance),
            ("role", &self.role),
            ("actor", &self.actor),
            ("reply_to", &self.reply_to),
            ("tool_call_id", &self.tool_call_id),
        ]
        .into_iter()
        .filter_map(|(name, value)| value.as_ref().map(|s| super::backend::eq(name, s)))
        .collect();
        for (field, op, value) in [
            ("source_order", ">=", self.source_order_from),
            ("source_order", "<", self.source_order_before),
            ("recorded_ms", ">=", self.recorded_from_ms),
            ("recorded_ms", "<", self.recorded_before_ms),
        ] {
            if let Some(value) = value {
                parts.push(format!("{field} {op} {value}"));
            }
        }
        parts
    }

    pub(crate) fn validate(&self) -> HistoryResult<()> {
        if let (Some(from), Some(before)) = (self.source_order_from, self.source_order_before)
            && from >= before
        {
            return Err(HistoryError::Invalid(
                "history source order interval must have positive length".into(),
            ));
        }
        if let (Some(from), Some(before)) = (self.recorded_from_ms, self.recorded_before_ms)
            && from >= before
        {
            return Err(HistoryError::Invalid(
                "history recorded time interval must have positive length".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryPart {
    pub part_id: String,
    pub kind: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default, flatten)]
    pub extra: ExtraFields,
}

pub(super) fn main_branch() -> String {
    "main".to_owned()
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EventEnvelope {
    pub scope: String,
    #[serde(default = "main_branch")]
    pub branch: String,
    pub kind: EventKind,
    pub idempotency_key: String,
    pub event_id: Option<String>,
    pub expected_revision: Option<i64>,
    pub session_instance: Option<String>,
    pub source_order: Option<i64>,
    pub role: Option<String>,
    pub actor: Option<String>,
    pub recorded_time: Option<HistoryTime>,
    pub reply_to: Option<String>,
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub parts: Vec<HistoryPart>,
    #[serde(default)]
    pub metadata: Value,
    pub parent_branch: Option<String>,
    pub fork_seq: Option<i64>,
    #[serde(default, flatten)]
    pub extra: ExtraFields,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WriteReceipt {
    pub scope: String,
    pub branch: String,
    pub visible_seq: i64,
    pub event_id: Option<String>,
    pub revision: Option<i64>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HistoryMessage {
    pub scope: String,
    pub branch: String,
    pub snapshot: i64,
    pub event_id: String,
    pub revision: i64,
    pub seq: i64,
    pub session_instance: String,
    pub source_order: i64,
    pub role: String,
    pub actor: Option<String>,
    pub recorded_time: Option<HistoryTime>,
    pub reply_to: Option<String>,
    pub tool_call_id: Option<String>,
    pub parts: Vec<HistoryPart>,
    pub metadata: Value,
    /// Source extension fields are namespaced in a read response to avoid
    /// collisions with local revision, sequence, and snapshot fields.
    pub extra: ExtraFields,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct EvidenceRef {
    pub scope: String,
    pub branch: String,
    pub snapshot: i64,
    pub event_id: String,
    pub revision: i64,
    pub part_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
}
