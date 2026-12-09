//! The native scalar collection and the lock covering a history transaction.
//! The only durable application records live in zvec. A short-lived undo file
//! protects cross-row updates; a process crash rolls an unacknowledged write back.
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use zvec_rust::{Collection, CollectionSchema, DataType, Doc, SearchQuery};

use super::types::{HistoryError, HistoryResult};
use crate::{storage::zvec, utils};

const PAGE: usize = 512;
const META: &[&str] = &[
    "kind",
    "scope",
    "branch",
    "event",
    "revision",
    "seq",
    "session_instance",
    "role",
    "actor",
    "recorded_ms",
    "source_order",
    "reply_to",
    "tool_call_id",
    "part",
    "profile",
    "term_count",
];
const ESCAPED: &str = "~zg:hex:";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Row {
    pub id: String,
    pub kind: String,
    pub scope: String,
    pub branch: Option<String>,
    pub event: Option<String>,
    pub revision: Option<i64>,
    pub seq: Option<i64>,
    pub session_instance: Option<String>,
    pub role: Option<String>,
    pub actor: Option<String>,
    pub recorded_ms: Option<i64>,
    pub source_order: Option<i64>,
    pub reply_to: Option<String>,
    pub tool_call_id: Option<String>,
    pub part: Option<String>,
    pub profile: Option<String>,
    pub term_count: Option<i64>,
    pub term_keys: Vec<u32>,
    pub embedding_values: Vec<f32>,
    pub payload: String,
}

fn storage(error: impl std::fmt::Display) -> HistoryError {
    HistoryError::Storage(error.to_string())
}

// The C string API cannot represent an interior NUL, and the filter lexer
// treats backslash immediately before a quote (including the closing quote)
// as an escape. Preserve ordinary scalar values, including paths, literally.
// Escape the prefix itself so the mapping remains reversible and one-to-one.
fn scalar_text(value: &str) -> Cow<'_, str> {
    if value.starts_with(ESCAPED)
        || value.ends_with('\\')
        || value.contains("\\'")
        || value.contains("\\\"")
        || value.chars().any(char::is_control)
    {
        Cow::Owned(format!("{ESCAPED}{}", hex::encode(value.as_bytes())))
    } else {
        Cow::Borrowed(value)
    }
}

fn decode_text(value: String) -> HistoryResult<String> {
    if let Some(encoded) = value.strip_prefix(ESCAPED) {
        return String::from_utf8(hex::decode(encoded).map_err(storage)?).map_err(storage);
    }
    Ok(value)
}

/// `field` is always a schema constant supplied by the caller.
pub(super) fn eq(field: &str, value: &str) -> String {
    format!("{field} = '{}'", scalar_text(value).replace('\'', "\\'"))
}

fn schema() -> HistoryResult<CollectionSchema> {
    let mut schema = CollectionSchema::new("history").map_err(storage)?;
    for name in ["row_id", "kind", "scope"] {
        zvec::scalar(&mut schema, name, DataType::String, false, true).map_err(storage)?;
    }
    for name in [
        "branch",
        "event",
        "session_instance",
        "role",
        "actor",
        "reply_to",
        "tool_call_id",
        "part",
        "profile",
    ] {
        zvec::scalar(&mut schema, name, DataType::String, true, true).map_err(storage)?;
    }
    for name in [
        "revision",
        "seq",
        "recorded_ms",
        "source_order",
        "term_count",
    ] {
        zvec::scalar(&mut schema, name, DataType::Int64, true, true).map_err(storage)?;
    }
    zvec::scalar(&mut schema, "payload", DataType::String, false, false).map_err(storage)?;
    zvec::scalar(&mut schema, "term_keys", DataType::ArrayUint32, true, true).map_err(storage)?;
    zvec::scalar(
        &mut schema,
        "embedding_values",
        DataType::ArrayFloat,
        true,
        false,
    )
    .map_err(storage)?;
    Ok(schema)
}

impl Row {
    fn encode(&self) -> HistoryResult<Doc> {
        let mut doc = Doc::new().map_err(storage)?;
        doc.try_set_pk(&self.id).map_err(storage)?;
        doc.add_string("row_id", &self.id).map_err(storage)?;
        for (name, value) in [
            ("kind", Some(&self.kind)),
            ("scope", Some(&self.scope)),
            ("branch", self.branch.as_ref()),
            ("event", self.event.as_ref()),
            ("session_instance", self.session_instance.as_ref()),
            ("role", self.role.as_ref()),
            ("actor", self.actor.as_ref()),
            ("reply_to", self.reply_to.as_ref()),
            ("tool_call_id", self.tool_call_id.as_ref()),
            ("part", self.part.as_ref()),
            ("profile", self.profile.as_ref()),
        ] {
            if let Some(value) = value {
                doc.add_string(name, &scalar_text(value)).map_err(storage)?;
            }
        }
        for (name, value) in [
            ("revision", self.revision),
            ("seq", self.seq),
            ("recorded_ms", self.recorded_ms),
            ("source_order", self.source_order),
            ("term_count", self.term_count),
        ] {
            if let Some(value) = value {
                doc.add_i64(name, value).map_err(storage)?;
            }
        }
        if !self.term_keys.is_empty() {
            doc.add_array_u32("term_keys", &self.term_keys)
                .map_err(storage)?;
        }
        if !self.embedding_values.is_empty() {
            doc.add_array_f32("embedding_values", &self.embedding_values)
                .map_err(storage)?;
        }
        // JSON payloads commonly contain backslashes. They never enter a filter.
        let payload = if self.payload.contains('\0') || self.payload.starts_with(ESCAPED) {
            Cow::Owned(format!("{ESCAPED}{}", hex::encode(self.payload.as_bytes())))
        } else {
            Cow::Borrowed(self.payload.as_str())
        };
        doc.add_string("payload", &payload).map_err(storage)?;
        Ok(doc)
    }

    fn decode(doc: &Doc, metadata_only: bool) -> HistoryResult<Self> {
        let present = |key: &str| doc.has_field(key) && !doc.is_field_null(key);
        let text = |key: &str| -> HistoryResult<Option<String>> {
            if !present(key) {
                return Ok(None);
            }
            // The binding reports a zero-byte string as None too.
            decode_text(doc.get_string(key).map_err(storage)?.unwrap_or_default()).map(Some)
        };
        let required =
            |key: &str| text(key)?.ok_or_else(|| storage(format!("missing history field {key}")));
        let integer = |key| doc.get_i64(key).map_err(storage);
        let mut row = Self {
            id: doc
                .get_pk()
                .ok_or_else(|| storage("missing history primary key"))?
                .to_owned(),
            kind: required("kind")?,
            scope: required("scope")?,
            branch: text("branch")?,
            event: text("event")?,
            revision: integer("revision")?,
            seq: integer("seq")?,
            session_instance: text("session_instance")?,
            role: text("role")?,
            actor: text("actor")?,
            recorded_ms: integer("recorded_ms")?,
            source_order: integer("source_order")?,
            reply_to: text("reply_to")?,
            tool_call_id: text("tool_call_id")?,
            part: text("part")?,
            profile: text("profile")?,
            term_count: integer("term_count")?,
            ..Self::default()
        };
        if !metadata_only {
            row.payload = required("payload")?;
            if present("term_keys") {
                row.term_keys = doc
                    .get_array_u32("term_keys")
                    .map_err(storage)?
                    .unwrap_or_default();
            }
            if present("embedding_values") {
                row.embedding_values = doc
                    .get_array_f32("embedding_values")
                    .map_err(storage)?
                    .unwrap_or_default();
            }
        }
        Ok(row)
    }
}

#[derive(Serialize, Deserialize)]
struct Undo {
    restore: Vec<Row>,
    remove: Vec<String>,
}

pub(super) struct Backend {
    // Fields drop in declaration order. The native handle must close before unlocking.
    collection: Collection,
    journal: PathBuf,
    pending: bool,
    _lock: File,
}

impl Backend {
    pub fn open(path: &Path) -> HistoryResult<Self> {
        let parent = path
            .parent()
            .ok_or_else(|| storage("history collection requires a directory"))?;
        fs::create_dir_all(parent)?;
        let lock_path = path.with_added_extension("lock");
        utils::reject_symlink(&lock_path).map_err(storage)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)?;
        lock.lock()?;
        zvec::initialize().map_err(storage)?;
        let schema = schema()?;
        let journal = path.with_added_extension("undo");
        let recovering = utils::file_exists(&journal).map_err(storage)?;
        // Publish a fully initialized directory, even if a first writer dies while
        // the SDK is still setting up the initial schema and segments.
        if !utils::directory_exists(path).map_err(storage)? {
            if recovering {
                return Err(storage(
                    "history collection is missing during transaction recovery",
                ));
            }
            let stage = tempfile::tempdir_in(parent)?;
            let staging = stage.path().join("history");
            let collection = zvec::open_collection(&staging, &schema, false).map_err(storage)?;
            collection.flush().map_err(storage)?;
            collection.try_close().map_err(storage)?;
            fs::rename(&staging, path)?;
            utils::sync_directory(parent).map_err(storage)?;
        }
        let collection = zvec::open_collection(path, &schema, false).map_err(storage)?;
        let actual = collection.schema().map_err(storage)?;
        if actual.name() != schema.name()
            || !META
                .iter()
                .chain(&["row_id", "payload", "term_keys", "embedding_values"])
                .all(|name| {
                    actual.has_field(name) && actual.has_index(name) == schema.has_index(name)
                })
        {
            return Err(storage("incompatible native history collection schema"));
        }
        let mut backend = Self {
            collection,
            journal,
            pending: false,
            _lock: lock,
        };
        if recovering {
            let undo: Undo =
                serde_json::from_reader(std::io::BufReader::new(File::open(&backend.journal)?))?;
            backend.restore(&undo)?;
        }
        Ok(backend)
    }

    fn ready(&self) -> HistoryResult<()> {
        if self.pending {
            Err(storage(
                "history transaction recovery requires reopening the collection",
            ))
        } else {
            Ok(())
        }
    }

    pub fn get(&self, id: &str) -> HistoryResult<Option<Row>> {
        self.ready()?;
        self.collection
            .fetch_with_options(&[id], None, false)
            .map_err(storage)?
            .first()
            .map(|doc| Row::decode(doc, false))
            .transpose()
    }

    pub fn get_many(&self, ids: &[String]) -> HistoryResult<HashMap<String, Row>> {
        self.ready()?;
        let mut found = HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(PAGE) {
            let keys: Vec<_> = chunk.iter().map(String::as_str).collect();
            for doc in self
                .collection
                .fetch_with_options(&keys, None, false)
                .map_err(storage)?
            {
                let row = Row::decode(&doc, false)?;
                found.insert(row.id.clone(), row);
            }
        }
        Ok(found)
    }

    #[cfg(test)]
    pub fn query(&self, filter: &str) -> HistoryResult<Vec<Row>> {
        self.scan(filter, false)
    }

    pub fn query_meta(&self, filter: &str) -> HistoryResult<Vec<Row>> {
        self.scan(filter, true)
    }

    fn scan(&self, filter: &str, metadata_only: bool) -> HistoryResult<Vec<Row>> {
        self.ready()?;
        let mut result = Vec::new();
        let mut ranges = vec![(None::<String>, None::<String>)];
        while let Some((lower, upper)) = ranges.pop() {
            let mut predicates = Vec::new();
            if !filter.is_empty() {
                predicates.push(format!("({filter})"));
            }
            if let Some(lower) = &lower {
                predicates.push(format!("row_id > '{lower}'"));
            }
            if let Some(upper) = &upper {
                predicates.push(format!("row_id < '{upper}'"));
            }
            let mut query =
                SearchQuery::scalar(i32::try_from(PAGE).expect("small page")).map_err(storage)?;
            if !predicates.is_empty() {
                query
                    .set_filter(&predicates.join(" AND "))
                    .map_err(storage)?;
            }
            if metadata_only {
                query.set_output_fields(META).map_err(storage)?;
            }
            query.set_include_vector(false).map_err(storage)?;
            let docs = self.collection.query(&query).map_err(storage)?;
            let mut rows = docs
                .iter()
                .map(|doc| Row::decode(doc, metadata_only))
                .collect::<HistoryResult<Vec<_>>>()?;
            if rows.len() < PAGE {
                result.extend(rows);
            } else {
                // Scalar top-k has no promised order. Retain the median and
                // revisit both disjoint open ranges, regardless of native order.
                rows.select_nth_unstable_by(PAGE / 2, |a, b| a.id.cmp(&b.id));
                let pivot = rows.swap_remove(PAGE / 2);
                if lower.as_ref().is_some_and(|x| x >= &pivot.id)
                    || upper.as_ref().is_some_and(|x| x <= &pivot.id)
                {
                    return Err(storage("history scalar page escaped its requested range"));
                }
                ranges.push((lower, Some(pivot.id.clone())));
                ranges.push((Some(pivot.id.clone()), upper));
                result.push(pivot);
            }
        }
        Ok(result)
    }

    pub fn commit(&mut self, puts: &[Row], deletes: &[String]) -> HistoryResult<()> {
        self.ready()?;
        if puts.is_empty() && deletes.is_empty() {
            return Ok(());
        }
        let mut ids = BTreeSet::new();
        for id in puts.iter().map(|r| &r.id).chain(deletes.iter()) {
            if id.is_empty()
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.'))
            {
                return Err(storage(
                    "history primary key must be a nonempty ASCII identifier",
                ));
            }
            if !ids.insert(id.clone()) {
                return Err(storage("duplicate history mutation key"));
            }
        }
        if puts
            .iter()
            .flat_map(|r| &r.embedding_values)
            .any(|x| !x.is_finite())
        {
            return Err(storage("history embedding must be finite"));
        }
        let mut prior = self.get_many(&ids.into_iter().collect::<Vec<_>>())?;
        let undo = Undo {
            remove: puts
                .iter()
                .filter(|r| !prior.contains_key(&r.id))
                .map(|r| r.id.clone())
                .collect(),
            restore: prior.drain().map(|(_, r)| r).collect(),
        };
        // Publishing this file and syncing its parent comes before any native
        // mutation. A lost acknowledgement can safely be retried by request ID.
        self.pending = true;
        utils::atomic_write(&self.journal, &serde_json::to_vec(&undo)?).map_err(storage)?;
        if let Err(error) = self.write_rows(puts, deletes) {
            self.restore(&undo)?;
            return Err(error);
        }
        self.finish()
    }

    fn restore(&mut self, undo: &Undo) -> HistoryResult<()> {
        self.pending = true;
        self.write_rows(&undo.restore, &undo.remove)?;
        self.finish()
    }

    fn write_rows(&self, puts: &[Row], deletes: &[String]) -> HistoryResult<()> {
        for batch in puts.chunks(PAGE) {
            let docs = batch
                .iter()
                .map(Row::encode)
                .collect::<HistoryResult<Vec<_>>>()?;
            zvec::write_docs(&self.collection, &docs, "write history records").map_err(storage)?;
        }
        for batch in deletes.chunks(PAGE) {
            // The SDK reports a missing key as a per-row failure. Only delete
            // present keys, so replaying an interrupted rollback is idempotent.
            let keys: Vec<_> = batch.iter().map(String::as_str).collect();
            let present = self
                .collection
                .fetch_with_options(&keys, Some(&["row_id"]), false)
                .map_err(storage)?;
            let keys: HashSet<_> = present.iter().filter_map(Doc::get_pk).collect();
            if keys.is_empty() {
                continue;
            }
            let keys: Vec<_> = keys.into_iter().collect();
            let status = self.collection.delete(&keys).map_err(storage)?;
            if status.results.len() != keys.len()
                || status.error_count != 0
                || status.results.iter().any(|row| !row.success)
            {
                return Err(storage(format!("incomplete history delete: {status:?}")));
            }
        }
        self.collection.flush().map_err(storage)
    }

    fn finish(&mut self) -> HistoryResult<()> {
        fs::remove_file(&self.journal)?;
        utils::sync_directory(self.journal.parent().expect("journal parent")).map_err(storage)?;
        self.pending = false;
        Ok(())
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
