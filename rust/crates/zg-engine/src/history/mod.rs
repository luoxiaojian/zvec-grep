//! Scoped, revisioned conversation history stored independently of the workspace file index.

pub mod assembly;
mod backend;
mod events;
mod legacy;
mod lexical;
pub mod search;
pub mod session;
mod store;
pub mod types;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use self::{
    search::{HistorySearch, HistorySearchResult},
    store::HistoryStore,
    types::{EventEnvelope, EvidenceRef, HistoryMessage, WriteReceipt},
};
use crate::{EngineError, EngineResult, utils};

/// Maximum compact JSON request size, including the workspace root and operation.
pub const MAX_HISTORY_REQUEST_BYTES: usize = 32 * 1024 * 1024;

/// # Errors
/// Returns an invalid-argument error when a request exceeds the history transport budget.
pub fn check_request_bytes(bytes: usize) -> EngineResult<()> {
    if bytes > MAX_HISTORY_REQUEST_BYTES {
        return Err(EngineError::invalid_argument(
            "history request exceeds 32 MiB of compact JSON",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HistoryOptions {
    /// Absolute workspace root supplied by the host.
    pub root: PathBuf,
    pub operation: HistoryOperation,
}

impl HistoryOptions {
    pub(crate) fn check_request_size(&self) -> EngineResult<()> {
        // Direct and remote hosts use the same compact wire representation. Count
        // without allocating a second copy of a large direct-mode attachment.
        #[derive(Default)]
        struct ByteCount(usize);
        impl std::io::Write for ByteCount {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 = self.0.saturating_add(bytes.len());
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut size = ByteCount::default();
        serde_json::to_writer(&mut size, self).map_err(|err| {
            EngineError::invalid_argument(format!("invalid history request: {err}"))
        })?;
        check_request_bytes(size.0)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "op", content = "input")]
pub enum HistoryOperation {
    Apply(Vec<EventEnvelope>),
    ApplySession(session::HistorySessionWrite),
    Context(assembly::HistoryContextRequest),
    Search(HistorySearch),
    Get {
        scope: String,
        branch: String,
        as_of_seq: Option<i64>,
        event_id: String,
    },
    Read {
        scope: String,
        branch: String,
        evidence: EvidenceRef,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HistoryReply {
    Applied { receipts: Vec<WriteReceipt> },
    SessionApplied(session::SessionWriteResult),
    Assembled(assembly::HistoryAssembly),
    Found(Box<HistorySearchResult>),
    Event { event: Box<HistoryMessage> },
    Evidence { evidence: EvidenceRef, text: String },
}

pub(crate) fn open(root: &Path, create: bool) -> EngineResult<(PathBuf, HistoryStore)> {
    if !root.is_absolute() {
        return Err(EngineError::invalid_argument(
            "history requires an absolute workspace root",
        ));
    }
    let root = utils::resolve_directory(Some(root))?;
    let workspace = root.join(".zvec-grep");
    let private = workspace.join("history");
    let database = private.join("events.zvec");
    if create {
        utils::ensure_directory(&workspace)?;
        if !utils::directory_exists(&private)? {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            if let Err(error) = builder.create(&private)
                && (error.kind() != std::io::ErrorKind::AlreadyExists
                    || !utils::directory_exists(&private)?)
            {
                return Err(EngineError::from_io(
                    "create private history directory",
                    &error,
                ));
            }
        }
    } else if !utils::directory_exists(&workspace)? || !utils::directory_exists(&private)? {
        return Err(EngineError::not_found(
            "workspace has no conversation history",
        ));
    }
    if !create
        && !utils::directory_exists(&database)?
        && !utils::file_exists(&private.join("events.sqlite"))?
    {
        return Err(EngineError::not_found(
            "workspace has no conversation history",
        ));
    }
    Ok((root, HistoryStore::new(&database)))
}
