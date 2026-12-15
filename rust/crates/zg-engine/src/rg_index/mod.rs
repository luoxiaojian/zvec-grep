//! Optional acceleration for embedded grep over immutable Git trees.
//!
//! The format and execution strategy stay behind this boundary. Both the fast
//! path and the fallback feed complete files to the same matcher, including its
//! binary policy, context, and per-file limits. A query never publishes an index.

mod git;
mod packed;

pub(crate) use git::resolve;

use std::path::Path;

use crate::{EngineError, EngineResult};

/// Persist a revision for exact search, independently of models and workspace indexing.
///
/// # Errors
/// Returns an error if Git cannot resolve the revision or storage cannot be published.
pub fn build(root: &Path, revision: &str, home: Option<&Path>) -> EngineResult<String> {
    let tree = git::resolve(root, revision)?;
    packed::build(root, &tree, home)
}

/// Remove this repository's exact-search indexes, leaving other indexes intact.
///
/// # Errors
/// Returns an error if the storage cannot be locked or cleared.
pub fn drop_index(root: &Path, home: Option<&Path>) -> EngineResult<String> {
    packed::clear(root, home)
}

/// A backend can preselect candidates, but must verify matches at file boundaries.
/// The caller owns matching, cancellation, ranking, and presentation.
pub(crate) trait Query: Sync {
    type Worker;
    type Hit: Send;

    fn accepts(&self, path: &str) -> bool;
    fn worker(&self) -> Self::Worker;
    fn scan(
        &self,
        worker: &mut Self::Worker,
        path: &str,
        bytes: &[u8],
        hits: &mut Vec<Self::Hit>,
    ) -> EngineResult<()>;
}

pub(crate) fn search<Q: Query>(
    root: &Path,
    tree: &str,
    home: Option<&Path>,
    threads: usize,
    query: &Q,
) -> EngineResult<(&'static str, Vec<Q::Hit>)> {
    let (source, hits) = match packed::search(root, tree, home, threads, query) {
        Ok(result) => result,
        Err(e) if e.code() == EngineError::CANCELLED => return Err(e),
        Err(error) => {
            // Never substitute a different tree or a dirty checkout on a cache miss.
            tracing::debug!(%error, "rg index unavailable, scanning Git blobs");
            ("git", scan_git(root, git::files(root, tree)?, query)?)
        }
    };
    tracing::debug!(source, tree, "rg revision source");
    Ok((source, hits))
}

fn scan_git<Q: Query>(
    root: &Path,
    files: Vec<(String, String)>,
    query: &Q,
) -> EngineResult<Vec<Q::Hit>> {
    let selected: Vec<_> = files
        .iter()
        .filter(|(path, _)| query.accepts(path))
        .collect();
    let ids: Vec<_> = selected.iter().map(|(_, oid)| oid.as_str()).collect();
    let mut worker = query.worker();
    let mut hits = Vec::new();
    let mut paths = selected.iter();
    if !ids.is_empty() {
        git::blobs(root, &ids, |_, data| {
            let (path, _) = paths.next().expect("one path for each requested blob");
            query.scan(&mut worker, path, data, &mut hits)
        })?;
    }
    Ok(hits)
}
