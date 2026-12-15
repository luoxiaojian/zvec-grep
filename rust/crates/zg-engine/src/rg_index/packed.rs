//! A versioned catalog points at immutable tables and content-addressed packs.
//! A reader pins the catalog under a shared file lock. Only explicit builds
//! update it. A different revision may borrow the latest table without writes.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    path::{Path, PathBuf},
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{Query, git, scan_git};
use crate::{
    EngineError, EngineResult,
    utils::{atomic_write, reject_symlink, sha256_hex},
};

const MAX_TREES: usize = 3;
const TARGET_BYTES: usize = 4 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct Snapshot {
    tree: String,
    table: String,
    packs: Vec<String>,
}

// Pack ordinal, start, and size. Keep path boundaries even for empty blobs.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Span(usize, usize, usize);

#[derive(Serialize, Deserialize)]
struct Entry(String, String, Span);

fn storage_error(e: impl std::fmt::Display) -> EngineError {
    EngineError::storage_failure(format!("rg index: {e}"))
}

fn directory(root: &Path, home: Option<&Path>) -> EngineResult<PathBuf> {
    let root = root.canonicalize().map_err(storage_error)?;
    let home = match home
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("ZVEC_GREP_HOME").map(PathBuf::from))
    {
        Some(path) if !path.as_os_str().is_empty() => path,
        Some(_) => return Err(storage_error("empty home directory")),
        None => crate::config::global_config_path()?
            .parent()
            .expect("config has parent")
            .to_owned(),
    };
    Ok(home
        .join("rg-index/v1")
        .join(sha256_hex(root.as_os_str().as_encoded_bytes())))
}

fn writer(dir: &Path) -> EngineResult<File> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.recursive(true).create(dir).map_err(storage_error)?;
    reject_symlink(dir)?;
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("lock"))
        .map_err(storage_error)?;
    file.lock().map_err(storage_error)?;
    Ok(file)
}

fn catalog(dir: &Path) -> EngineResult<Vec<Snapshot>> {
    let data = fs::read(dir.join("catalog")).map_err(storage_error)?;
    let entries: Vec<Snapshot> = serde_json::from_slice(&data).map_err(storage_error)?;
    for entry in &entries {
        git::validate_oid(&entry.tree)?;
        for id in std::iter::once(&entry.table).chain(&entry.packs) {
            if id.len() != 64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(storage_error("invalid object name"));
            }
        }
    }
    Ok(entries)
}

fn read(dir: &Path, id: &str) -> EngineResult<Vec<u8>> {
    let bytes = fs::read(dir.join(id)).map_err(storage_error)?;
    if sha256_hex(&bytes) != id {
        return Err(storage_error("corrupt object"));
    }
    Ok(bytes)
}

fn write(dir: &Path, bytes: &[u8]) -> EngineResult<String> {
    let id = sha256_hex(bytes);
    atomic_write(&dir.join(&id), bytes)?;
    Ok(id)
}

// The table is self-contained. Evicting a parent cannot break a descendant.
fn publish(dir: &Path, entries: &[Snapshot]) -> EngineResult<()> {
    atomic_write(
        &dir.join("catalog"),
        &serde_json::to_vec(entries).map_err(storage_error)?,
    )?;
    let keep: HashSet<_> = entries
        .iter()
        .flat_map(|s| std::iter::once(&s.table).chain(&s.packs))
        .map(String::as_str)
        .collect();
    for entry in fs::read_dir(dir).map_err(storage_error)? {
        let entry = entry.map_err(storage_error)?;
        let name = entry.file_name();
        if let Some(id) = name.to_str()
            && id.len() == 64
            && id.bytes().all(|b| b.is_ascii_hexdigit())
            && !keep.contains(id)
        {
            fs::remove_file(entry.path()).map_err(storage_error)?;
        }
    }
    Ok(())
}

pub(super) fn clear(root: &Path, home: Option<&Path>) -> EngineResult<String> {
    let dir = directory(root, home)?;
    if dir.exists() {
        let _lock = writer(&dir)?;
        publish(&dir, &[])?;
    }
    Ok("Dropped rg index".to_owned())
}

type Pending = Vec<(String, String)>;

struct View {
    packs: Vec<String>,
    files: Vec<Entry>,
    missing: Pending,
}

impl View {
    fn open(dir: &Path, snapshot: &Snapshot) -> EngineResult<Self> {
        let bytes = read(dir, &snapshot.table)?;
        let (tree, packs, files): (String, Vec<String>, Vec<Entry>) =
            serde_json::from_slice(&bytes).map_err(storage_error)?;
        if tree != snapshot.tree
            || packs != snapshot.packs
            || files.iter().any(|entry| entry.2.0 >= packs.len())
        {
            return Err(storage_error("table does not match the catalog"));
        }
        Ok(Self {
            packs,
            files,
            missing: Vec::new(),
        })
    }

    fn overlay(&mut self, root: &Path, before: &str, after: &str) -> EngineResult<()> {
        let changes = git::changes(root, before, after)?;
        let changed: HashSet<_> = changes.iter().map(|(path, _)| path.as_str()).collect();
        let mut added = Vec::new();
        // Look up aliases before masking old paths, including rename sources.
        let available: HashMap<_, _> = self
            .files
            .iter()
            .map(|Entry(_, id, span)| (id.as_str(), *span))
            .collect();
        for (path, id) in &changes {
            if let Some(id) = id {
                if let Some(&span) = available.get(id.as_str()) {
                    added.push(Entry(path.clone(), id.clone(), span));
                } else {
                    self.missing.push((path.clone(), id.clone()));
                }
            }
        }
        self.files
            .retain(|Entry(name, ..)| !changed.contains(name.as_str()));
        self.files.extend(added);
        Ok(())
    }

    fn append(&mut self, root: &Path, dir: &Path) -> EngineResult<usize> {
        let mut seen = HashSet::new();
        let mut positions = HashMap::new();
        let mut pack = Vec::new();
        let mut total = 0;
        let ids: Vec<_> = self
            .missing
            .iter()
            .map(|(_, id)| id.as_str())
            .filter(|id| seen.insert(*id))
            .collect();
        git::blobs(root, &ids, |id, bytes| {
            positions.insert(
                id.to_owned(),
                Span(self.packs.len(), pack.len(), bytes.len()),
            );
            total += bytes.len();
            pack.extend_from_slice(bytes);
            if pack.len() >= TARGET_BYTES {
                self.packs.push(write(dir, &pack)?);
                pack.clear();
            }
            Ok(())
        })?;
        if !pack.is_empty() || positions.values().any(|span| span.0 == self.packs.len()) {
            self.packs.push(write(dir, &pack)?);
        }
        for (path, id) in self.missing.drain(..) {
            let span = positions[&id];
            self.files.push(Entry(path, id, span));
        }
        // Omit any packs no longer referenced by this tree.
        let mut slots = HashMap::new();
        let mut live = Vec::new();
        for Entry(_, _, span) in &mut self.files {
            span.0 = *slots.entry(span.0).or_insert_with(|| {
                live.push(self.packs[span.0].clone());
                live.len() - 1
            });
        }
        self.packs = live;
        Ok(total)
    }
}

pub(super) fn build(root: &Path, tree: &str, home: Option<&Path>) -> EngineResult<String> {
    let dir = directory(root, home)?;
    let _lock = writer(&dir)?;
    let mut entries = catalog(&dir).unwrap_or_default();
    let base = entries
        .iter()
        .find(|s| s.tree == tree)
        .or_else(|| entries.first());
    let reuse = base.and_then(|s| {
        let mut view = View::open(&dir, s).ok()?;
        for id in &s.packs {
            read(&dir, id).ok()?;
        }
        if s.tree != tree {
            view.overlay(root, &s.tree, tree).ok()?;
        }
        Some(view)
    });
    let mut view = match reuse {
        Some(view) => view,
        None => View {
            packs: Vec::new(),
            files: Vec::new(),
            missing: git::files(root, tree)?,
        },
    };
    let reused = view.files.len();
    let bytes = view.append(root, &dir)?;
    let table = write(
        &dir,
        &serde_json::to_vec(&(tree, &view.packs, &view.files)).map_err(storage_error)?,
    )?;
    entries.retain(|s| s.tree != tree);
    entries.insert(
        0,
        Snapshot {
            tree: tree.to_owned(),
            table,
            packs: view.packs,
        },
    );
    entries.truncate(MAX_TREES);
    publish(&dir, &entries)?;
    Ok(format!(
        "Indexed Git tree {tree} for rg ({} files, {reused} reused, {bytes} new blob bytes, {} trees)",
        view.files.len(),
        entries.len()
    ))
}

pub(super) fn search<Q: Query>(
    root: &Path,
    tree: &str,
    home: Option<&Path>,
    threads: usize,
    query: &Q,
) -> EngineResult<(&'static str, Vec<Q::Hit>)> {
    let dir = directory(root, home)?;
    let lock = File::open(dir.join("lock")).map_err(storage_error)?;
    lock.try_lock_shared().map_err(storage_error)?;
    let entries = catalog(&dir)?;
    let base = entries
        .iter()
        .find(|s| s.tree == tree)
        .or_else(|| entries.first())
        .ok_or_else(|| storage_error("empty catalog"))?;
    let mut view = View::open(&dir, base)?;
    let source = if tree == base.tree {
        "index"
    } else {
        view.overlay(root, &base.tree, tree)?;
        "delta"
    };
    let mut jobs = vec![Vec::new(); view.packs.len()];
    for Entry(path, _, span) in &view.files {
        if query.accepts(path) {
            jobs.get_mut(span.0)
                .ok_or_else(|| storage_error("bad pack number"))?
                .push((path, span));
        }
    }
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.min(jobs.len()).clamp(1, 64))
        .build()
        .map_err(storage_error)?;
    let chunks: EngineResult<Vec<_>> = workers.install(|| {
        jobs.par_iter()
            .zip(&view.packs)
            .filter(|(paths, _)| !paths.is_empty())
            .map_init(
                || query.worker(),
                |worker, (paths, id)| {
                    let data = read(&dir, id)?;
                    let mut hits = Vec::new();
                    for (path, span) in paths {
                        let bytes = data
                            .get(span.1..span.1.saturating_add(span.2))
                            .ok_or_else(|| storage_error("bad blob range"))?;
                        query.scan(worker, path, bytes, &mut hits)?;
                    }
                    Ok(hits)
                },
            )
            .collect()
    });
    let mut hits: Vec<_> = chunks?.into_iter().flatten().collect();
    hits.extend(scan_git(root, view.missing, query)?);
    Ok((source, hits))
}
