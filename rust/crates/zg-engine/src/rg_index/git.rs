//! Immutable Git inputs for both indexed and uncached revision search.
//! Paths are relative to the repository root. No checkout or Git index is required.

use std::{
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, Write},
    path::Path,
    process::{Command, Stdio},
};

use crate::{EngineError, EngineResult};

fn git(root: &Path) -> Command {
    let mut cmd = Command::new("git");
    // In particular, a caller may be running inside a hook for a different repo.
    cmd.current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_TERMINAL_PROMPT", "0");
    cmd
}

fn output(root: &Path, args: &[&str]) -> EngineResult<String> {
    let result = git(root)
        .args(args)
        .output()
        .map_err(|e| EngineError::from_io("failed to run Git", &e))?;
    if !result.status.success() {
        let reason = String::from_utf8_lossy(&result.stderr);
        return Err(EngineError::invalid_argument(format!(
            "git {} failed: {}",
            args[0],
            reason.trim()
        )));
    }
    String::from_utf8(result.stdout)
        .map_err(|_| EngineError::unsupported("Git revision search requires UTF-8 paths"))
}

// Cache inputs must be full object names. Never interpret a cached string as a
// ref, an option, or a second line of the cat-file protocol.
pub(super) fn validate_oid(oid: &str) -> EngineResult<()> {
    if matches!(oid.len(), 40 | 64) && oid.bytes().all(|c| c.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(EngineError::invalid_argument("invalid Git object ID"))
    }
}

pub(crate) fn resolve(root: &Path, rev: &str) -> EngineResult<String> {
    if rev.trim().is_empty() || rev.starts_with('-') || rev.contains([':', '\0', '\n', '\r']) {
        return Err(EngineError::invalid_argument(
            "expected a Git commit revision",
        ));
    }
    // Resolve the name once, including for mutable branch refs. Peeling to a
    // commit first prevents a tree or blob argument from changing the contract.
    let result = output(
        root,
        &[
            "rev-parse",
            "--is-inside-work-tree",
            "--show-prefix",
            "--verify",
            "--end-of-options",
            &format!("{rev}^{{commit}}^{{tree}}"),
        ],
    )?;
    let mut lines = result.lines();
    if lines.next() != Some("true") || lines.next() != Some("") {
        return Err(EngineError::invalid_argument(
            "Git revision search must run at the repository root",
        ));
    }
    let oid = lines.next().ok_or_else(invalid_output)?;
    validate_oid(oid)?;
    if lines.next().is_some() {
        return Err(invalid_output());
    }
    Ok(oid.to_owned())
}

fn invalid_output() -> EngineError {
    EngineError::storage_failure("malformed Git tree or blob response")
}

fn regular_file(mode: &str) -> bool {
    matches!(mode, "100644" | "100755")
}

pub(super) fn files(root: &Path, tree: &str) -> EngineResult<Vec<(String, String)>> {
    validate_oid(tree)?;
    let listing = output(root, &["ls-tree", "-rz", "--full-tree", tree, "--"])?;
    let mut files = Vec::new();
    for row in listing.split_terminator('\0') {
        let (meta, path) = row.split_once('\t').ok_or_else(invalid_output)?;
        let (mode, entry) = meta.split_once(' ').ok_or_else(invalid_output)?;
        if regular_file(mode) {
            let oid = entry.strip_prefix("blob ").ok_or_else(invalid_output)?;
            validate_oid(oid)?;
            files.push((path.to_owned(), oid.to_owned()));
        }
    }
    Ok(files)
}

pub(super) fn changes(
    root: &Path,
    old: &str,
    new: &str,
) -> EngineResult<Vec<(String, Option<String>)>> {
    validate_oid(old)?;
    validate_oid(new)?;
    // Renames become delete + add. The caller can reuse the blob at its new
    // path, even if the original path no longer exists in the target tree.
    let diff = output(
        root,
        &[
            "diff-tree",
            "-r",
            "-z",
            "--raw",
            "--no-renames",
            "--no-commit-id",
            "--no-abbrev",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            old,
            new,
            "--",
        ],
    )?;
    let mut records = diff.split_terminator('\0');
    let mut result = Vec::new();
    while let Some(row) = records.next() {
        let path = records.next().ok_or_else(invalid_output)?;
        let mut fields = row
            .strip_prefix(':')
            .ok_or_else(invalid_output)?
            .split_ascii_whitespace();
        let before = fields.next().ok_or_else(invalid_output)?;
        let after = fields.next().ok_or_else(invalid_output)?;
        let oid = fields.nth(1).ok_or_else(invalid_output)?;
        if regular_file(after) {
            validate_oid(oid)?;
            result.push((path.to_owned(), Some(oid.to_owned())));
        } else if regular_file(before) {
            result.push((path.to_owned(), None));
        }
    }
    Ok(result)
}

fn batch_io(error: &io::Error) -> EngineError {
    EngineError::from_io("failed to read Git object batch", error)
}

pub(super) fn blobs(
    root: &Path,
    ids: &[&str],
    mut consume: impl FnMut(&str, &[u8]) -> EngineResult<()>,
) -> EngineResult<()> {
    if ids.is_empty() {
        return Ok(());
    }
    // Spool just the object names so neither side can block writing a full pipe.
    // Reuse one buffer for all objects, including binary and empty blobs.
    let mut input = BufWriter::new(tempfile::tempfile().map_err(|e| batch_io(&e))?);
    for id in ids {
        validate_oid(id)?;
        writeln!(input, "{id}").map_err(|e| batch_io(&e))?;
    }
    input.rewind().map_err(|e| batch_io(&e))?;
    let mut child = git(root)
        .args(["cat-file", "--batch", "--buffer"])
        .stdin(input.into_inner().map_err(|e| batch_io(e.error()))?)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| EngineError::from_io("failed to run git cat-file", &e))?;
    let result = (|| {
        let mut reader = BufReader::new(child.stdout.take().ok_or_else(invalid_output)?);
        let mut header = String::new();
        let mut data = Vec::new();
        for &id in ids {
            header.clear();
            reader.read_line(&mut header).map_err(|e| batch_io(&e))?;
            let mut fields = header.split_ascii_whitespace();
            if fields.next() != Some(id) || fields.next() != Some("blob") {
                return Err(EngineError::storage_failure(format!(
                    "Git blob {id} is unavailable"
                )));
            }
            let len = fields
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(invalid_output)?;
            data.clear();
            data.try_reserve(len)
                .map_err(|_| EngineError::storage_failure("Git blob is too large to read"))?;
            data.resize(len, 0);
            reader.read_exact(&mut data).map_err(|e| batch_io(&e))?;
            let mut delimiter = [0];
            reader
                .read_exact(&mut delimiter)
                .map_err(|e| batch_io(&e))?;
            if delimiter != [b'\n'] {
                return Err(invalid_output());
            }
            consume(id, &data)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().map_err(|e| batch_io(&e))?;
    result?;
    if !status.success() {
        return Err(EngineError::storage_failure(format!(
            "git cat-file exited with {status}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_object_names_that_could_change_the_batch_or_command() {
        for invalid in [
            "",
            "HEAD",
            "--help",
            &"g".repeat(40),
            &format!("{}\n", "0".repeat(39)),
        ] {
            assert!(validate_oid(invalid).is_err());
        }
        assert!(validate_oid(&"a".repeat(40)).is_ok());
        assert!(validate_oid(&"1".repeat(64)).is_ok());
    }

    #[test]
    fn reads_original_bytes_and_applies_renames_and_deletions()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let run = |args: &[&str]| -> EngineResult<String> {
            output(
                root,
                &[
                    &[
                        "-c",
                        "user.name=Tester",
                        "-c",
                        "user.email=test@example.com",
                        "-c",
                        "commit.gpgSign=false",
                    ][..],
                    args,
                ]
                .concat(),
            )
        };
        run(&["init", "-q"])?;
        std::fs::write(root.join("a b"), b"old\0bytes")?;
        std::fs::write(root.join("d"), [])?;
        run(&["add", "."])?;
        run(&["commit", "-qm", "base"])?;
        let a = resolve(root, "HEAD")?;
        assert!(resolve(root, &a).is_err());
        std::fs::rename(root.join("a b"), root.join("c"))?;
        std::fs::remove_file(root.join("d"))?;
        std::fs::write(root.join("b"), b"new")?;
        run(&["add", "-A"])?;
        run(&["commit", "-qm", "head"])?;
        let b = resolve(root, "HEAD")?;
        let mut paths = files(root, &a)?
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut bytes = Vec::new();
        blobs(root, &[&paths["a b"], &paths["d"]], |_, blob| {
            bytes.push(blob.to_vec());
            Ok(())
        })?;
        assert_eq!(bytes, [b"old\0bytes".to_vec(), vec![]]);
        for (path, id) in changes(root, &a, &b)? {
            if let Some(id) = id {
                paths.insert(path, id);
            } else {
                paths.remove(&path);
            }
        }
        assert_eq!(paths.into_iter().collect::<Vec<_>>(), files(root, &b)?);
        Ok(())
    }
}
