//! One-way import of the former SQLite history. A zvec checkpoint is published
//! in the same commit as each batch. No query may expose an unfinished import.
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

use rusqlite::{Connection, OpenFlags, Row as SqlRow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    backend::{Backend, Row},
    events::{branch_row, event_row, receipt_row, revision_row, scope_row},
    store::{lexical_rows, vector_row},
    types::{HistoryError, HistoryMessage, HistoryResult, WriteReceipt},
};

const MARKER: &str = "legacy-import-v1";
const TABLES: [&str; 6] = [
    "SELECT scope,head FROM scopes ORDER BY scope",
    "SELECT scope,name,parent,fork_seq,created FROM branches ORDER BY scope,name",
    "SELECT scope,event,latest_revision,hidden FROM events ORDER BY scope,event",
    "SELECT scope,event,revision,branch,seq,payload FROM revisions ORDER BY scope,event,revision",
    "SELECT p.scope,p.event,p.revision,p.part,v.profile,v.vector FROM vectors v
     JOIN parts p ON p.pk=v.part_pk ORDER BY v.part_pk,v.profile",
    "SELECT scope,key,digest,receipt FROM receipts ORDER BY scope,key",
];
const BATCH_ROWS: usize = 512;
const BATCH_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default, Serialize, Deserialize)]
struct Progress {
    fingerprint: String,
    table: usize,
    offset: i64,
}

impl Progress {
    fn row(&self) -> HistoryResult<Row> {
        Ok(Row {
            id: MARKER.into(),
            kind: "legacy_import".into(),
            payload: serde_json::to_string(self)?,
            ..Row::default()
        })
    }
}

fn invalid(message: &str) -> HistoryError {
    HistoryError::Invalid(format!("legacy history import: {message}"))
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    name.into()
}

fn hash_file(path: &Path) -> io::Result<String> {
    let mut hash = Sha256::new();
    let mut source = File::open(path)?;
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let n = source.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn wal_fingerprint(path: &Path) -> HistoryResult<String> {
    let wal = sidecar(path, "-wal");
    let main = hash_file(path)?;
    Ok(match hash_file(&wal) {
        Ok(log) => format!("{main}/{log}"),
        Err(e) if e.kind() == io::ErrorKind::NotFound => main,
        Err(e) => return Err(e.into()),
    })
}

/// The former writer used rollback journaling. If an operator enabled WAL,
/// opening even a read-only SQLite connection can modify the shared-memory
/// sidecar. Open a private consistent copy in that case. Include committed WAL
/// frames; SQLite's immutable mode alone would silently ignore those frames.
fn wal_copy(path: &Path) -> HistoryResult<Option<tempfile::TempDir>> {
    let mut header = [0; 20];
    File::open(path)?.read_exact(&mut header)?;
    if header[18] != 2 && header[19] != 2 && !sidecar(path, "-wal").try_exists()? {
        return Ok(None);
    }
    let digest = wal_fingerprint(path)?;
    let mut temporary = tempfile::Builder::new();
    temporary.prefix("zg-history-wal-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary.permissions(fs::Permissions::from_mode(0o700));
    }
    let dir = temporary.tempdir()?;
    let copy = dir.path().join("events.sqlite");
    fs::copy(path, &copy)?;
    match fs::copy(sidecar(path, "-wal"), sidecar(&copy, "-wal")) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    if wal_fingerprint(&copy)? != digest || wal_fingerprint(path)? != digest {
        return Err(invalid(
            "SQLite WAL changed while capturing a read-only snapshot; retry the import",
        ));
    }
    Ok(Some(dir))
}

pub(super) fn migrate_if_needed(db: &mut Backend, path: &Path) -> HistoryResult<()> {
    let marker = db.get(MARKER)?;
    let mut progress = marker
        .as_ref()
        .map(|row| serde_json::from_str::<Progress>(&row.payload))
        .transpose()?
        .unwrap_or_default();
    if progress.table == TABLES.len() {
        return Ok(());
    }
    if progress.table > TABLES.len() || progress.offset < 0 {
        return Err(invalid("corrupt migration checkpoint"));
    }
    let regular_file = |path: &Path| {
        crate::utils::file_exists(path).map_err(|error| HistoryError::Storage(error.to_string()))
    };
    if !regular_file(path)? {
        return if marker.is_some() {
            Err(invalid(
                "interrupted migration needs its original SQLite file",
            ))
        } else {
            Ok(())
        };
    }
    for suffix in ["-wal", "-shm", "-journal"] {
        regular_file(&sidecar(path, suffix))?;
    }
    let copy = wal_copy(path)?;
    let copy_path = copy.as_ref().map(|dir| dir.path().join("events.sqlite"));
    let source_path = copy_path.as_deref().unwrap_or(path);
    let mut conn = Connection::open_with_flags(
        source_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_secs(10))?;
    conn.pragma_update(None, "trusted_schema", false)?;
    let source = conn.transaction()?;
    let (id, version): (i64, i64) = source.query_row(
        "SELECT application_id,user_version FROM pragma_application_id,pragma_user_version",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    if id != 0x5a47_4849 || !matches!(version, 1 | 2) {
        return Err(invalid(
            "unrecognized SQLite application or history schema version",
        ));
    }
    // The read transaction pins the rollback-journal database. WAL snapshots
    // have their own private, stable file pair.
    let fingerprint = wal_fingerprint(source_path)?;
    if progress.fingerprint != fingerprint {
        let staged = db.query_meta("")?;
        if marker.is_none() && !staged.is_empty() {
            return Err(invalid(
                "refusing to import into an existing native history",
            ));
        }
        // A previously interrupted source may have since been edited or erased.
        // Discard unpublished rows before restarting from the new source.
        if marker.is_some() && !staged.is_empty() {
            // Clear the old cursor before any deletes. A crash here, followed by
            // the old source reappearing, must restart instead of skipping rows.
            db.commit(&[Progress::default().row()?], &[])?;
        }
        let ids: Vec<_> = staged
            .into_iter()
            .filter(|r| r.id != MARKER)
            .map(|r| r.id)
            .collect();
        for batch in ids.chunks(BATCH_ROWS) {
            db.commit(&[], batch)?;
        }
        progress = Progress {
            fingerprint,
            ..Progress::default()
        };
        db.commit(&[progress.row()?], &[])?;
    }
    while let Some(query) = TABLES.get(progress.table) {
        let mut stmt = source.prepare(&format!("{query} LIMIT -1 OFFSET ?1"))?;
        let mut rows = stmt.query([progress.offset])?;
        let mut pending = Vec::new();
        let mut bytes = 0;
        while let Some(row) = rows.next()? {
            let start = pending.len();
            translate(progress.table, row, &mut pending)?;
            bytes += pending[start..]
                .iter()
                .map(|r| r.payload.len() + (r.embedding_values.len() + r.term_keys.len()) * 4)
                .sum::<usize>();
            progress.offset += 1;
            if pending.len() >= BATCH_ROWS || bytes >= BATCH_BYTES {
                pending.push(progress.row()?);
                db.commit(&pending, &[])?;
                pending.clear();
                bytes = 0;
            }
        }
        progress.table += 1;
        progress.offset = 0;
        pending.push(progress.row()?);
        db.commit(&pending, &[])?;
    }
    Ok(())
}

fn translate(table: usize, r: &SqlRow<'_>, rows: &mut Vec<Row>) -> HistoryResult<()> {
    let scope: String = r.get(0)?;
    match table {
        0 => rows.push(scope_row(&scope, r.get(1)?)),
        1 => {
            let branch: String = r.get(1)?;
            if branch != "main" {
                rows.push(branch_row(
                    &scope,
                    &branch,
                    &r.get::<_, String>(2)?,
                    r.get(3)?,
                    r.get(4)?,
                ));
            }
        }
        2 => rows.push(event_row(
            &scope,
            &r.get::<_, String>(1)?,
            r.get(2)?,
            r.get(3)?,
        )),
        3 => {
            let msg: HistoryMessage = serde_json::from_str(&r.get::<_, String>(5)?)?;
            if msg.scope != scope
                || msg.event_id != r.get::<_, String>(1)?
                || msg.revision != r.get::<_, i64>(2)?
                || msg.branch != r.get::<_, String>(3)?
                || msg.seq != r.get::<_, i64>(4)?
            {
                return Err(invalid("inconsistent revision identity in payload"));
            }
            rows.push(revision_row(&msg)?);
            rows.extend(lexical_rows(&msg)?);
        }
        4 => {
            let raw: Vec<u8> = r.get(5)?;
            let (chunks, remainder) = raw.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(invalid("malformed vector bytes"));
            }
            let vector: Vec<_> = chunks.iter().copied().map(f32::from_le_bytes).collect();
            let key = (r.get(1)?, r.get(2)?, r.get(3)?);
            rows.push(vector_row(&scope, &r.get::<_, String>(4)?, &key, &vector)?);
        }
        5 => {
            let receipt: WriteReceipt = serde_json::from_str(&r.get::<_, String>(3)?)?;
            let digest: Vec<u8> = r.get(2)?;
            if receipt.scope != scope || digest.len() != 32 {
                return Err(invalid("malformed idempotency receipt"));
            }
            rows.push(receipt_row(&r.get::<_, String>(1)?, &digest, &receipt)?);
        }
        _ => unreachable!("table index checked against TABLES"),
    }
    Ok(())
}

#[cfg(test)]
#[path = "legacy_tests.rs"]
mod tests;
