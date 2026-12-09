use rusqlite::params;
use serde_json::json;
use tempfile::tempdir;

use super::*;

const SCHEMA: &str = "
    PRAGMA application_id=1514621001;
    CREATE TABLE scopes(scope TEXT PRIMARY KEY,head INTEGER NOT NULL);
    CREATE TABLE branches(scope TEXT,name TEXT,parent TEXT,fork_seq INTEGER,created INTEGER,
        PRIMARY KEY(scope,name));
    CREATE TABLE events(scope TEXT,event TEXT,latest_revision INTEGER,hidden INTEGER,
        PRIMARY KEY(scope,event));
    CREATE TABLE revisions(scope TEXT,event TEXT,revision INTEGER,branch TEXT,seq INTEGER,payload TEXT,
        PRIMARY KEY(scope,event,revision));
    CREATE TABLE receipts(scope TEXT,key TEXT,digest BLOB,receipt TEXT,PRIMARY KEY(scope,key));
    CREATE TABLE parts(pk INTEGER PRIMARY KEY,scope TEXT,event TEXT,revision INTEGER,part TEXT,term_count INTEGER);
    CREATE TABLE vectors(part_pk INTEGER,profile TEXT,vector BLOB,PRIMARY KEY(part_pk,profile)) WITHOUT ROWID;
    CREATE TABLE postings(term TEXT,part_pk INTEGER,tf INTEGER,PRIMARY KEY(term,part_pk)) WITHOUT ROWID;
";

fn fixture(path: &Path, version: i64) -> HistoryResult<(HistoryMessage, WriteReceipt)> {
    let db = Connection::open(path)?;
    db.execute_batch(SCHEMA)?;
    db.pragma_update(None, "user_version", version)?;
    if version == 2 {
        // v2 added generated projections; v1 and v2 have identical payloads.
        for (name, field) in [
            ("session_instance", "session_instance"),
            ("role", "role"),
            ("actor", "actor"),
            ("recorded_ms", "recorded_time.normalized_unix_ms"),
        ] {
            db.execute_batch(&format!(
                "ALTER TABLE revisions ADD COLUMN {name} AS (json_extract(payload,'$.{field}'));"
            ))?;
        }
    }
    db.execute_batch(
        "INSERT INTO scopes VALUES('u',5);
        INSERT INTO branches VALUES('u','child','main',1,2);
        INSERT INTO events VALUES('u','A',2,0),('u','B',1,1),('u','C',1,2);",
    )?;
    let original: HistoryMessage = serde_json::from_value(json!({
        "scope":"u","branch":"main","snapshot":1,"event_id":"A","revision":1,"seq":1,
        "session_instance":"s","source_order":9,"role":"user","actor":"O'Brien",
        "recorded_time":{"literal":"raw","normalized_unix_ms":12},
        "parts":[{"part_id":"p","kind":"caption","text":"骑车 $120", "x":{"v":true}}],
        "metadata":{"type":"photo"},"extra":{"order":[3,2]}
    }))?;
    let mut edit = original.clone();
    edit.revision = 2;
    edit.seq = 3;
    edit.snapshot = 3;
    edit.actor = None;
    edit.parts[0].text = "revised".to_owned();
    for msg in [&original, &edit] {
        db.execute(
            "INSERT INTO revisions VALUES(?1,?2,?3,?4,?5,?6)",
            params![
                msg.scope,
                msg.event_id,
                msg.revision,
                msg.branch,
                msg.seq,
                serde_json::to_string(msg)?
            ],
        )?;
    }
    let receipt = WriteReceipt {
        scope: "u".into(),
        branch: "main".into(),
        event_id: Some("A".into()),
        revision: Some(1),
        visible_seq: 1,
    };
    db.execute(
        "INSERT INTO receipts VALUES('u','a',?1,?2)",
        params![&[9_u8; 32][..], serde_json::to_string(&receipt)?],
    )?;
    db.execute_batch("INSERT INTO parts VALUES(1,'u','A',1,'p',2);")?;
    let vector: Vec<u8> = [0.25_f32, -0.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    db.execute("INSERT INTO vectors VALUES(1,'potion',?1)", [vector])?;
    Ok((original, receipt))
}

#[test]
fn imports_both_schema_versions_without_modifying_the_source() -> HistoryResult<()> {
    for version in [1, 2] {
        let dir = tempdir()?;
        let path = dir.path().join("events.sqlite");
        let (source, receipt) = fixture(&path, version)?;
        let before = fs::read(&path)?;
        let native = dir.path().join("native");
        let mut db = Backend::open(&native)?;
        migrate_if_needed(&mut db, &path)?;
        let vector = vector_row(
            "u",
            "potion",
            &("A".to_string(), 1, "p".to_string()),
            &[0.25, -0.5],
        )?;
        let mut expected = vec![
            scope_row("u", 5),
            branch_row("u", "child", "main", 1, 2),
            event_row("u", "A", 2, 0),
            event_row("u", "B", 1, 1),
            event_row("u", "C", 1, 2),
            revision_row(&source)?,
            receipt_row("a", &[9; 32], &receipt)?,
            vector,
        ];
        expected.extend(lexical_rows(&source)?);
        for row in expected {
            let actual = db.get(&row.id)?.expect("published row");
            assert_eq!(actual, row);
        }
        db.commit(&[scope_row("u", 7)], &[])?;
        drop(db);
        let mut db = Backend::open(&native)?;
        migrate_if_needed(&mut db, &path)?;
        let head = scope_row("u", 7);
        assert_eq!(db.get(&head.id)?.expect("scope exists").seq, head.seq);
        assert_eq!(fs::read(&path)?, before);
        for suffix in ["-wal", "-shm", "-journal"] {
            assert!(!sidecar(&path, suffix).exists());
        }
    }
    Ok(())
}

#[test]
fn partially_imported_rows_are_reconciled_after_source_erasure() -> HistoryResult<()> {
    let dir = tempdir()?;
    let path = dir.path().join("events.sqlite");
    let (source, _) = fixture(&path, 1)?;
    let old = Connection::open(&path)?;
    old.execute_batch("UPDATE receipts SET digest=x'00';")?;
    let mut db = Backend::open(&dir.path().join("native"))?;
    assert!(migrate_if_needed(&mut db, &path).is_err());
    let original = revision_row(&source)?;
    assert!(db.get(&original.id)?.is_some());
    let missing = dir.path().join("missing.sqlite");
    assert!(migrate_if_needed(&mut db, &missing).is_err());
    old.execute_batch(
        "DELETE FROM revisions; DELETE FROM vectors; DELETE FROM parts;
        UPDATE events SET hidden=2 WHERE event='A';
        UPDATE receipts SET digest=zeroblob(32);",
    )?;
    drop(old);
    migrate_if_needed(&mut db, &path)?;
    assert!(db.get(&original.id)?.is_none());
    for row in lexical_rows(&source)? {
        assert!(db.get(&row.id)?.is_none());
    }
    Ok(())
}

#[test]
fn foreign_database_and_late_legacy_copy_cannot_replace_native_history() -> HistoryResult<()> {
    let dir = tempdir()?;
    let foreign = dir.path().join("foreign.sqlite");
    Connection::open(&foreign)?.execute("CREATE TABLE x(n)", [])?;
    let mut db = Backend::open(&dir.path().join("native"))?;
    assert!(migrate_if_needed(&mut db, &foreign).is_err());
    assert!(db.query_meta("")?.is_empty());
    let existing = scope_row("preexisting", 2);
    db.commit(&[existing], &[])?;
    let path = dir.path().join("events.sqlite");
    fixture(&path, 2)?;
    assert!(migrate_if_needed(&mut db, &path).is_err());
    assert!(db.get(MARKER)?.is_none());
    Ok(())
}

#[test]
fn active_wal_frames_are_imported_without_touching_original_sidecars() -> HistoryResult<()> {
    let dir = tempdir()?;
    let path = dir.path().join("events.sqlite");
    fixture(&path, 1)?;
    let old = Connection::open(&path)?;
    old.pragma_update(None, "journal_mode", "WAL")?;
    old.execute("UPDATE scopes SET head=10", [])?;
    let files = [path.clone(), sidecar(&path, "-wal"), sidecar(&path, "-shm")];
    let before = files
        .each_ref()
        .map(|p| fs::read(p).expect("read test database files"));
    let mut db = Backend::open(&dir.path().join("native"))?;
    migrate_if_needed(&mut db, &path)?;
    let expected = scope_row("u", 10);
    assert_eq!(
        db.get(&expected.id)?.expect("scope exists").seq,
        expected.seq
    );
    assert_eq!(
        files
            .each_ref()
            .map(|p| fs::read(p).expect("read test database files")),
        before
    );
    Ok(())
}

#[test]
fn resumes_a_matching_checkpoint_at_the_next_source_revision() -> HistoryResult<()> {
    let dir = tempdir()?;
    let path = dir.path().join("events.sqlite");
    let (original, receipt) = fixture(&path, 1)?;
    let mut staged = vec![
        scope_row("u", 5),
        branch_row("u", "child", "main", 1, 2),
        event_row("u", "A", 2, 0),
        event_row("u", "B", 1, 1),
        event_row("u", "C", 1, 2),
        revision_row(&original)?,
        Progress {
            fingerprint: wal_fingerprint(&path)?,
            table: 3,
            offset: 1,
        }
        .row()?,
    ];
    staged.extend(lexical_rows(&original)?);
    let native = dir.path().join("native");
    Backend::open(&native)?.commit(&staged, &[])?;
    let mut db = Backend::open(&native)?;
    migrate_if_needed(&mut db, &path)?;
    let mut edit = original.clone();
    edit.revision = 2;
    edit.seq = 3;
    edit.snapshot = 3;
    edit.actor = None;
    edit.parts[0].text = "revised".into();
    for expected in [
        revision_row(&original)?,
        revision_row(&edit)?,
        receipt_row("a", &[9; 32], &receipt)?,
    ] {
        assert_eq!(db.get(&expected.id)?.expect("resumed import row"), expected);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn legacy_import_preserves_local_file_boundaries() -> HistoryResult<()> {
    use std::os::unix::fs::symlink;
    let external = tempdir()?;
    let work = tempdir()?;
    let external_db = external.path().join("other.sqlite");
    fixture(&external_db, 2)?;
    let hash = hash_file(&external_db)?;
    let legacy = work.path().join("events.sqlite");
    symlink(&external_db, &legacy)?;
    let mut db = Backend::open(&work.path().join("events.zvec"))?;
    assert!(migrate_if_needed(&mut db, &legacy).is_err());
    assert!(db.query_meta("").expect("empty collection").is_empty());
    fs::remove_file(&legacy)?;
    fs::copy(&external_db, &legacy)?;
    symlink(&external_db, sidecar(&legacy, "-wal"))?;
    assert!(migrate_if_needed(&mut db, &legacy).is_err());
    assert_eq!(hash_file(&external_db)?, hash);
    Ok(())
}
