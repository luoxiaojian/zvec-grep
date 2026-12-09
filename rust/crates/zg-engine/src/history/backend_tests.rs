use super::*;
use tempfile::tempdir;

fn sample(id: usize) -> Row {
    Row {
        id: format!("k{id:06}"),
        kind: "revision".into(),
        scope: "home".into(),
        seq: Some(i64::try_from(id).expect("small test id")),
        role: Some("user".into()),
        ..Row::default()
    }
}

#[test]
fn exposed_native_scalars_filter_before_projection_and_survive_reopen() -> HistoryResult<()> {
    let dir = tempdir()?;
    let path = dir.path().join("events");
    let mut a = sample(0);
    a.actor = Some("O'Brien".into());
    a.recorded_ms = Some(-55);
    a.reply_to = Some("line\0break".into());
    a.tool_call_id = Some("~zg:hex:12".into());
    a.session_instance = Some(r#"A\B'"公司"#.into());
    a.term_keys = vec![1, u32::MAX];
    a.embedding_values = vec![-1.0, 0.0, 0.5];
    a.payload = "測\"\\".repeat(524_288);
    let b = Row {
        actor: Some("none".into()),
        ..sample(1)
    };
    {
        let mut writer = Backend::open(&path)?;
        writer.commit(&[a.clone(), b.clone()], &[])?;
    }
    assert!(!path.with_added_extension("undo").exists());
    let reader = Backend::open(&path)?;
    let pred = format!(
        "kind = 'revision' AND {} AND {} AND {} AND {} AND recorded_ms >= -55 AND recorded_ms < -54 AND term_keys CONTAIN_ANY (4294967295)",
        eq(
            "actor",
            a.actor.as_deref().expect("populated fixture field")
        ),
        eq(
            "reply_to",
            a.reply_to.as_deref().expect("populated fixture field")
        ),
        eq(
            "tool_call_id",
            a.tool_call_id.as_deref().expect("populated fixture field")
        ),
        eq(
            "session_instance",
            a.session_instance
                .as_deref()
                .expect("populated fixture field")
        )
    );
    assert_eq!(reader.query(&pred)?, [a.clone()]);
    let meta = reader.query_meta("scope = 'home' AND role = 'user' AND recorded_ms < 0")?;
    assert_eq!(meta.len(), 1);
    assert_eq!(meta[0].id, a.id);
    assert!(meta[0].payload.is_empty());
    assert!(meta[0].term_keys.is_empty());
    assert!(meta[0].embedding_values.is_empty());
    let rows = reader.get_many(&[b.id.clone(), a.id.clone(), "missing".into()])?;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows.get(&b.id), Some(&b));
    assert_eq!(reader.get(&a.id)?, Some(a));
    Ok(())
}

#[test]
fn native_queries_read_all_pages_without_crossing_scopes() -> HistoryResult<()> {
    let dir = tempdir()?;
    let mut backend = Backend::open(&dir.path().join("events"))?;
    let mut rows: Vec<_> = (0..PAGE * 2 + 17).map(sample).collect();
    rows[1].scope = "outside".into();
    backend.commit(&rows, &[])?;
    let ids: BTreeSet<_> = backend
        .query_meta("scope = 'home'")?
        .into_iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(ids.len(), rows.len() - 1);
    assert!(!ids.contains(&rows[1].id));
    assert_eq!(backend.query_meta("")?.len(), rows.len());
    Ok(())
}

#[test]
fn unfinished_batch_restores_before_images_and_removes_new_rows() -> HistoryResult<()> {
    const CHILD: &str = "ZG_TEST_HISTORY_UNCOMMITTED_WRITE";
    let old = Row {
        payload: "initial".into(),
        ..sample(4)
    };
    let added = sample(5);
    if let Some(path) = std::env::var_os(CHILD) {
        let backend = Backend::open(Path::new(&path))?;
        let undo = Undo {
            restore: vec![old.clone()],
            remove: vec![added.id.clone()],
        };
        utils::atomic_write(&backend.journal, &serde_json::to_vec(&undo)?).map_err(storage)?;
        backend.write_rows(std::slice::from_ref(&added), std::slice::from_ref(&old.id))?;
        fs::write(
            Path::new(&path).with_added_extension("ready"),
            b"uncommitted",
        )?;
        loop {
            std::thread::park();
        }
    }
    let dir = tempdir()?;
    let path = dir.path().join("events");
    Backend::open(&path)?.commit(std::slice::from_ref(&old), &[])?;
    let mut child = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "history::backend::tests::unfinished_batch_restores_before_images_and_removes_new_rows",
        ])
        .env(CHILD, &path)
        .spawn()?;
    let ready = path.with_added_extension("ready");
    let start = std::time::Instant::now();
    while !ready.exists() {
        if let Some(status) = child.try_wait()? {
            return Err(storage(format!(
                "uncommitted history writer exited early: {status}"
            )));
        }
        if start.elapsed() > std::time::Duration::from_secs(30) {
            child.kill()?;
            child.wait()?;
            return Err(storage("timed out waiting for uncommitted history writer"));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // Hard kill while holding both the native collection and transaction lock.
    child.kill()?;
    child.wait()?;
    let mut recovered = Backend::open(&path)?;
    assert_eq!(recovered.get(&added.id)?, None);
    assert_eq!(recovered.get(&old.id)?, Some(old.clone()));
    recovered.commit(&[], &[added.id, old.id.clone()])?;
    assert_eq!(recovered.get(&old.id)?, None);
    Ok(())
}
