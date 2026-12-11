use super::*;

fn turn(id: &str, speaker: Option<&str>, text: String) -> SessionTurn {
    SessionTurn {
        id: id.into(),
        speaker: speaker.map(str::to_owned),
        text,
        caption: None,
    }
}

fn request(turns: Vec<SessionTurn>) -> HistorySessionWrite {
    HistorySessionWrite {
        scope: "s".into(),
        branch: "main".into(),
        session_instance: "day".into(),
        recorded_time: None,
        expected_snapshot: None,
        turns,
    }
}

#[test]
fn transcript_maps_every_original_byte_in_order_across_unicode_splits() {
    let mut first = turn("1", Some("玉"), "玉:  原文\n".into());
    first.caption = Some("小猫".into());
    let mut long = turn("long", Some("J"), "अ  🐈汉 abc\t".repeat(240));
    long.caption = Some("图".repeat(512));
    let input = [
        first,
        turn("2", None, "ok".into()),
        long,
        turn("empty", None, String::new()),
    ];
    let blocks = blocks(&input).expect("block transcript");
    assert_eq!(blocks[0].text, "玉:  原文\n [image: 小猫]\nok");
    assert!(blocks.iter().all(|b| b.text.len() <= BLOCK_BYTES));
    for t in &input {
        for (part, original) in [
            (SourcePart::Body, Some(&t.text)),
            (SourcePart::Caption, t.caption.as_ref()),
        ] {
            let Some(original) = original else { continue };
            let mut offset = 0;
            let mut count = 0;
            for block in &blocks {
                for m in block
                    .members
                    .iter()
                    .filter(|m| m.turn_id == t.id && m.part == part)
                {
                    assert_eq!(m.source_start, offset);
                    assert_eq!(
                        block.text[m.byte_start..m.byte_end],
                        original[m.source_start..m.source_end]
                    );
                    offset = m.source_end;
                    count += 1;
                }
            }
            assert_eq!(offset, original.len());
            assert!(count > 0);
        }
    }
}

#[test]
fn sessions_are_idempotent_versioned_and_branch_local() {
    let dir = tempfile::tempdir().expect("temporary workspace");
    let mut store = HistoryStore::new(&dir.path().join("history"));
    let long = turn("1", Some("Pat"), "x".repeat(1350));
    let tail = turn("2", Some("Lee"), "needle ".repeat(60));
    let mut input = request(vec![long, tail.clone()]);
    input.expected_snapshot = Some(0);
    let first = apply(&store, &input).expect("apply session");
    assert_eq!(
        (first.snapshot, first.changed_blocks, first.blocks.len()),
        (1, 2, 2)
    );
    assert!(
        store
            .messages("s", "main", 0)
            .expect("visible messages")
            .is_empty()
    );
    assert!(first.blocks.iter().all(|b| {
        store
            .event("s", "main", 1, &b.event_id)
            .expect("visible block")
            .seq
            == 1
    }));
    assert_eq!(first.blocks[0].revision, 1);
    assert_eq!(
        apply(&store, &input).expect("apply session").changed_blocks,
        0
    );
    input.turns[1].text.push_str("changed");
    assert!(apply(&store, &input).is_err());
    input.expected_snapshot = Some(first.snapshot);
    let edit = apply(&store, &input).expect("apply session");
    assert_eq!(edit.changed_blocks, 1);
    assert_eq!(edit.blocks[0], first.blocks[0]);
    assert_eq!(edit.blocks[1].revision, 2);
    assert_eq!(edit.blocks[1].event_id, first.blocks[1].event_id);
    input.expected_snapshot = None;

    let fork = serde_json::from_value(json!({"scope":"s","kind":"fork","branch":"fork","parent_branch":"main","idempotency_key":"fork"})).expect("event fixture");
    store.apply(&fork).expect("apply source event");
    input.turns.truncate(1);
    let shrink = apply(&store, &input).expect("apply session");
    assert_eq!((shrink.blocks.len(), shrink.changed_blocks), (1, 1));
    let tail_id = &first.blocks[1].event_id;
    assert_tail_retired_on_main(&store, shrink.snapshot, first.snapshot, tail_id, &tail.text);

    let mut fork_input = input.clone();
    fork_input.branch = "fork".into();
    fork_input.turns.push(turn("f", None, "fork ".repeat(70)));
    fork_input.turns.push(turn("g", None, "g".repeat(1300)));
    let fork = apply(&store, &fork_input).expect("apply session");
    input
        .turns
        .extend([tail.clone(), turn("end", None, "z".repeat(1300))]);
    let restored = apply(&store, &input).expect("apply session");
    assert_eq!(restored.blocks[1].event_id, *tail_id);
    assert!(restored.blocks[1].revision > fork.blocks[1].revision);
    assert_ne!(restored.blocks[2].event_id, fork.blocks[2].event_id);
    assert!(
        store
            .event("s", "fork", restored.snapshot, tail_id)
            .expect("visible block")
            .parts[0]
            .text
            .contains("fork")
    );
    assert_eq!(
        store
            .lexical_parts("s", "main", restored.snapshot, "needle", 10)
            .expect("search at snapshot")
            .len(),
        1
    );
    input.turns.clear();
    let empty = apply(&store, &input).expect("apply session");
    assert_eq!(empty.changed_blocks, 3);
    assert!(
        store
            .messages("s", "main", empty.snapshot)
            .expect("visible messages")
            .is_empty()
    );
    assert_eq!(
        apply(&store, &input).expect("apply session").changed_blocks,
        0
    );
}

fn assert_tail_retired_on_main(
    store: &HistoryStore,
    now: i64,
    original: i64,
    tail_id: &str,
    original_tail: &str,
) {
    assert!(store.event("s", "main", now, tail_id).is_err());
    assert_eq!(
        store
            .messages("s", "main", now)
            .expect("visible messages")
            .len(),
        1
    );
    assert!(
        store
            .lexical_parts("s", "main", now, "needle", 10)
            .expect("search at snapshot")
            .is_empty()
    );
    assert_eq!(
        store
            .event("s", "main", original, tail_id)
            .expect("visible block")
            .parts[0]
            .text,
        format!("Lee: {original_tail}")
    );
    assert_eq!(
        store
            .lexical_parts("s", "fork", now, "needle", 10)
            .expect("search at snapshot")
            .len(),
        1
    );
}

#[test]
fn rejects_mixed_or_duplicate_sources_without_overwriting_history() {
    let dir = tempfile::tempdir().expect("temporary workspace");
    let mut store = HistoryStore::new(&dir.path().join("history"));
    let one = turn("id", None, "first".into());
    let mut input = request(vec![one.clone(), one]);
    assert!(apply(&store, &input).is_err());
    input.turns.pop();
    let mut raw: EventEnvelope = serde_json::from_value(json!({"scope":"s","kind":"append","event_id":"raw","idempotency_key":"write","role":"user","session_instance":"day","source_order":1,"parts":[{"part_id":"body","kind":"text","text":"original"}]})).expect("event fixture");
    store.apply(&raw).expect("apply source event");
    assert!(apply(&store, &input).is_err());
    assert_eq!(
        store.snapshot("s", "main", None).expect("current snapshot"),
        1
    );
    input.session_instance = "another".into();
    let session = apply(&store, &input).expect("apply session");
    raw.session_instance = Some("another".into());
    raw.idempotency_key = "mix".into();
    raw.event_id = Some("other".into());
    assert!(store.apply(&raw).is_err());
    raw.event_id = Some(session.blocks[0].event_id.clone());
    raw.kind = EventKind::Revise;
    raw.expected_revision = Some(1);
    assert!(store.apply(&raw).is_err());
    assert_eq!(
        store.snapshot("s", "main", None).expect("current snapshot"),
        session.snapshot
    );
}

#[test]
fn competing_session_writers_publish_one_complete_version() {
    let dir = tempfile::tempdir().expect("temporary workspace");
    let path = dir.path().join("history");
    let store = HistoryStore::new(&path);
    let input = request(vec![turn("original", None, "source".into())]);
    let original = apply(&store, &input).expect("apply session");
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|threads| {
        let mut tasks = Vec::new();
        for choice in ["left", "right"] {
            let mut next = input.clone();
            next.expected_snapshot = Some(original.snapshot);
            next.turns[0].text = choice.to_owned();
            next.turns.extend([
                turn("a", None, choice.repeat(340)),
                turn("b", None, choice.repeat(340)),
            ]);
            let store = HistoryStore::new(&path);
            let gate = &gate;
            tasks.push(threads.spawn(move || {
                gate.wait();
                apply(&store, &next)
            }));
        }
        let outcomes = tasks
            .into_iter()
            .map(|t| t.join().expect("writer thread"))
            .collect::<Vec<_>>();
        assert_eq!(outcomes.iter().filter(|r| r.is_ok()).count(), 1);
        let winner = outcomes
            .iter()
            .find_map(|r| r.as_ref().ok())
            .expect("winning session");
        assert_eq!(winner.snapshot, original.snapshot + 1);
        assert!(winner.blocks.len() > 1);
        assert!(winner.blocks.iter().all(|b| {
            store
                .event("s", "main", winner.snapshot, &b.event_id)
                .expect("visible block")
                .seq
                == winner.snapshot
        }));
        assert_eq!(
            store
                .messages("s", "main", original.snapshot)
                .expect("visible messages")
                .len(),
            1
        );
    });
}

#[test]
fn ordinary_preexisting_reserved_id_keeps_its_role_revisions_and_replays() {
    let dir = tempfile::tempdir().expect("temporary workspace");
    let mut store = HistoryStore::new(&dir.path().join("history"));
    // Even the exact ordinal-zero ID and a raw role of "session" are insufficient
    // to identify an owned block. Simulate a prior unrestricted history writer.
    let id = block_id("main", "day", 0);
    let mut raw: EventEnvelope = serde_json::from_value(json!({
        "scope":"s","kind":"append","event_id":id,"idempotency_key":"old",
        "session_instance":"day","source_order":0,"role":"session",
        "parts":[{"part_id":"body","kind":"text","text":"legacy body"}]
    }))
    .expect("event fixture");
    let original = events::commit_batch(
        &mut store.backend().expect("backend"),
        std::slice::from_ref(&raw),
        Some(0),
    )
    .expect("unrestricted legacy write")
    .remove(0);
    assert_eq!(store.apply(&raw).expect("legacy replay"), original);
    raw.kind = EventKind::Revise;
    raw.expected_revision = Some(1);
    raw.idempotency_key = "edit".into();
    raw.parts[0].text = "edited body".into();
    let updated = store.apply(&raw).expect("legacy revision");
    assert_eq!(updated.revision, Some(2));
    let message = store
        .event("s", "main", updated.visible_seq, &id)
        .expect("updated legacy event");
    assert_eq!(message.transcript_speaker(), "session");
    assert!(!managed(&message));
    assert!(apply(&store, &request(vec![turn("a", None, "other".into())])).is_err());
}
