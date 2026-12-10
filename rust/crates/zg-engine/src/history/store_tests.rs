use serde_json::json;
use tempfile::tempdir;

use super::*;
use crate::history::types::EventKind;

fn event(value: serde_json::Value) -> EventEnvelope {
    serde_json::from_value(value).expect("fixture")
}
fn append(id: &str, text: &str) -> EventEnvelope {
    event(
        json!({"scope":"u","kind":"append","idempotency_key":id,"event_id":id,
        "session_instance":"s1","role":"user","source_order":1,
        "recorded_time":{"literal":"2026-06","precision":"month","x-clock":7},
        "parts":[{"kind":"caption","part_id":"p","text":text,"x-image":"a.png"},
                 {"kind":"image","part_id":"img","image_url":"opaque://img"}],
        "x-endpoint":{"a":[1,2]}}),
    )
}
fn operation(kind: &str, key: &str, id: &str, expected: i64) -> EventEnvelope {
    event(
        json!({"scope":"u","kind":kind,"idempotency_key":key,"event_id":id,"expected_revision":expected}),
    )
}
fn evidence(seq: i64, end: usize) -> EvidenceRef {
    EvidenceRef {
        scope: "u".into(),
        branch: "main".into(),
        snapshot: seq,
        event_id: "e".into(),
        revision: 1,
        part_id: "p".into(),
        byte_start: 0,
        byte_end: end,
    }
}

#[test]
fn source_parts_offsets_and_retries_survive_reopen() {
    let dir = tempdir().expect("dir");
    let path = dir.path().join("history.db");
    let mut store = HistoryStore::new(&path);
    let first = append("e", "骑车 $120");
    let receipt = store.apply(&first).expect("append");
    assert_eq!(receipt.visible_seq, 1);
    assert_eq!(store.apply(&first).expect("retry"), receipt);
    let mut original = append("with-object", "ordered");
    original.metadata = json!({"first":"a","second":"b"});
    let mut reordered = original.clone();
    reordered.metadata = json!({"second":"b","first":"a"});
    assert_eq!(
        store.apply(&original).expect("ordered"),
        store.apply(&reordered).expect("reordered retry")
    );
    let mut conflict = first.clone();
    conflict.role = Some("assistant".into());
    assert!(store.apply(&conflict).is_err());
    drop(store);
    let store = HistoryStore::new(&path);
    let messages = store.messages("u", "main", 1).expect("snapshot");
    assert_eq!(
        store.event("u", "main", 1, "e").expect("source"),
        messages[0]
    );
    assert_eq!(messages[0].parts, first.parts);
    assert_eq!(messages[0].recorded_time, first.recorded_time);
    assert_eq!(messages[0].extra, first.extra);
    assert_eq!(
        store.read("u", "main", &evidence(1, 3)).expect("read"),
        "骑"
    );
    assert!(store.read("u", "main", &evidence(1, 1)).is_err());
    assert!(store.read("other", "main", &evidence(1, 3)).is_err());
    assert!(store.snapshot("u", "main", Some(3)).is_err());
}

#[test]
fn fork_revisions_are_distinct_and_cutoffs_are_isolated() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    db.apply(&append("e", "original")).expect("append");
    db.apply(&event(json!({"scope":"u","branch":"fork","kind":"fork","parent_branch":"main","idempotency_key":"fork"}))).expect("fork");
    let mut a = append("e", "main edit");
    a.kind = EventKind::Revise;
    a.idempotency_key = "edit-main".into();
    a.expected_revision = Some(1);
    let mut b = a.clone();
    b.branch = "fork".into();
    b.idempotency_key = "edit-fork".into();
    b.parts[0].text = "fork edit".into();
    assert_eq!(db.apply(&a).expect("main").revision, Some(2));
    assert_eq!(db.apply(&b).expect("fork").revision, Some(3));
    b.idempotency_key = "stale".into();
    assert!(db.apply(&b).is_err());
    assert!(db.messages("u", "fork", 1).is_err());
    assert_eq!(
        db.messages("u", "fork", 2).expect("original")[0].revision,
        1
    );
    assert_eq!(db.messages("u", "main", 4).expect("main")[0].revision, 2);
    assert_eq!(db.messages("u", "fork", 4).expect("fork")[0].revision, 3);
    let mut wrong = evidence(4, 1);
    wrong.branch = "fork".into();
    wrong.revision = 2;
    assert!(db.read("u", "fork", &wrong).is_err());
}

#[test]
fn long_lexical_queries_union_all_batches_without_changing_bm25_scores() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    db.apply_batch(&[
        append("first", "aaa"),
        append("last", "zzz"),
        append("both", "aaa zzz"),
        append("other", "unrelated"),
    ])
    .expect("write");
    let expected = db
        .lexical_parts("u", "main", 4, "aaa zzz", 10)
        .expect("single batch");
    assert_eq!(expected.len(), 3);
    // Query terms are sorted lexically. Place only non-matching tokens between
    // the two endpoints so both candidate batches contribute and one row overlaps.
    for extra in [30, 31, 63, 129] {
        let mut tokens = vec![String::from("aaa"), String::from("zzz")];
        tokens.extend((0..extra).map(|n| format!("filler{n:03}")));
        assert_eq!(
            db.lexical_parts("u", "main", 4, &tokens.join(" "), 10)
                .expect("full query"),
            expected,
            "different candidates, rank or BM25 score with {extra} fillers",
        );
    }
}

#[test]
fn bad_batch_rolls_back_and_lexical_stats_only_use_snapshot() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    db.apply_batch(&[append("e", "自行车 alpha"), append("f", "alpha beta")])
        .expect("batch");
    let before = db
        .lexical_parts("u", "main", 2, "车 beta", 10)
        .expect("search");
    assert_eq!(before.len(), 2);
    let other = append("future", "beta beta beta");
    db.apply(&other).expect("append");
    let mut hidden = append("hidden", "车 beta");
    hidden.scope = "x".into();
    db.apply(&hidden).expect("append");
    assert_eq!(
        db.lexical_parts("u", "main", 2, "车 beta", 10)
            .expect("search"),
        before
    );
    assert!(
        db.apply_batch(&[append("new", "data"), operation("revise", "bad", "e", 9)])
            .is_err()
    );
    assert_eq!(db.snapshot("u", "main", None).expect("head"), 3);
}

#[test]
fn retraction_fences_snapshots_and_erase_removes_all_retrievable_copies() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    let a = append("e", "private original");
    db.apply(&a).expect("append");
    let key = ("e".to_string(), 1, "p".to_string());
    let values = vec![(key.clone(), vec![1.0, -1.0])];
    db.cache_vectors("u", "p", &values).expect("write cache");
    assert_eq!(
        db.cached_vectors("u", "p", std::slice::from_ref(&key))
            .expect("load")[&key],
        values[0].1
    );
    let selected = vec![("e".to_owned(), 1)];
    db.verify_revisions("u", "main", 1, &selected)
        .expect("visible set");
    db.apply(&operation("retract", "hide", "e", 1))
        .expect("retract");
    assert!(db.read("u", "main", &evidence(1, 7)).is_err());
    assert!(db.event("u", "main", 1, "e").is_err());
    assert!(db.verify_revisions("u", "main", 1, &selected).is_err());
    assert!(db.messages("u", "main", 1).expect("visible").is_empty());
    assert!(
        db.lexical_parts("u", "main", 1, "private", 20)
            .expect("lexical")
            .is_empty()
    );
    assert!(
        db.cached_vectors("u", "p", std::slice::from_ref(&key))
            .expect("load")
            .is_empty()
    );
    let erasure = operation("erase", "purge", "e", 1);
    assert_eq!(
        db.apply(&erasure).expect("purge"),
        db.apply(&erasure).expect("retry")
    );
    db.cache_vectors("u", "p", &values).expect("late embed");
    for kind in ["revision", "lexical", "vector"] {
        let records = db
            .backend()
            .expect("open zvec")
            .query_meta(&super::super::backend::eq("kind", kind))
            .expect("native query");
        assert!(records.is_empty(), "{kind} survived erasure");
    }
    assert_eq!(db.apply(&a).expect("old retry").visible_seq, 1);
    assert!(db.messages("u", "main", 3).expect("empty").is_empty());
}

#[test]
fn concurrent_full_replacements_use_compare_and_swap() {
    use std::{
        sync::{Arc, Barrier},
        thread,
    };
    let dir = tempdir().expect("dir");
    let path = dir.path().join("history.sqlite");
    let mut db = HistoryStore::new(&path);
    db.apply(&append("e", "start")).expect("append");
    let gate = Arc::new(Barrier::new(2));
    let workers: Vec<_> = ["one", "two"]
        .into_iter()
        .map(|writer| {
            let path = path.clone();
            let gate = Arc::clone(&gate);
            thread::spawn(move || {
                let mut db = HistoryStore::new(&path);
                let mut change = append("e", writer);
                change.kind = EventKind::Revise;
                change.expected_revision = Some(1);
                change.idempotency_key = writer.into();
                gate.wait();
                db.apply(&change)
            })
        })
        .collect();
    let results: Vec<_> = workers
        .into_iter()
        .map(|w| w.join().expect("worker"))
        .collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(db.snapshot("u", "main", None).expect("head"), 2);
    assert_eq!(db.event("u", "main", 2, "e").expect("winner").revision, 2);
}

#[test]
fn empty_and_structured_turns_are_preserved_without_false_lexical_matches() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    let mut empty = append("empty", "");
    empty.parts.clear();
    let mut tool = append("tool", "");
    tool.role = Some("tool".into());
    tool.tool_call_id = Some("call-5".into());
    tool.parts = serde_json::from_value(json!([{"kind":"tool_result","part_id":"out","data":{"n":120},"metadata":{"media_type":"application/json"}}])).expect("fixture");
    db.apply_batch(&[empty, tool.clone()]).expect("batch");
    assert!(
        db.event("u", "main", 2, "empty")
            .expect("original")
            .parts
            .is_empty()
    );
    let result = db.event("u", "main", 2, "tool").expect("original");
    assert_eq!(result.parts, tool.parts);
    assert_eq!(result.tool_call_id, tool.tool_call_id);
    assert!(
        db.lexical_parts("u", "main", 2, "120", 20)
            .expect("query")
            .is_empty()
    );
}

#[test]
fn metadata_filters_apply_to_visible_revisions_before_lexical_top_k() {
    let dir = tempdir().expect("dir");
    let mut db = HistoryStore::new(&dir.path().join("h"));
    let mut events = Vec::new();
    for (id, actor, role, session, time, text) in [
        ("before", "A", "user", "s1", Some(9), "helmet helmet"),
        ("inside", "A", "user", "s1", Some(10), "helmet"),
        ("end", "A", "user", "s1", Some(20), "helmet helmet"),
        ("unknown", "A", "user", "s1", None, "helmet helmet"),
        ("other actor", "B", "user", "s1", Some(15), "helmet helmet"),
        (
            "other role",
            "A",
            "assistant",
            "s1",
            Some(15),
            "helmet helmet",
        ),
        (
            "other session",
            "A",
            "user",
            "s2",
            Some(15),
            "helmet helmet",
        ),
    ] {
        let mut msg = append(id, text);
        msg.actor = Some(actor.into());
        msg.role = Some(role.into());
        msg.session_instance = Some(session.into());
        msg.recorded_time
            .as_mut()
            .expect("clock")
            .normalized_unix_ms = time;
        events.push(msg);
    }
    db.apply_batch(&events).expect("append");
    let filter = HistoryFilter {
        actor: Some("A".into()),
        role: Some("user".into()),
        session_instance: Some("s1".into()),
        recorded_from_ms: Some(10),
        recorded_before_ms: Some(20),
        ..HistoryFilter::default()
    };
    let hits = db
        .lexical_parts_filtered("u", "main", 7, "helmet", 1, &filter)
        .expect("search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0.event_id, "inside");
    let messages = db
        .messages_filtered("u", "main", 7, &filter)
        .expect("messages");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].event_id, "inside");
    let mut edit = events[1].clone();
    edit.kind = EventKind::Revise;
    edit.expected_revision = Some(1);
    edit.idempotency_key = "update".into();
    edit.actor = Some("B".into());
    db.apply(&edit).expect("revise");
    assert!(
        db.messages_filtered("u", "main", 8, &filter)
            .expect("snapshot")
            .is_empty()
    );
    assert!(
        db.lexical_parts_filtered("u", "main", 8, "helmet", 1, &filter)
            .expect("snapshot")
            .is_empty()
    );
    assert_eq!(
        db.lexical_parts_filtered("u", "main", 7, "helmet", 1, &filter)
            .expect("replay"),
        hits
    );
}

#[test]
fn filtered_tool_reply_resolves_the_winning_revision_on_each_branch() {
    let dir = tempdir().expect("workspace");
    let mut db = HistoryStore::new(&dir.path().join("events.zvec"));
    let mut msg = append("tool's result", "helmet receipt");
    msg.role = Some("tool".into());
    msg.tool_call_id = Some("call-1".into());
    msg.reply_to = Some("user's question".into());
    msg.source_order = Some(-1);
    db.apply(&msg).expect("append");
    db.apply(&event(json!({"scope":"u","branch":"past","kind":"fork","parent_branch":"main","idempotency_key":"fork"}))).expect("fork");
    let mut edit = msg.clone();
    edit.kind = EventKind::Revise;
    edit.idempotency_key = "changed source".into();
    edit.expected_revision = Some(1);
    edit.tool_call_id = Some("call-2".into());
    db.apply(&edit).expect("edit");
    let filter = HistoryFilter {
        event_id: msg.event_id,
        tool_call_id: msg.tool_call_id,
        reply_to: msg.reply_to,
        source_order_from: Some(-1),
        source_order_before: Some(0),
        ..Default::default()
    };
    for (branch, seq, count) in [("main", 1, 1), ("main", 3, 0), ("past", 3, 1)] {
        let messages = db
            .messages_filtered("u", branch, seq, &filter)
            .expect("vector input");
        let hits = db
            .lexical_parts_filtered("u", branch, seq, "helmet", 1, &filter)
            .expect("BM25");
        assert_eq!(messages.len(), count);
        assert_eq!(hits.len(), count);
    }
    let rows=db.backend().expect("native").query_meta("kind = 'revision' AND source_order >= -1 AND source_order < 0 AND tool_call_id = 'call-2'").expect("native scalar filter");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].revision, Some(2));
}

#[test]
fn query_idfs_follow_the_visible_filtered_corpus_before_top_k() {
    let dir = tempdir().expect("workspace");
    let mut db = HistoryStore::new(&dir.path().join("events.zvec"));
    let mut other = append("other", "helmet bell");
    other.role = Some("assistant".into());
    db.apply_batch(&[append("a", "helmet"), append("b", "helmet bell"), other])
        .expect("fixture");
    let filter = HistoryFilter {
        role: Some("user".into()),
        ..HistoryFilter::default()
    };
    let out = db
        .lexical_matches("u", "main", 3, "helmet bell absent", 1, &filter)
        .expect("fixture");
    assert_eq!(out.parts.len(), 1);
    assert_eq!(out.parts[0].0.event_id, "b");
    for (term, ratio) in [
        ("helmet", 0.5_f64 / 2.5),
        ("bell", 1.5 / 1.5),
        ("absent", 2.5 / 0.5),
    ] {
        assert!((out.query_idfs("helmet bell absent")[term] - ratio.ln_1p()).abs() < 1e-12);
    }
    let past = db
        .lexical_matches("u", "main", 1, "bell", 1, &filter)
        .expect("fixture");
    assert!(past.parts.is_empty());
    assert!((past.query_idfs("bell")["bell"] - 3.0_f64.ln_1p()).abs() < 1e-12);
}
