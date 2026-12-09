use serde_json::json;
use tempfile::tempdir;

use super::*;
use crate::history::types::EventEnvelope;

fn append(id: &str, texts: &[&str]) -> EventEnvelope {
    let parts: Vec<_> = texts.iter().enumerate().map(|(i,text)|
        json!({"part_id":i.to_string(),"kind":if i==0 {"text"} else {"caption"},"text":text})).collect();
    serde_json::from_value(json!({"scope":"s","kind":"append","event_id":id,"idempotency_key":id,
        "session_instance":"chat","source_order":0,"actor":"A","role":"user","recorded_time":{"literal":"t"},
        "parts":parts})).expect("fixture")
}
fn seed(id: &str, snapshot: i64, part: &str, from: usize, to: usize) -> EvidenceRef {
    EvidenceRef {
        scope: "s".into(),
        branch: "main".into(),
        snapshot,
        event_id: id.into(),
        revision: 1,
        part_id: part.into(),
        byte_start: from,
        byte_end: to,
    }
}
fn request(snapshot: i64, seeds: Vec<EvidenceRef>, max_bytes: usize) -> HistoryContextRequest {
    HistoryContextRequest {
        scope: "s".into(),
        branch: "main".into(),
        snapshot,
        seeds,
        max_bytes,
    }
}

#[test]
fn complete_event_expansion_preserves_order_spans_and_actual_byte_budget() {
    let dir = tempdir().expect("temp");
    let mut store = HistoryStore::new(&dir.path().join("h"));
    store
        .apply_batch(&[append("a", &["A: 花", "猫", ""]), append("b", &["1"])])
        .expect("append");
    let expected = "[t] A: 花\n[t] A: 猫\n[t] A: 1";
    let req = request(
        2,
        vec![
            seed("a", 2, "1", 0, 3),
            seed("b", 2, "0", 0, 1),
            seed("a", 2, "0", 3, 6),
        ],
        expected.len(),
    );
    let answer = assemble(&store, &req).expect("context");
    assert_eq!(answer.context, expected);
    assert_eq!(answer.returned_bytes, expected.len());
    assert_eq!(answer.hits.len(), 3);
    assert_eq!(answer.decisions[0].seed_ranks, vec![1, 3]);
    assert_eq!(answer.decisions[0].action, AssemblyAction::WholeEvent);
    for hit in answer.hits {
        assert_eq!(
            store.read("s", "main", &hit.evidence).expect("source"),
            hit.text
        );
    }
}

#[test]
fn long_event_falls_back_to_unique_utf8_seed_ranges() {
    let dir = tempdir().expect("temp");
    let mut store = HistoryStore::new(&dir.path().join("h"));
    store
        .apply(&append(
            "a",
            &["abcdefghijklmno abcdefghijklmno", "long tool output"],
        ))
        .expect("append");
    let expected = "[t] A: cde\n[t] A: ab";
    let seeds = vec![
        seed("a", 1, "0", 2, 5),
        seed("a", 1, "0", 0, 4),
        seed("a", 1, "0", 2, 5),
    ];
    let answer = assemble(&store, &request(1, seeds, expected.len())).expect("context");
    assert_eq!(answer.context, expected);
    assert_eq!(answer.decisions[0].action, AssemblyAction::SeedSpans);
    assert_eq!(answer.decisions[0].delivered.len(), 2);
    assert!(answer.decisions[0].whole_bytes > expected.len());
}

#[test]
fn cap_applies_to_distinct_delivered_events_and_fences_withdrawn_sources() {
    let dir = tempdir().expect("temp");
    let mut store = HistoryStore::new(&dir.path().join("h"));
    let ids: Vec<_> = (0..21).map(|i| i.to_string()).collect();
    let events: Vec<_> = ids.iter().map(|id| append(id, &["甲"])).collect();
    store.apply_batch(&events).expect("batch");
    let req = request(
        21,
        ids.iter().map(|id| seed(id, 21, "0", 0, 3)).collect(),
        1_000,
    );
    let answer = assemble(&store, &req).expect("context");
    assert_eq!(answer.hits.len(), 20);
    assert_eq!(
        answer.decisions.last().expect("last").action,
        AssemblyAction::EventLimit
    );
    let mut forged = req.clone();
    forged.seeds[0].branch = "different".into();
    assert!(assemble(&store, &forged).is_err());
    let mut invalid = req.clone();
    invalid.seeds[0].byte_end = 1;
    assert!(assemble(&store, &invalid).is_err());
    let mut future = req.clone();
    future.snapshot = 20;
    for reference in &mut future.seeds {
        reference.snapshot = 20;
    }
    assert!(assemble(&store, &future).is_err());
    let retract=serde_json::from_value(json!({"kind":"retract","scope":"s","idempotency_key":"stop","event_id":"0","expected_revision":1})).expect("fixture");
    store.apply(&retract).expect("retract");
    assert!(assemble(&store, &req).is_err());
}
