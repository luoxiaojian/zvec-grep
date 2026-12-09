use super::*;
use crate::history::types::{EventEnvelope, HistoryFilter};
use serde_json::json;
use tempfile::tempdir;

fn message(id: &str, order: i64, role: &str) -> HistoryMessage {
    serde_json::from_value(json!({
        "scope":"u","branch":"main","snapshot":7,"event_id":id,"revision":1,"seq":order+1,
        "session_instance":"s","source_order":order,"role":role, "metadata":null,"extra":{},
        "recorded_time":{"literal":"2026-12-09"},
        "parts":[{"part_id":"p","kind":"text","text":id}]
    }))
    .unwrap()
}

#[test]
fn relations_respect_explicit_links_visibility_projections_and_input_budget() {
    let mut turns = vec![
        message("question", 0, "user"),
        message("call", 1, "assistant"),
        message("other", 2, "user"),
        message("result", 3, "tool"),
        message("answer", 4, "assistant"),
        message("x", 5, "user"),
        message("y", 6, "assistant"),
        message("z", 7, "user"),
    ];
    turns[1].tool_call_id = Some("build".into());
    turns[3].tool_call_id = Some("build".into());
    turns[4].reply_to = Some("question".into());
    turns[7].session_instance = "another".into();
    let attributed = keys(&turns, HistoryVectorProjection::Attributed, 1024, "p").unwrap();
    assert_eq!(
        attributed
            .iter()
            .map(|k| (k.participants, k.relation))
            .collect::<Vec<_>>(),
        [
            ([0, 4], TurnRelation::Reply),
            ([1, 3], TurnRelation::ToolCall),
            ([5, 6], TurnRelation::Adjacent)
        ]
    );
    assert_eq!(
        attributed[0].text,
        "[2026-12-09] user: question\n[2026-12-09] assistant: answer"
    );
    let body = keys(&turns, HistoryVectorProjection::Body, 9, "p").unwrap();
    assert_eq!(body.len(), 1);
    assert_eq!(body[0].text, "x\ny");
    // Removing a visibility-filtered parent must not interpolate across an order gap.
    assert!(
        keys(
            &[turns[0].clone(), turns[4].clone()],
            HistoryVectorProjection::Body,
            1,
            "p"
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        keys(
            &[turns[1].clone(), turns[4].clone()],
            HistoryVectorProjection::Body,
            1024,
            "p"
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        keys(
            &[turns[0].clone(), turns[2].clone()],
            HistoryVectorProjection::Body,
            1024,
            "p"
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn cache_identity_follows_both_revisions_and_erasing_either_end_removes_the_vector() {
    for target in ["parent", "child"] {
        let dir = tempdir().unwrap();
        let mut store = HistoryStore::new(&dir.path().join("history"));
        let event = |value| serde_json::from_value::<EventEnvelope>(value).unwrap();
        for (id, order, role) in [("parent", 0, "user"), ("child", 1, "assistant")] {
            let mut value = serde_json::to_value(message(id, order, role)).unwrap();
            value["idempotency_key"] = json!(id);
            value["kind"] = json!("append");
            store.apply(&event(value)).unwrap();
        }
        let at = |store: &HistoryStore, s| {
            keys(
                &store.messages("u", "main", s).unwrap(),
                HistoryVectorProjection::Body,
                1024,
                "profile",
            )
            .unwrap()
        };
        let original = at(&store, 2).pop().unwrap();
        let mut edit = serde_json::to_value(message("parent", 0, "user")).unwrap();
        edit["idempotency_key"] = json!("edit");
        edit["kind"] = json!("revise");
        edit["expected_revision"] = json!(1);
        edit["parts"][0]["text"] = json!("new");
        store.apply(&event(edit)).unwrap();
        let updated = at(&store, 3).pop().unwrap();
        assert_eq!(at(&store, 2)[0].row_id, original.row_id);
        assert_ne!(original.row_id, updated.row_id);
        assert_eq!(updated.text, "new\nchild");
        let filter = HistoryFilter {
            role: Some("assistant".into()),
            ..Default::default()
        };
        let visible = store.messages_filtered("u", "main", 3, &filter).unwrap();
        assert!(
            keys(&visible, HistoryVectorProjection::Body, 1024, "profile")
                .unwrap()
                .is_empty()
        );
        let ids = [original.row_id, updated.row_id];
        let rows = ids
            .iter()
            .map(|id| Row {
                id: id.clone(),
                kind: "related_vector".into(),
                scope: "u".into(),
                event: Some("child".into()),
                reply_to: Some("parent".into()),
                embedding_values: vec![1.],
                ..Default::default()
            })
            .collect::<Vec<_>>();
        store.backend().unwrap().commit(&rows, &[]).unwrap();
        let expected = if target == "parent" { 2 } else { 1 };
        store.apply(&event(json!({"scope":"u","kind":"erase","event_id":target,"expected_revision":expected,"idempotency_key":"erase"}))).unwrap();
        assert!(at(&store, 2).is_empty());
        assert!(at(&store, 4).is_empty());
        assert!(store.backend().unwrap().get_many(&ids).unwrap().is_empty());
    }
}

#[test]
fn one_vote_per_source_keeps_the_best_single_span_and_original_text() {
    use crate::history::search::HistoryRouteScore;
    let msg = message("source", 0, "user");
    let base = Member::from_message(&msg, "p").unwrap();
    let mut low = base.span(&(0..3));
    low.vector = Some(HistoryRouteScore {
        rank: 5,
        score: 0.6,
    });
    let mut high = base.span(&(3..6));
    high.vector = Some(HistoryRouteScore {
        rank: 1,
        score: 0.9,
    });
    let mut nominee = Member::from_message(&msg, "p").unwrap();
    nominee.related = Some(HistoryRelatedScore {
        rank: 2,
        score: 0.7,
        relation: TurnRelation::Reply,
        partner: "child".into(),
        partner_revision: 2,
    });
    let spans = BTreeMap::from([((low.key(), 0), low), ((high.key(), 3), high)]);
    let mut result = attach_votes(spans, vec![nominee]);
    assert_eq!(result.len(), 2);
    let (_, other) = result.pop_first().unwrap();
    assert!(other.related.is_none());
    assert_eq!(other.text, "sou");
    let (_, winner) = result.pop_first().unwrap();
    assert_eq!(winner.evidence.byte_start, 3);
    assert_eq!(winner.text, "rce");
    assert_eq!(winner.related.as_ref().unwrap().partner, "child");
    assert_eq!(winner.vector.as_ref().unwrap().rank, 1);
}

#[test]
fn empty_partner_set_preserves_every_baseline_candidate_decision_and_hit() {
    use crate::history::search::{HistoryRouteScore, pack};
    let msg = message("long-tool", 0, "tool");
    let mut req = HistorySearch::new("u".into(), "tool".into());
    req.limit = 8;
    let spans = || {
        let m = Member::from_message(&msg, "p").unwrap();
        [(0..4, 2), (4..9, 1)]
            .into_iter()
            .map(|(range, rank)| {
                let mut span = m.span(&range);
                span.vector = Some(HistoryRouteScore { rank, score: 1.0 });
                ((span.key(), span.evidence.byte_start), span)
            })
            .collect::<SpanMap>()
    };
    let original = pack(&req, msg.snapshot, spans().into_values().collect(), None);
    let same = pack(
        &req,
        msg.snapshot,
        attach_votes(spans(), Vec::new()).into_values().collect(),
        None,
    );
    assert_eq!(same, original);
    assert_eq!(same.candidates.len(), 2);
}
