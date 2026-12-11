use super::passages::ranges;
use super::vector::{bounded_input, check_history_destination, similarity, vector_profile};
use super::*;
use crate::domain::EmbeddingMetric;

fn member(
    event: &str,
    part: &str,
    text: &str,
    lexical: Option<usize>,
    vector: Option<usize>,
) -> Member {
    let evidence = EvidenceRef {
        scope: "test".into(),
        branch: "main".into(),
        snapshot: 42,
        event_id: event.into(),
        revision: 1,
        part_id: part.into(),
        byte_start: 0,
        byte_end: text.len(),
    };
    let score = |rank| HistoryRouteScore { rank, score: 1.0 };
    Member {
        session_block: false,
        evidence,
        role: "user".into(),
        actor: None,
        recorded_time: None,
        text: text.into(),
        lexical: lexical.map(score),
        vector: vector.map(score),
        related: None,
        rare_term_peak: None,
        record_cosine: None,
    }
}

#[test]
fn skips_an_oversized_member_and_counts_utf8_and_separators_exactly() {
    let mut request = HistorySearch::new("test".into(), "spend".into());
    request.max_bytes = "user: $120\nuser: 车".len();
    let candidates = vec![
        member(
            "a",
            "details",
            "a long unrelated tool output",
            Some(1),
            Some(1),
        ),
        member("a", "price", "$120", Some(2), Some(2)),
        member("b", "text", "车", Some(3), Some(3)),
        member("c", "repeat", "车", Some(4), Some(4)),
    ];
    let result = pack(&request, 42, candidates, None);
    assert_eq!(result.context, "user: $120\nuser: 车");
    assert_eq!(result.returned_bytes, request.max_bytes);
    assert_eq!(
        result
            .candidates
            .iter()
            .map(|t| t.decision)
            .collect::<Vec<_>>(),
        [
            HistoryPackDecision::ByteBudget,
            HistoryPackDecision::Returned,
            HistoryPackDecision::Returned,
            HistoryPackDecision::ByteBudget
        ]
    );
    assert_eq!(result.hits[0].evidence.part_id, "price");
}

#[test]
fn protects_a_single_route_hit_without_increasing_candidate_or_delivery_limits() {
    let mut request = HistorySearch::new("test".into(), "total".into());
    request.mode = HistorySearchMode::Hybrid;
    request.limit = 1;
    request.candidate_limit = 2;
    let candidates = || {
        vec![
            member("lights", "text", "$40", Some(1), Some(2)),
            member("helmet", "text", "$120", None, Some(1)),
            member("chain", "text", "$25", Some(2), None),
        ]
    };
    assert_eq!(
        pack(&request, 42, candidates(), None).hits[0]
            .evidence
            .event_id,
        "lights"
    );
    request.vector_reserve = Some(1);
    let result = pack(&request, 42, candidates(), None);
    assert_eq!(result.hits[0].evidence.event_id, "helmet");
    assert_eq!(result.candidates[0].fusion_rank, 2);
    assert_eq!(
        result.candidates[2].decision,
        HistoryPackDecision::CandidateLimit
    );
}

#[test]
fn hybrid_protects_distinct_sources_and_preserves_their_fused_order() {
    let candidates = || {
        vec![
            member("consensus", "p", "both routes", Some(2), Some(20)),
            member("duplicate", "first", "strong vector", None, Some(1)),
            member("duplicate", "second", "same source", None, Some(2)),
            member("lexical", "p", "exact flag", Some(1), None),
            member("semantic", "p", "paraphrase", None, Some(3)),
            member("weak", "p", "weak agreement", Some(3), Some(21)),
        ]
    };
    let mut req = HistorySearch::new("test".into(), "query".into());
    req.mode = HistorySearchMode::Hybrid;
    req.limit = 4;
    req.candidate_limit = 4;
    let ids = |result: HistorySearchResult| {
        result
            .hits
            .into_iter()
            .map(|hit| hit.evidence.event_id)
            .collect::<Vec<_>>()
    };
    let result = pack(&req, 42, candidates(), None);
    assert_eq!(result.hits[0].evidence.event_id, "consensus");
    assert_eq!(result.hits[1].evidence.part_id, "first");
    assert_eq!(
        result.candidates[4].decision,
        HistoryPackDecision::CandidateLimit
    );
    assert_eq!(
        ids(result),
        ["consensus", "duplicate", "lexical", "semantic"]
    );
    req.related_turns = true;
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["consensus", "duplicate", "lexical", "semantic"]
    );
    let with_related_vote = || {
        let mut members = candidates();
        members[0].related = Some(HistoryRelatedScore {
            rank: 1,
            score: 0.9,
            relation: TurnRelation::Reply,
            partner: "previous".into(),
            partner_revision: 1,
        });
        members
    };
    let default_order = pack(&req, 42, with_related_vote(), None);
    req.vector_reserve = Some(0);
    let explicit_fusion = pack(&req, 42, with_related_vote(), None);
    assert_eq!(default_order.candidates, explicit_fusion.candidates);
    assert_eq!(default_order.hits, explicit_fusion.hits);
    req.related_turns = false;
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["consensus", "weak", "duplicate", "lexical"]
    );
    req.vector_reserve = Some(2);
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["duplicate", "duplicate", "consensus", "weak"]
    );
}

#[test]
fn hybrid_protected_oversize_span_allows_a_shorter_fallback_from_the_same_event() {
    let mut req = HistorySearch::new("test".into(), "needle".into());
    req.mode = HistorySearchMode::Hybrid;
    req.limit = 2;
    req.max_bytes = "user: A\nuser: B".len();
    let result = pack(
        &req,
        42,
        vec![
            member(
                "lex",
                "too-long",
                "oversized primary passage",
                Some(1),
                Some(1),
            ),
            member("lex", "short", "A", None, Some(2)),
            member("other", "p", "B", Some(2), None),
        ],
        None,
    );
    assert_eq!(result.context, "user: B\nuser: A");
    assert_eq!(
        result.candidates[0].decision,
        HistoryPackDecision::ByteBudget
    );
}

#[test]
fn auto_reserve_is_hybrid_only_and_explicit_zero_round_trips() {
    let omitted: HistorySearch = serde_json::from_value(serde_json::json!({
        "scope": "s", "query": "q", "mode": "hybrid",
    }))
    .expect("default policy");
    assert_eq!(omitted.vector_reserve, None);
    let mut json = serde_json::to_value(&omitted).expect("request");
    assert!(json.get("vector_reserve").is_none());
    json["vector_reserve"] = 0.into();
    let explicit: HistorySearch = serde_json::from_value(json).expect("explicit zero");
    assert_eq!(explicit.vector_reserve, Some(0));
    assert_eq!(
        serde_json::to_value(&explicit).expect("request")["vector_reserve"],
        0
    );
    for mode in [HistorySearchMode::Lexical, HistorySearchMode::Vector] {
        let mut req = HistorySearch {
            mode,
            ..omitted.clone()
        };
        let candidates = || {
            vec![
                member("a", "1", "one", None, Some(1)),
                member("a", "2", "two", None, Some(2)),
                member("b", "p", "three", None, Some(3)),
            ]
        };
        req.limit = 2;
        assert_eq!(
            pack(&req, 42, candidates(), None).hits[1].evidence.part_id,
            "2"
        );
        req.vector_reserve = Some(0);
        assert!(req.validate().is_ok());
        req.vector_reserve = Some(1);
        assert!(req.validate().is_err());
    }
}

#[test]
fn scope_snapshot_and_remote_permissions_are_explicit() {
    let mut request: HistorySearch =
        serde_json::from_value(serde_json::json!({"scope":"private","query":"q"}))
            .expect("defaults");
    assert_eq!(request, HistorySearch::new("private".into(), "q".into()));
    assert_eq!(
        request.vector_projection,
        HistoryVectorProjection::Attributed
    );
    let body: HistorySearch = serde_json::from_value(serde_json::json!({
        "scope": "private", "query": "q", "vector_projection": "body"
    }))
    .expect("explicit body projection");
    assert_eq!(body.vector_projection, HistoryVectorProjection::Body);
    assert!(!request.allow_remote_history);
    assert_eq!(
        check_history_destination("http/remote", request.allow_remote_history)
            .expect_err("remote history needs explicit consent")
            .code(),
        EngineError::PERMISSION_DENIED
    );
    assert!(check_history_destination("local/potion-retrieval-32m", false).is_ok());
    request.as_of_seq = Some(1);
    request.min_seq = Some(2);
    assert!(request.validate().is_err());
}

#[test]
fn vector_metric_and_utf8_limits_match_model_contracts() {
    assert!(
        (similarity(EmbeddingMetric::Cosine, 2, &[3., 4.], &[6., 8.]).expect("two vectors") - 1.)
            .abs()
            < 1e-8
    );
    assert!(similarity(EmbeddingMetric::Cosine, 2, &[1.], &[2., 3.]).is_err());
    assert!(similarity(EmbeddingMetric::DotProduct, 1, &[f32::NAN], &[1.]).is_err());
    assert_eq!(bounded_input("账单", 4), ("账", true));
}

#[test]
fn long_utf8_tool_result_retrieves_a_late_passage_and_keeps_exact_source_offsets() {
    let text = format!(
        "{}\n\n头盔 helmet price $120\n",
        "unrelated log line\n".repeat(100)
    );
    let m = member("tool", "stdout", &text, None, None);
    let spans = ranges(&text, 64).expect("UTF-8 segments");
    assert!(spans.len() > 10);
    assert_eq!(
        spans.iter().map(|r| &text[r.clone()]).collect::<String>(),
        text
    );
    let hit = lexical_span(&m, "helmet price", 64).expect("matching passage");
    assert!(hit.evidence.byte_start > 1000);
    assert_eq!(
        hit.text,
        &text[hit.evidence.byte_start..hit.evidence.byte_end]
    );
    assert!(hit.text.contains("$120"));
    assert!(ranges("账单", 1).is_err());
}

#[test]
fn body_and_attributed_inputs_share_only_source_spans_and_keep_distinct_caches() {
    let mut m = member("turn-1", "text", "$120", None, None);
    m.actor = Some("Luo".into());
    m.recorded_time =
        Some(serde_json::from_value(serde_json::json!({"literal":"2026-12-09"})).expect("time"));
    let header = m.embedding_header(MAX_PASSAGE_BYTES);
    assert_eq!(
        HistoryVectorProjection::Body.input(&header, &m.text),
        "$120"
    );
    assert_eq!(
        HistoryVectorProjection::Attributed.input(&header, &m.text),
        "[2026-12-09] user | Luo: $120"
    );
    let model = ModelRuntimeManager::new()
        .acquire(crate::models::ModelRuntimeRequest::new(
            "local/potion-retrieval-32m",
            crate::domain::model::ModelConfig::default(),
            None,
        ))
        .expect("catalog lease, no model download");
    let body = vector_profile(&model, HistoryVectorProjection::Body).expect("body profile");
    let attributed =
        vector_profile(&model, HistoryVectorProjection::Attributed).expect("attributed profile");
    assert_ne!(body, attributed);
    assert_eq!(m.span(&(0..m.text.len())).text, "$120");
}

#[test]
fn minmax_scores_use_raw_route_ranges_including_cost_direction_and_missing_routes() {
    let mut req = HistorySearch::new("s".into(), "q".into());
    req.mode = HistorySearchMode::Hybrid;
    req.fusion = HistoryFusion::MinMax;
    req.vector_reserve = Some(0);
    req.related_turns = true;
    let mut top_fts = member("a", "p", "rare keyword", Some(1), Some(3));
    let mut consensus = member("b", "p", "all", Some(2), Some(2));
    let mut dense = member("c", "p", "paraphrase", None, Some(1));
    top_fts.lexical.as_mut().expect("fixture route").score = -12.;
    top_fts.vector.as_mut().expect("fixture route").score = -0.8;
    consensus.lexical.as_mut().expect("fixture route").score = -2.;
    consensus.vector.as_mut().expect("fixture route").score = 0.;
    dense.vector.as_mut().expect("fixture route").score = 0.8;
    consensus.related = Some(HistoryRelatedScore {
        rank: 1,
        score: 0.45,
        relation: TurnRelation::Adjacent,
        partner: "z".into(),
        partner_revision: 1,
    });
    let result = pack(&req, 42, vec![top_fts, consensus, dense], None);
    let expected = [("c", 0.70), ("b", 0.35 + 0.25), ("a", 0.30)];
    for (rank, (trace, (eid, score))) in result.candidates.iter().zip(expected).enumerate() {
        assert_eq!(trace.evidence.event_id, eid);
        assert!((trace.fusion_score - score).abs() < 1e-12);
        assert_eq!(trace.fusion_rank, rank + 1);
    }
    let request: HistorySearch =
        serde_json::from_str(r#"{"scope":"s","query":"q","fusion":"min_max"}"#).expect("fixture");
    assert!(request.validate().is_err());
    let original = HistorySearch::new("s".into(), "q".into());
    let json = serde_json::to_value(&original).expect("fixture");
    assert!(json.get("fusion").is_none());
    assert!(json.get("unique_sources").is_none());
}

#[test]
fn unique_sources_skips_delivered_events_and_accepts_shorter_passages_after_a_budget_miss() {
    let mut req = HistorySearch::new("s".into(), "q".into());
    req.unique_sources = true;
    req.limit = 2;
    req.candidate_limit = 4;
    req.max_bytes = "user: ok\nuser: B".len();
    let candidates = vec![
        member("a", "p1", "too long for the available bytes", Some(1), None),
        member("a", "p2", "ok", Some(2), None),
        member("a", "p3", "x", Some(3), None),
        member("b", "p1", "B", Some(4), None),
        member("c", "p1", "C", Some(5), None),
    ];
    let result = pack(&req, 42, candidates, None);
    assert_eq!(result.context, "user: ok\nuser: B");
    let decisions: Vec<_> = result.candidates.iter().map(|c| c.decision).collect();
    assert_eq!(
        decisions,
        [
            HistoryPackDecision::ByteBudget,
            HistoryPackDecision::Returned,
            HistoryPackDecision::DuplicateSource,
            HistoryPackDecision::Returned,
            HistoryPackDecision::CandidateLimit,
        ]
    );
}

#[test]
fn rare_term_bonus_counts_only_matching_terms_in_the_returned_span() {
    let mut req = HistorySearch::new("s".into(), "common gadget missing".into());
    req.mode = HistorySearchMode::Hybrid;
    req.vector_reserve = Some(0);
    req.rare_term_boost = true;
    assert!(req.validate().is_err());
    req.fusion = HistoryFusion::MinMax;
    assert!(req.validate().is_ok());
    let a = member("a", "p", "COMMON common; gadget elsewhere", None, Some(1));
    let mut short = a.span(&(0..13));
    short.vector = a.vector;
    let mut candidates = vec![
        short,
        member("b", "p", "gadget", None, Some(2)),
        member("c", "p", "unrelated", None, Some(3)),
    ];
    // A query term outside the result pool is the rarest one in this corpus.
    let weights = BTreeMap::from([
        ("common".into(), 1.),
        ("gadget".into(), 3.),
        ("missing".into(), 4.),
    ]);
    fusion::score_rare_terms(candidates.iter_mut(), &weights);
    let result = pack(&req, 42, candidates, None);
    let expected = [("b", 0.75), ("a", 0.25), ("c", 0.)];
    for (c, (eid, feature)) in result.candidates.iter().zip(expected) {
        assert_eq!(c.evidence.event_id, eid);
        assert_eq!(c.rare_term_peak, Some(feature));
        assert!((c.fusion_score - (0.70 + 0.10 * feature)).abs() < 1e-12);
    }
}

#[test]
fn record_similarity_pools_each_revision_and_can_score_lexical_only_nominations() {
    use super::record_similarity::RecordAccumulator;
    let mut records = RecordAccumulator::new(&[1., 0.]);
    records.add_part("a", 2, &[80., 0., 1., 0.]);
    records.add_part("a", 2, &[0., 100.]);
    records.add_part("b", 1, &[-1., 0.]);
    records.add_part("zero", 1, &[0., 0.]);
    records.add_part("cancel", 1, &[1., 0., -1., 0.]);
    let scores = records.finish();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores["a"].0, 2);
    assert!((scores["a"].1 - 2. / 5.0_f64.sqrt()).abs() < 1e-12);
    assert!((scores["b"].1 + 1.).abs() < 1e-12);
    let mut req = HistorySearch::new("s".into(), "q".into());
    req.record_similarity_percent = 25;
    assert!(req.validate().is_err());
    req.fusion = HistoryFusion::MinMax;
    req.mode = HistorySearchMode::Hybrid;
    req.vector_reserve = Some(0);
    assert!(req.validate().is_ok());
    let mut lexical = member("lex", "p", "keyword", Some(1), None);
    lexical.record_cosine = Some(0.8);
    let mut vector = member("vec", "p", "paraphrase", None, Some(1));
    vector.record_cosine = Some(-0.2);
    let mut missing = member("zero", "p", "empty vector", None, Some(2));
    missing.vector.as_mut().expect("fixture vector").score = 0.;
    let result = pack(&req, 42, vec![lexical, vector, missing], None);
    let scores: Vec<_> = result.candidates.iter().map(|m| m.fusion_score).collect();
    assert!((scores[0] - 0.525).abs() < 1e-12);
    assert!((scores[1] - 0.475).abs() < 1e-12);
    assert_eq!(scores[2], 0.);
    req.record_similarity_percent = 101;
    assert!(req.validate().is_err());
}

#[test]
fn reserved_id_and_session_role_preserve_plain_message_rendering() {
    let mut msg: HistoryMessage = serde_json::from_value(serde_json::json!({
        "scope":"s","branch":"main","snapshot":1,"revision":1,"seq":1,
        "event_id":super::super::session::block_id("main","day",0),
        "session_instance":"day","source_order":0,"role":"session","metadata":null,"extra":{},
        "parts":[{"part_id":"body","kind":"text","text":"Pat: source"}]
    }))
    .expect("raw source fixture");
    let plain = Member::from_message(&msg, "body").expect("plain member");
    assert_eq!(plain.rendered(), "session: Pat: source");
    assert_eq!(plain.embedding_header(128), "session: ");
    msg.metadata = serde_json::json!({"session_block_version":1,"members":[]});
    let block = Member::from_message(&msg, "body").expect("managed member");
    assert_eq!(block.rendered(), "Pat: source");
    assert!(block.embedding_header(128).is_empty());
    let request = HistorySearch::new("s".into(), "source".into());
    let plain = pack(&request, 1, vec![plain], None);
    let native = pack(&request, 1, vec![block], None);
    assert!(!plain.hits[0].session_block);
    assert!(
        serde_json::to_value(&plain.hits[0])
            .expect("raw hit")
            .get("session_block")
            .is_none()
    );
    assert!(native.hits[0].session_block);
    assert_eq!(
        serde_json::to_value(&native.hits[0]).expect("block hit")["session_block"],
        true
    );
}
