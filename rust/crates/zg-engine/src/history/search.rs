//! Snapshot-scoped history retrieval. Each output span corresponds to a single source part.
mod passages;
mod related;

mod vector;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{
    store::HistoryStore,
    types::{EvidenceRef, HistoryFilter, HistoryMessage, HistoryTime},
};
use crate::{EngineError, EngineResult, models::ModelRuntimeManager};
use passages::{MAX_PASSAGE_BYTES, lexical_span};
pub use related::{HistoryRelatedScore, HistoryRelatedTrace, TurnRelation};
use vector::{history_model, vector_candidates};

type PartKey = (String, i64, String);

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HistorySearchMode {
    #[default]
    Lexical,
    Vector,
    Hybrid,
}

#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum HistoryVectorProjection {
    Body,
    #[default]
    Attributed,
}

impl HistoryVectorProjection {
    fn input(self, header: &str, source: &str) -> String {
        match self {
            Self::Body => source.to_owned(),
            Self::Attributed => format!("{header}{source}"),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HistorySearch {
    #[serde(default)]
    pub vector_projection: HistoryVectorProjection,
    /// Also rank compact related turns and return their original source references.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub related_turns: bool,
    pub scope: String,
    #[serde(default = "main_branch")]
    pub branch: String,
    pub query: String,
    pub as_of_seq: Option<i64>,
    /// Fail explicitly when the host has not reached this write receipt yet.
    pub min_seq: Option<i64>,
    #[serde(default)]
    pub filter: HistoryFilter,
    #[serde(default)]
    pub mode: HistorySearchMode,
    pub embedding: Option<String>,
    /// An explicit request to use the already-granted remote model for history.
    /// This cannot grant access to a new embedding destination.
    #[serde(default)]
    pub allow_remote_history: bool,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default = "default_candidates")]
    pub candidate_limit: usize,
    #[serde(default = "default_budget")]
    pub max_bytes: usize,
    /// In two-route hybrid searches, omit to protect leading sources. Related turns
    /// add a third vote and use fused rank by default.
    /// An explicit count keeps the original vector-passage promotion (zero for plain RRF).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_reserve: Option<usize>,
}

fn main_branch() -> String {
    "main".into()
}
const fn default_limit() -> usize {
    20
}
const fn default_candidates() -> usize {
    100
}
const fn default_budget() -> usize {
    8192
}

impl HistorySearch {
    #[must_use]
    pub fn new(scope: String, query: String) -> Self {
        Self {
            scope,
            branch: main_branch(),
            query,
            as_of_seq: None,
            min_seq: None,
            filter: HistoryFilter::default(),
            mode: HistorySearchMode::default(),
            vector_projection: HistoryVectorProjection::default(),
            embedding: None,
            related_turns: false,
            allow_remote_history: false,
            limit: default_limit(),
            candidate_limit: default_candidates(),
            max_bytes: default_budget(),
            vector_reserve: None,
        }
    }
    fn validate(&self) -> EngineResult<()> {
        self.filter.validate()?;
        if self.related_turns && self.mode == HistorySearchMode::Lexical {
            return Err(EngineError::invalid_argument(
                "related_turns requires vector or hybrid search",
            ));
        }
        if self
            .min_seq
            .is_some_and(|min| min < 0 || self.as_of_seq.is_some_and(|cutoff| cutoff < min))
        {
            return Err(EngineError::invalid_argument(
                "min_seq must be nonnegative and cannot exceed as_of_seq",
            ));
        }
        if self.query.trim().is_empty() || self.query.len() > 65_536 {
            return Err(EngineError::invalid_argument(
                "history query must contain text and fit in 65536 UTF-8 bytes",
            ));
        }
        if self.limit == 0 || !(self.limit..=1000).contains(&self.candidate_limit) {
            return Err(EngineError::invalid_argument(
                "history search requires 1 <= limit <= candidate_limit <= 1000",
            ));
        }
        if self.vector_reserve.is_some_and(|count| {
            count > self.limit || (count > 0 && self.mode != HistorySearchMode::Hybrid)
        }) {
            return Err(EngineError::invalid_argument(
                "vector_reserve requires hybrid search and cannot exceed limit",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistoryHit {
    pub evidence: EvidenceRef,
    pub role: String,
    pub actor: Option<String>,
    pub recorded_time: Option<HistoryTime>,
    pub text: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct HistoryRouteScore {
    pub rank: usize,
    pub score: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistoryCandidateTrace {
    pub evidence: EvidenceRef,
    pub lexical: Option<HistoryRouteScore>,
    pub vector: Option<HistoryRouteScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related: Option<HistoryRelatedScore>,
    pub fusion_score: f64,
    pub fusion_rank: usize,
    pub packing_rank: usize,
    pub decision: HistoryPackDecision,
    pub member_bytes: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryPackDecision {
    Returned,
    CandidateLimit,
    ByteBudget,
    HitLimit,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistoryVectorTrace {
    pub projection: HistoryVectorProjection,
    pub model: String,
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related: Option<HistoryRelatedTrace>,
    pub visible_parts: usize,
    pub cached_parts: usize,
    pub embedded_parts: usize,
    pub shortened_inputs: usize,
    pub visible_passages: usize,
    pub embedded_passages: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistorySearchResult {
    /// Keep diagnostic output independently replayable even when no candidates match.
    pub request: HistorySearch,
    /// Native zvec predicates compiled from the optional source metadata filter.
    #[serde(default)]
    pub scalar_predicates: Vec<String>,
    pub snapshot: i64,
    pub mode: HistorySearchMode,
    /// Every requested route has completed against this snapshot, including missing vectors.
    pub indexed_through: i64,
    pub vector: Option<HistoryVectorTrace>,
    pub hits: Vec<HistoryHit>,
    /// Precisely the packed context (metadata and newline delimiters included).
    pub context: String,
    pub returned_bytes: usize,
    pub candidates: Vec<HistoryCandidateTrace>,
}

struct Member {
    evidence: EvidenceRef,
    role: String,
    actor: Option<String>,
    recorded_time: Option<HistoryTime>,
    text: String,
    lexical: Option<HistoryRouteScore>,
    vector: Option<HistoryRouteScore>,
    related: Option<HistoryRelatedScore>,
}

impl Member {
    fn from_message(message: &HistoryMessage, part_id: &str) -> EngineResult<Self> {
        let part = message
            .parts
            .iter()
            .find(|part| part.part_id == part_id)
            .ok_or_else(|| {
                EngineError::storage_failure("history index referenced a missing part")
            })?;
        Ok(Self {
            evidence: EvidenceRef {
                scope: message.scope.clone(),
                branch: message.branch.clone(),
                snapshot: message.snapshot,
                event_id: message.event_id.clone(),
                revision: message.revision,
                part_id: part.part_id.clone(),
                byte_start: 0,
                byte_end: part.text.len(),
            },
            role: message.role.clone(),
            actor: message.actor.clone(),
            recorded_time: message.recorded_time.clone(),
            text: part.text.clone(),
            lexical: None,
            vector: None,
            related: None,
        })
    }

    fn rendered(&self) -> String {
        super::assembly::render_hit(
            self.actor.as_deref().unwrap_or(&self.role),
            self.recorded_time.as_ref(),
            &self.text,
        )
    }

    fn fusion(&self) -> f64 {
        [
            self.lexical.as_ref().map(|s| s.rank),
            self.vector.as_ref().map(|s| s.rank),
            self.related.as_ref().map(|s| s.rank),
        ]
        .into_iter()
        .flatten()
        .map(|rank| {
            1.0 / (60.0 + f64::from(u32::try_from(rank).expect("candidate_limit is bounded")))
        })
        .sum()
    }

    fn key(&self) -> PartKey {
        (
            self.evidence.event_id.clone(),
            self.evidence.revision,
            self.evidence.part_id.clone(),
        )
    }
}

pub(crate) async fn search(
    models: &ModelRuntimeManager,
    workspace: &Path,
    store: &mut HistoryStore,
    request: &HistorySearch,
) -> EngineResult<HistorySearchResult> {
    request.validate()?;
    let snapshot = store.snapshot(&request.scope, &request.branch, request.as_of_seq)?;
    if request.min_seq.is_some_and(|required| snapshot < required) {
        return Err(EngineError::resource_busy(format!(
            "history has reached sequence {snapshot}, below min_seq"
        )));
    }
    let model = match request.mode {
        HistorySearchMode::Lexical => None,
        HistorySearchMode::Vector | HistorySearchMode::Hybrid => {
            Some(history_model(models, workspace, request)?)
        }
    };
    let passage_budget = model
        .as_ref()
        .and_then(|m| m.info().max_input_tokens())
        .unwrap_or(MAX_PASSAGE_BYTES)
        .min(MAX_PASSAGE_BYTES);
    let mut members = BTreeMap::new();
    if request.mode != HistorySearchMode::Vector {
        let lexical = store.lexical_parts_filtered(
            &request.scope,
            &request.branch,
            snapshot,
            &request.query,
            request.candidate_limit,
            &request.filter,
        )?;
        for (i, (msg, part, score)) in lexical.into_iter().enumerate() {
            let mut member = lexical_span(
                &Member::from_message(&msg, &part)?,
                &request.query,
                passage_budget,
            )?;
            member.lexical = Some(HistoryRouteScore { rank: i + 1, score });
            members.insert((member.key(), member.evidence.byte_start), member);
        }
    }
    let vector = if let Some(model) = model {
        let visible =
            store.messages_filtered(&request.scope, &request.branch, snapshot, &request.filter)?;
        let (scored, partners, trace) =
            vector_candidates(store, request, &model, visible, passage_budget).await?;
        for (i, (mut member, score)) in scored.into_iter().take(request.candidate_limit).enumerate()
        {
            let rank = Some(HistoryRouteScore { rank: i + 1, score });
            let key = (member.key(), member.evidence.byte_start);
            if let Some(existing) = members.get_mut(&key) {
                existing.vector = rank;
            } else {
                member.vector = rank;
                members.insert(key, member);
            }
        }
        if request.related_turns {
            members = related::attach_votes(members, partners);
        }
        Some(trace)
    } else {
        None
    };
    let result = pack(request, snapshot, members.into_values().collect(), vector);
    // Recheck all referenced revisions under the history lock after async embedding.
    // Trace-only references are subject to the same withdrawals as returned text.
    let revisions: Vec<_> = result
        .candidates
        .iter()
        .flat_map(|candidate| {
            std::iter::once((
                candidate.evidence.event_id.clone(),
                candidate.evidence.revision,
            ))
            .chain(
                candidate
                    .related
                    .as_ref()
                    .map(|r| (r.partner.clone(), r.partner_revision)),
            )
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    store.verify_revisions(&request.scope, &request.branch, snapshot, &revisions)?;
    Ok(result)
}

/// Choose one passage per source before allowing another passage to consume a slot.
/// Keep the exact lexical leader, leading distinct vector sources, then fill from RRF.
/// Membership changes here; RRF still orders the selected passages during packing.
fn hybrid_source_seeds(ranked: &[Member], limit: usize) -> BTreeSet<usize> {
    let mut primary = BTreeSet::new();
    let mut sources = BTreeSet::new();
    let source = |i: usize| {
        let evidence = &ranked[i].evidence;
        (&evidence.event_id, evidence.revision)
    };
    if let Some(i) = ranked
        .iter()
        .position(|m| m.lexical.as_ref().is_some_and(|s| s.rank == 1))
    {
        sources.insert(source(i));
        primary.insert(i);
    }
    let mut vectors: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter_map(|(i, member)| member.vector.as_ref().map(|score| (score.rank, i)))
        .collect();
    vectors.sort_unstable();
    let mut vector_sources = BTreeSet::new();
    for (_, i) in vectors {
        if vector_sources.insert(source(i)) && sources.insert(source(i)) {
            primary.insert(i);
        }
        if vector_sources.len() == limit / 2 {
            break;
        }
    }
    for i in 0..ranked.len() {
        if primary.len() == limit {
            break;
        }
        if sources.insert(source(i)) {
            primary.insert(i);
        }
    }
    primary
}

fn pack(
    request: &HistorySearch,
    snapshot: i64,
    mut members: Vec<Member>,
    vector: Option<HistoryVectorTrace>,
) -> HistorySearchResult {
    members.sort_by(|a, b| {
        b.fusion().total_cmp(&a.fusion()).then_with(|| {
            (&a.evidence.event_id, &a.evidence.part_id)
                .cmp(&(&b.evidence.event_id, &b.evidence.part_id))
        })
    });
    let primary = (request.mode == HistorySearchMode::Hybrid
        && !(request.related_turns && members.iter().any(|member| member.related.is_some()))
        && request.vector_reserve.is_none()
        && request.limit >= 2)
        .then(|| hybrid_source_seeds(&members, request.limit));
    let mut ordered: Vec<_> = members.into_iter().enumerate().collect();
    if let Some(seeds) = primary {
        ordered.sort_by_key(|(rrf, _)| !seeds.contains(rrf));
    } else if let Some(reserve) = request.vector_reserve.filter(|count| *count > 0) {
        ordered.sort_by_key(|(rrf, member)| {
            let protected = member.vector.as_ref().filter(|v| v.rank <= reserve);
            (protected.is_none(), protected.map_or(*rrf, |v| v.rank))
        });
    }
    let mut hits = Vec::new();
    let mut context = String::new();
    let mut candidates = Vec::new();
    for (position, (rrf, member)) in ordered.into_iter().enumerate() {
        let rendered = member.rendered();
        let separator = usize::from(!context.is_empty());
        let decision = if position >= request.candidate_limit {
            HistoryPackDecision::CandidateLimit
        } else if hits.len() >= request.limit {
            HistoryPackDecision::HitLimit
        } else if rendered.len().saturating_add(separator)
            > request.max_bytes.saturating_sub(context.len())
        {
            HistoryPackDecision::ByteBudget
        } else {
            if separator > 0 {
                context.push('\n');
            }
            context.push_str(&rendered);
            hits.push(HistoryHit {
                evidence: member.evidence.clone(),
                role: member.role.clone(),
                actor: member.actor.clone(),
                recorded_time: member.recorded_time.clone(),
                text: member.text.clone(),
            });
            HistoryPackDecision::Returned
        };
        let fusion_score = member.fusion();
        candidates.push(HistoryCandidateTrace {
            evidence: member.evidence,
            lexical: member.lexical,
            vector: member.vector,
            related: member.related,
            fusion_score,
            fusion_rank: rrf + 1,
            packing_rank: position + 1,
            decision,
            member_bytes: rendered.len(),
        });
    }
    HistorySearchResult {
        request: request.clone(),
        scalar_predicates: request.filter.predicates(),
        snapshot,
        mode: request.mode,
        indexed_through: snapshot,
        vector,
        hits,
        returned_bytes: context.len(),
        context,
        candidates,
    }
}

#[cfg(test)]
mod tests;
