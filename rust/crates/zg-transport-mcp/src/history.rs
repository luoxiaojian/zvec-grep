//! The host binds a dedicated server to a history scope. Tool callers supply no workspace or tenant.
use std::path::PathBuf;

use rmcp::{ErrorData, model::CallToolResult};
use schemars::JsonSchema;
use serde::Deserialize;
use zg_engine::history::{
    HistoryOperation, HistoryOptions, HistoryReply,
    search::{HistoryFusion, HistorySearch, HistorySearchMode, HistoryVectorProjection},
    types::{EvidenceRef, HistoryFilter},
};

use super::{ZvecGrepMcpServer, error_result, structured_result};

#[derive(Clone)]
pub(super) struct Binding {
    root: PathBuf,
    scope: String,
    branch: String,
}

impl Binding {
    pub(super) fn from_env() -> Option<Self> {
        let root = PathBuf::from(std::env::var_os("ZVEC_GREP_HISTORY_ROOT")?);
        let scope = std::env::var("ZVEC_GREP_HISTORY_SCOPE").ok()?;
        let branch =
            std::env::var("ZVEC_GREP_HISTORY_BRANCH").unwrap_or_else(|_| "main".to_owned());
        if !root.is_absolute() || scope.trim().is_empty() || branch.trim().is_empty() {
            return None;
        }
        let root = root.canonicalize().ok().filter(|path| path.is_dir())?;
        Some(Self {
            root,
            scope,
            branch,
        })
    }
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(super) enum SearchMode {
    Lexical,
    Hybrid,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct SearchInput {
    /// Use short related turns as additional search keys; evidence points to original messages.
    #[serde(default)]
    pub related_turns: bool,
    pub query: String,
    /// Hybrid uses the local Potion model. Lexical only uses the local term index.
    pub mode: Option<SearchMode>,
    /// Choose what the hybrid index embeds. Attributed includes speaker and recorded time.
    #[serde(default)]
    pub vector_projection: HistoryVectorProjection,
    /// Hybrid fusion: reciprocal_rank (default) or min_max (vector 0.70, lexical 0.30, related 0.25).
    #[serde(default)]
    pub fusion: HistoryFusion,
    /// In min_max fusion add a small bonus for matching a rare query term in the passage.
    #[serde(default)]
    pub rare_term_boost: bool,
    /// Percentage of min_max vector weight assigned to similarity with the whole source record.
    #[serde(default)]
    pub record_similarity_percent: u8,
    /// Scan the ranked candidates for distinct event revisions until the output limit or budget is reached.
    #[serde(default)]
    pub unique_sources: bool,
    /// Override default hybrid source selection. Zero uses unmodified fused order.
    pub vector_reserve: Option<usize>,
    /// Optional upper bound on the source sequence visible to this query.
    pub as_of_seq: Option<i64>,
    /// Match source fields within the host-bound history before retrieval.
    #[serde(default)]
    pub filter: HistoryFilter,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ReadInput {
    pub snapshot: i64,
    pub scope: Option<String>,
    pub branch: Option<String>,
    pub event_id: String,
    pub revision: i64,
    pub part_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

impl ZvecGrepMcpServer {
    fn history_binding(&self) -> Result<&Binding, ErrorData> {
        self.history
            .as_ref()
            .ok_or_else(|| ErrorData::invalid_params("no host history scope", None))
    }

    pub(super) async fn search_bound_history(
        &self,
        input: SearchInput,
    ) -> Result<CallToolResult, ErrorData> {
        let binding = self.history_binding()?;
        let mut search = HistorySearch::new(binding.scope.clone(), input.query);
        search.related_turns = input.related_turns;
        search.fusion = input.fusion;
        search.rare_term_boost = input.rare_term_boost;
        search.record_similarity_percent = input.record_similarity_percent;
        search.unique_sources = input.unique_sources;
        search.branch.clone_from(&binding.branch);
        search.mode = match input.mode.unwrap_or(SearchMode::Hybrid) {
            SearchMode::Hybrid => HistorySearchMode::Hybrid,
            SearchMode::Lexical => HistorySearchMode::Lexical,
        };
        search.as_of_seq = input.as_of_seq;
        search.filter = input.filter;
        search.vector_projection = input.vector_projection;
        search.vector_reserve = input.vector_reserve;
        if let Some(limit) = input.limit {
            search.limit = limit;
        }
        // This surface is local. A caller cannot authorize sending the bound history to a provider.
        search.embedding = Some("local/potion-retrieval-32m".into());
        let operation = HistoryOperation::Search(search);
        let result = self
            .engine
            .history(HistoryOptions {
                root: binding.root.clone(),
                operation,
            })
            .await;
        Ok(match result {
            Ok(HistoryReply::Found(reply)) => structured_result(serde_json::json!({
                "snapshot": reply.snapshot, "hits": reply.hits
            })),
            Ok(_) => return Err(ErrorData::internal_error("unexpected history reply", None)),
            Err(err) => error_result(&err),
        })
    }

    pub(super) async fn read_bound_evidence(
        &self,
        input: ReadInput,
    ) -> Result<CallToolResult, ErrorData> {
        let binding = self.history_binding()?;
        if input
            .scope
            .as_ref()
            .is_some_and(|scope| scope != &binding.scope)
            || input
                .branch
                .as_ref()
                .is_some_and(|branch| branch != &binding.branch)
        {
            return Err(ErrorData::invalid_params(
                "evidence outside the bound history",
                None,
            ));
        }
        if input.byte_end.saturating_sub(input.byte_start) > 65_536 {
            return Err(ErrorData::invalid_params(
                "read up to 65536 bytes at a time",
                None,
            ));
        }
        let evidence = EvidenceRef {
            scope: binding.scope.clone(),
            branch: binding.branch.clone(),
            snapshot: input.snapshot,
            event_id: input.event_id,
            revision: input.revision,
            part_id: input.part_id,
            byte_start: input.byte_start,
            byte_end: input.byte_end,
        };
        let operation = HistoryOperation::Read {
            scope: binding.scope.clone(),
            branch: binding.branch.clone(),
            evidence,
        };
        Ok(
            match self
                .engine
                .history(HistoryOptions {
                    root: binding.root.clone(),
                    operation,
                })
                .await
            {
                Ok(reply) => structured_result(reply),
                Err(err) => error_result(&err),
            },
        )
    }
}
