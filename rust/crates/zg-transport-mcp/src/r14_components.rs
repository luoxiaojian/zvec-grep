//! Private, side-bound JSONL commands. The adapter chooses the sequence, budgets,
//! rescue and ranking. No MCP dispatch, model, arbitrary paths or shell arguments.
use super::*;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Rg {
        query: String,
        file_patterns: Vec<String>,
        regex: bool,
        case_sensitive: bool,
        limit: usize,
    },
    FindDefinition {
        symbol: String,
        file_patterns: Vec<String>,
        file_count: usize,
        wide: bool,
    },
    Incoming {
        symbol: String,
        file_patterns: Vec<String>,
    },
    Enclosing {
        rows: Vec<(PathBuf, Vec<usize>)>,
    },
}

async fn run(
    engine: &ZvecGrep,
    root: &Path,
    command: Command,
) -> Result<Value, zg_engine::EngineError> {
    match command {
        Command::Rg {
            query,
            file_patterns,
            regex,
            case_sensitive,
            limit,
        } => {
            let p = translate_file_patterns(root, &file_patterns);
            let mut opts = RgOptions::default();
            opts.fixed_strings = !regex;
            opts.ignore_case = !case_sensitive;
            opts.max_count = Some(if p.rg_globs.is_empty() { 30 } else { 60 });
            let result = engine
                .context(ContextOptions {
                    root: Some(root.to_owned()),
                    query: Some(query.clone()),
                    rg: true,
                    rg_options: opts,
                    globs: p.rg_globs,
                    limit: Some(limit.min(MAX_RG_CANDIDATES)),
                    ..Default::default()
                })
                .await?;
            let prod = !globs_target_non_production(&p.glob_rules);
            let mut files = BTreeMap::new();
            for item in result.items {
                let line = match item.content_range {
                    ContentRange::Text { start_line, .. } => Some(start_line),
                    _ => None,
                };
                let path = item.relative_path;
                let priority = if prod { symbol_path_priority(&path) } else { 0 };
                let (_, exact, rows) = files.entry(path).or_insert((priority, false, Vec::new()));
                *exact |= !case_sensitive && !regex && item.content.contains(&query);
                rows.push((line, sanitize_line(&item.content)));
            }
            Ok(json!({
                "files": files,
                "missing": p.all_literal_paths_missing,
                "symbol": extract_candidate_symbol(&query, regex)
            }))
        }
        Command::FindDefinition {
            symbol,
            file_patterns,
            file_count,
            wide,
        } => {
            let p = translate_file_patterns(root, &file_patterns);
            let prod = !globs_target_non_production(&p.glob_rules);
            let result = engine
                .find_definition(DefinitionOptions {
                    root: Some(root.to_owned()),
                    symbol: symbol.clone(),
                    globs: p.glob_rules,
                    limit: Some(if wide { 6 } else { 12 }),
                    preview: DefinitionPreview::Short,
                    ..Default::default()
                })
                .await?;
            let mut chosen: Vec<_> = result
                .matches
                .iter()
                .filter(|m| !prod || symbol_path_priority(&m.symbol.file_path) == 0)
                .filter(|m| wide || is_high_signal_definition(m, &symbol, file_count))
                .collect();
            if wide {
                if chosen.is_empty() {
                    chosen.extend(result.matches.iter().take(2));
                }
                chosen.truncate(2);
            } else if chosen.len() > 2 {
                chosen.clear();
            }
            let mut header = String::new();
            if wide && !chosen.is_empty() {
                // The notice counts against v3's definition snippet byte budget.
                header.push_str(
                    "[Specified file_patterns path(s) do not exist; found indexed definition elsewhere]\n",
                );
            }
            format_definition_header(&mut header, &chosen);
            let boost: Vec<_> = chosen.iter().map(|m| &m.symbol.file_path).collect();
            let callable = chosen
                .iter()
                .any(|m| matches!(m.symbol_kind.as_deref(), Some("function" | "class")));
            let suggestions: Vec<_> = result
                .suggestions
                .iter()
                .filter(|s| {
                    result.matches.is_empty() && is_close_symbol_suggestion(&symbol, &s.name)
                })
                .take(5)
                .map(|s| format!("  {}  {}:{}\n", s.name, s.file_path.display(), s.start_line))
                .collect();
            Ok(
                json!({"header":header, "boost":boost, "callable":callable, "suggestions":suggestions}),
            )
        }
        Command::Incoming {
            symbol,
            file_patterns,
        } => {
            let p = translate_file_patterns(root, &file_patterns);
            let prod = !globs_target_non_production(&p.glob_rules);
            // v3 uses incoming relationships, not the Calls-only callers shortcut.
            let result = engine
                .relationships(
                    Direction::In,
                    RelationshipOptions {
                        root: Some(root.to_owned()),
                        symbol,
                        globs: p.glob_rules,
                        limit: Some(MAX_CALLERS_IN_HEADER),
                        ..Default::default()
                    },
                )
                .await?;
            let mut header = String::new();
            let mut boost = HashSet::new();
            format_callers_header(&mut header, &result, prod, &mut boost);
            let kinds: Vec<_> = result
                .matches
                .iter()
                .take(2)
                .flat_map(|m| &m.edges)
                .filter(|edge| !prod || symbol_path_priority(&edge.file_path) <= 1)
                .take(MAX_CALLERS_IN_HEADER)
                .map(|e| format!("{:?}", e.kind))
                .collect();
            Ok(json!({"header":header, "boost":boost, "kinds":kinds}))
        }
        Command::Enclosing { rows } => {
            let labels = engine
                .enclosing_symbols(Some(root.to_owned()), rows, None)
                .await?;
            let items: Vec<_> = labels
                .into_iter()
                .map(|((p, line), s)| (p, line, s))
                .collect();
            Ok(json!({"labels":items}))
        }
    }
}

pub async fn serve() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::args_os().nth(1).ok_or("expected root")?;
    let root = PathBuf::from(root).canonicalize()?;
    let engine = ZvecGrep::new();
    engine.enable_read_session_cache()?;
    let mut out = io::stdout().lock();
    for input in io::stdin().lock().lines() {
        let cmd = serde_json::from_str(&input?)?;
        let reply = run(&engine, &root, cmd).await.unwrap_or(Value::Null);
        serde_json::to_writer(&mut out, &reply)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}
