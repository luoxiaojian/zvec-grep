use super::*;
use serde_json::Value;

fn history_cli(
    binary: &Path,
    workspace: &Path,
    home: &Path,
    mode: &str,
    action: &str,
    input: &Value,
) -> Result<Output, Box<dyn Error>> {
    let mut child = Command::new(binary)
        .args(["--history", action, "--mode", mode, "--root"])
        .arg(workspace)
        .arg("--home")
        .arg(home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().ok_or("missing stdin")?, input)?;
    Ok(child.wait_with_output()?)
}

#[test]
fn bound_history_reads_match_direct_server_and_mcp() -> Result<(), Box<dyn Error>> {
    let _permit = server_test_permit();
    let binary = Path::new(env!("CARGO_BIN_EXE_zg"));
    let home = TempDir::new()?;
    let workspace = TempDir::new()?;
    let (mut guard, _) = start_server(binary, &home, "agent", None, |command| {
        command
            .env("ZVEC_GREP_HISTORY_ROOT", workspace.path())
            .env("ZVEC_GREP_HISTORY_SCOPE", "alice");
    })?;
    let run = |mode, action, request: &Value| {
        history_cli(binary, workspace.path(), home.path(), mode, action, request)
    };
    let event = json!({"scope":"alice","kind":"append","idempotency_key":"1","event_id":"m1",
        "session_instance":"s1","source_order":0,"role":"user",
        "parts":[{"part_id":"p","kind":"text","text":"helmet $120"}]});
    let apply = run("server", "apply", &event)?;
    assert_command_success(&apply);
    assert_eq!(apply.stdout, run("direct", "apply", &event)?.stdout);
    let history_dir = workspace.path().join(".zvec-grep/history");
    assert!(history_dir.join("events.zvec").is_dir());
    assert!(!history_dir.join("events.sqlite").exists());
    let filter =
        json!({"event_id":"m1","role":"user","source_order_from":0,"source_order_before":1});
    let query = json!({"scope":"alice","query":"helmet","mode":"lexical","filter":filter});
    let direct = run("direct", "search", &query)?;
    assert_command_success(&direct);
    assert_eq!(direct.stdout, run("server", "search", &query)?.stdout);
    let found: Value = serde_json::from_slice(&direct.stdout)?;
    assert_eq!(
        found["scalar_predicates"]
            .as_array()
            .expect("filter trace")
            .len(),
        4
    );
    let reference = &found["hits"][0]["evidence"];
    let get = run(
        "server",
        "get",
        &json!({"scope":"alice","branch":"main","event_id":"m1"}),
    )?;
    assert_command_success(&get);
    assert_eq!(
        serde_json::from_slice::<Value>(&get.stdout)?["event"]["parts"][0]["text"],
        "helmet $120"
    );
    let pack =
        json!({"scope":"alice","snapshot":found["snapshot"],"seeds":[reference],"max_bytes":4096});
    let direct_pack = run("direct", "context", &pack)?;
    assert_command_success(&direct_pack);
    assert_eq!(direct_pack.stdout, run("server", "context", &pack)?.stdout);
    let expanded: Value = serde_json::from_slice(&direct_pack.stdout)?;
    assert_eq!(expanded["hits"][0]["evidence"], *reference);
    assert_eq!(expanded["context"], "user: helmet $120");

    let mut bridge =
        StdioBridge::spawn_with_toolset(binary, home.path(), &guard.listen, Some("agent"))?;
    bridge.request(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"history-test","version":"1"}}}))?;
    bridge.notify(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}))?;
    let call = |bridge: &mut StdioBridge, id: u8, name: &str, arguments: Value| {
        bridge.request(&json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}}))
    };
    let mcp = call(
        &mut bridge,
        2,
        "zvec_grep_search_history",
        json!({"query":"helmet","mode":"lexical","filter":filter}),
    )?;
    assert_eq!(mcp["result"]["structuredContent"]["hits"], found["hits"]);
    let excluded = call(
        &mut bridge,
        6,
        "zvec_grep_search_history",
        json!({"query":"helmet","mode":"lexical","filter":{"role":"assistant"}}),
    )?;
    assert_eq!(excluded["result"]["structuredContent"]["hits"], json!([]));
    let read = call(&mut bridge, 3, "zvec_grep_read_evidence", reference.clone())?;
    assert_eq!(read["result"]["structuredContent"]["text"], "helmet $120");
    let mut foreign = reference.clone();
    foreign["scope"] = json!("bob");
    let denied = call(&mut bridge, 4, "zvec_grep_read_evidence", foreign)?;
    assert!(denied.get("error").is_some() || denied["result"]["isError"] == true);
    let erased = run(
        "direct",
        "apply",
        &json!({"scope":"alice","kind":"erase","idempotency_key":"erase1","event_id":"m1","expected_revision":1}),
    )?;
    assert_command_success(&erased);
    let stale = call(&mut bridge, 5, "zvec_grep_read_evidence", reference.clone())?;
    assert_eq!(stale["result"]["isError"], true);
    bridge.close()?;
    assert_command_success(&guard.stop()?);
    Ok(())
}

#[test]
fn session_blocks_round_trip_in_direct_and_server_modes() -> Result<(), Box<dyn Error>> {
    let _permit = server_test_permit();
    let binary = Path::new(env!("CARGO_BIN_EXE_zg"));
    let home = TempDir::new()?;
    let (mut guard, _) = start_server(binary, &home, "agent", None, |_| {})?;
    for (writer, reader) in [("direct", "server"), ("server", "direct")] {
        let root = TempDir::new()?;
        let run = |mode, action, request: &Value| {
            history_cli(binary, root.path(), home.path(), mode, action, request)
        };
        let session = json!({"scope":"alice","session_instance":"ride","turns":[
            {"id":"d1","speaker":"Alex","text":"What did you buy?"},
            {"id":"d2","speaker":"Sam","text":"A blue helmet."}
        ]});
        let apply = run(writer, "apply-session", &session)?;
        assert_command_success(&apply);
        let receipt: Value = serde_json::from_slice(&apply.stdout)?;
        assert_eq!(
            receipt["blocks"].as_array().ok_or("missing blocks")?.len(),
            1
        );
        let members = &receipt["blocks"][0]["members"];
        assert_eq!(members[0]["turn_id"], "d1");
        assert_eq!(members[1]["turn_id"], "d2");
        let replay = run(reader, "apply-session", &session)?;
        assert_command_success(&replay);
        let replay: Value = serde_json::from_slice(&replay.stdout)?;
        assert_eq!(replay["snapshot"], receipt["snapshot"]);
        assert_eq!(replay["blocks"], receipt["blocks"]);
        let query = json!({"scope":"alice","query":"helmet","mode":"lexical"});
        let found = run(reader, "search", &query)?;
        assert_command_success(&found);
        assert_eq!(found.stdout, run(writer, "search", &query)?.stdout);
        let found: Value = serde_json::from_slice(&found.stdout)?;
        let hit = &found["hits"][0];
        assert_eq!(
            hit["evidence"]["event_id"],
            receipt["blocks"][0]["event_id"]
        );
        assert_eq!(hit["text"], "Alex: What did you buy?\nSam: A blue helmet.");
    }
    assert_command_success(&guard.stop()?);
    Ok(())
}

#[test]
fn live_stream_receipts_are_searchable_before_the_producer_closes() -> Result<(), Box<dyn Error>> {
    let binary = Path::new(env!("CARGO_BIN_EXE_zg"));
    let workspace = TempDir::new()?;
    let home = TempDir::new()?;
    let mut writer = Command::new(binary)
        .args(["--history", "stream", "--mode", "direct", "--root"])
        .arg(workspace.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = writer.stdin.take().ok_or("stream input")?;
    let mut output = BufReader::new(writer.stdout.take().ok_or("stream output")?);
    let mut event = json!({"scope":"scope","kind":"append","idempotency_key":"first","event_id":"m1",
        "session_instance":"s1","source_order":0,"role":"user","parts":[{"part_id":"p","kind":"text","text":"helmet $120"}]});
    for seq in 1..=2 {
        if seq == 2 {
            event["kind"] = json!("revise");
            event["idempotency_key"] = json!("fix-price");
            event["expected_revision"] = json!(1);
            event["parts"][0]["text"] = json!("helmet $125");
        }
        writeln!(input, "{event}")?;
        input.flush()?;
        let mut line = String::new();
        output.read_line(&mut line)?;
        let receipt: Value = serde_json::from_str(&line)?;
        assert_eq!(receipt["receipts"][0]["visible_seq"], seq);
        let search = history_cli(
            binary,
            workspace.path(),
            home.path(),
            "direct",
            "search",
            &json!({
            "scope":"scope","query":"helmet","min_seq":seq}),
        )?;
        assert_command_success(&search);
        let result: Value = serde_json::from_slice(&search.stdout)?;
        assert_eq!(result["hits"][0]["text"], event["parts"][0]["text"]);
    }
    drop(input);
    assert!(writer.wait()?.success());
    Ok(())
}

#[test]
fn multi_megabyte_history_attachment_round_trips_in_both_modes() -> Result<(), Box<dyn Error>> {
    let _permit = server_test_permit();
    let binary = Path::new(env!("CARGO_BIN_EXE_zg"));
    let home = TempDir::new()?;
    let (mut guard, _) = start_server(binary, &home, "agent", None, |_| {})?;
    let event = json!({
        "scope":"alice","kind":"append","event_id":"m1","idempotency_key":"m1","session_instance":"s1",
        "role":"tool","source_order":0,"tool_call_id":"read-file",
        "parts":[{"part_id":"body","kind":"text","text":"attachment available"},
                 {"part_id":"a","kind":"attachment","metadata":{"fixture":"x".repeat(2_359_296)}}]
    });
    let get = json!({"scope":"alice","branch":"main","event_id":"m1"});
    for (writer, reader) in [("direct", "server"), ("server", "direct")] {
        let root = TempDir::new()?;
        let written = history_cli(binary, root.path(), home.path(), writer, "apply", &event)?;
        assert_command_success(&written);
        let read = history_cli(binary, root.path(), home.path(), reader, "get", &get)?;
        assert_command_success(&read);
        let result: Value = serde_json::from_slice(&read.stdout)?;
        assert_eq!(
            result["event"]["parts"][1]["metadata"],
            event["parts"][1]["metadata"]
        );
    }
    assert_command_success(&guard.stop()?);
    Ok(())
}
