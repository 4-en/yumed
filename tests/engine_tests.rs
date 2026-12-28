use base64::prelude::*;
use yume_engine::llama_manager::check_pictures;
use yume_engine::models::split_vision;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use yume_engine::hardware::HardwareBackend;
use yume_engine::llama_manager::{LlamaManager, ReplyPart};
use yume_engine::local_server::{self, ConnectPayload, LocalDaemonClient};
use yume_engine::node_manager::{DaemonConfig, NodeManager};
use yume_engine::tools::{definitions, ImageCall, ToolUse, MAX_USES};

#[test]
fn test_hardware_detection() {
    let hw = HardwareBackend::detect();
    println!("Detected hardware: {:?}", hw);
}

#[test]
fn test_finds_the_card_that_llama_cpp_uses() {
    let parse = yume_engine::llama_installer::LlamaInstaller::parse_device;
    let list = |devices: &str| format!("ggml_cuda_init: error: something\nAvailable devices:\n{devices}");
    assert_eq!(parse(&list("  CUDA0: NVIDIA GeForce RTX 3090 (24142 MiB, 23674 MiB free)\n")).as_deref(), Some("NVIDIA GeForce RTX 3090 (CUDA)"));
    let amd = "  Vulkan0: AMD Radeon RX 7800 XT (RADV NAVI32) (16368 MiB, 15000 MiB free)\n";
    assert_eq!(parse(&list(amd)).as_deref(), Some("AMD Radeon RX 7800 XT (RADV NAVI32) (Vulkan)"));
    assert_eq!(parse(&list("  (none)\n")), None);
    assert_eq!(parse(&list("  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n")), None);
}

#[tokio::test]
async fn test_a_written_call_becomes_an_image() {
    let call = r#"{ "action": "generate_image", "action_input": "{ "prompt": "A red fox", "shape": "portrait" }" }"#;
    let (first, second) = call.split_at(20);
    let model = vec![
        deltas(&[json!({ "content": "Sure!\n\n" }), json!({ "content": first }), json!({ "content": second })]),
        deltas(&[json!({ "content": "Here it is." })]),
    ];
    let (parts, asked, _) = ask_with_tools(model, vec![], &["generate_image"]).await;
    let images: Vec<_> = parts.iter().filter_map(|p| match p { ReplyPart::Tool(t) => t.image.clone(), _ => None }).collect();
    assert_eq!(images, [ImageCall { prompt: "A red fox".into(), shape: "portrait".into() }]);
    let text: String = parts.iter().filter_map(|p| match p { ReplyPart::Text(t) => Some(t.as_str()), _ => None }).collect();
    assert_eq!(text, "Sure!\nHere it is.");
    assert_eq!(asked[1]["messages"].as_array().unwrap().last().unwrap()["role"], "tool");
}

#[tokio::test]
async fn test_llama_manager_mock_stream() {
    let temp_dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(
        temp_dir.path().to_path_buf(),
        None,
        true, // mock mode
        None,
        None,
    );

    let tokens = Arc::new(Mutex::new(Vec::new()));
    let tokens_clone = Arc::clone(&tokens);

    let res = manager
        .stream_inference(vec![json!({ "role": "user", "content": "Hello yume.host" })], Vec::new(), move |part| {
            let t = Arc::clone(&tokens_clone);
            async move {
                let ReplyPart::Text(text) = part else { panic!("{part:?}") };
                t.lock().unwrap().push(text);
                Ok(())
            }
        })
        .await;

    assert!(res.is_ok());
    let locked_tokens = tokens.lock().unwrap();
    assert!(!locked_tokens.is_empty());
    let full_text = locked_tokens.join("");
    assert_eq!(full_text, "Pong: Hello yume.host");
}

#[tokio::test]
async fn test_node_manager_multi_node_and_duplicate_handling() {
    let temp_dir = tempfile::tempdir().unwrap();
    let manager = NodeManager::new(temp_dir.path().to_path_buf(), true, None);

    // 1. Connect node 1
    let res1 = manager
        .connect_node(
            "node_alpha".to_string(),
            "token_alpha".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            Some("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen.gguf".to_string()),
            Some("Qwen 0.5B".to_string()),
            Some("llm".to_string()),
        )
        .await;
    assert!(res1.is_ok());

    // 2. Connect node 2
    let res2 = manager
        .connect_node(
            "node_beta".to_string(),
            "token_beta".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            None,
            None,
            Some("image".to_string()),
        )
        .await;
    assert!(res2.is_ok());

    // 3. Verify both nodes are listed in active nodes
    let nodes = manager.list_nodes().await;
    assert_eq!(nodes.len(), 2);
    assert!(nodes.contains(&"node_alpha".to_string()));
    assert!(nodes.contains(&"node_beta".to_string()));

    // 4. Re-running connect for already running node -> returns OK and ensures enabled
    let dup_res = manager
        .connect_node(
            "node_alpha".to_string(),
            "token_alpha".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            None,
            None,
            None,
        )
        .await;
    assert!(dup_res.is_ok());
    assert!(dup_res.unwrap().contains("already running"));

    // 5. Disconnect node 1
    let disconnect_res = manager.disconnect_node("node_alpha").await;
    assert!(disconnect_res.is_ok());
    let nodes_after = manager.list_nodes().await;
    assert_eq!(nodes_after.len(), 1);
    assert!(!nodes_after.contains(&"node_alpha".to_string()));

    manager.stop_all().await;
}

#[tokio::test]
async fn test_config_persistence_and_resume_on_restart() {
    let temp_dir = tempfile::tempdir().unwrap();
    let work_dir = temp_dir.path().to_path_buf();

    // Instance 1: connect two nodes
    {
        let manager1 = NodeManager::new(work_dir.clone(), true, None);
        manager1
            .connect_node(
                "saved_node_1".to_string(),
                "token_1".to_string(),
                "ws://127.0.0.1:9999".to_string(),
                Some("hf:bartowski/Llama-3.2-3B-Instruct-GGUF/llama.gguf".to_string()),
                Some("Llama 3.2 3B".to_string()),
                Some("llm".to_string()),
            )
            .await
            .unwrap();
        manager1
            .connect_node(
                "saved_node_2".to_string(),
                "token_2".to_string(),
                "ws://127.0.0.1:9999".to_string(),
                None,
                None,
                Some("image".to_string()),
            )
            .await
            .unwrap();

        // Verify config.json was created
        let config = NodeManager::load_config_file(&manager1.config_path());
        assert_eq!(config.nodes.len(), 2);
        assert_eq!(
            config.nodes[0].model_source,
            Some("hf:bartowski/Llama-3.2-3B-Instruct-GGUF/llama.gguf".to_string())
        );
        assert_eq!(config.nodes[1].node_type, Some("image".to_string()));
        manager1.stop_all().await;
    }

    // Instance 2 (Simulating daemon restart): should resume both nodes from config.json
    {
        let manager2 = NodeManager::new(work_dir.clone(), true, None);
        let resumed_count = manager2.load_and_resume_config().await.unwrap();
        assert_eq!(resumed_count, 2);

        let active_nodes = manager2.list_nodes().await;
        assert_eq!(active_nodes.len(), 2);
        assert!(active_nodes.contains(&"saved_node_1".to_string()));
        assert!(active_nodes.contains(&"saved_node_2".to_string()));

        // Remove node 1 via disconnect
        manager2.disconnect_node("saved_node_1").await.unwrap();

        // Verify config file updated to only have 1 node
        let config_after = NodeManager::load_config_file(&manager2.config_path());
        assert_eq!(config_after.nodes.len(), 1);
        assert_eq!(config_after.nodes[0].node_id, "saved_node_2");

        manager2.stop_all().await;
    }
}

#[tokio::test]
async fn test_stop_and_start_single_node_persistence() {
    let temp_dir = tempfile::tempdir().unwrap();
    let work_dir = temp_dir.path().to_path_buf();

    // Step 1: Connect 2 nodes
    {
        let manager1 = NodeManager::new(work_dir.clone(), true, None);
        manager1
            .connect_node(
                "node_1".to_string(),
                "tok_1".to_string(),
                "ws://127.0.0.1:9999".to_string(),
                None,
                Some("Model 1".to_string()),
                None,
            )
            .await
            .unwrap();
        manager1
            .connect_node(
                "node_2".to_string(),
                "tok_2".to_string(),
                "ws://127.0.0.1:9999".to_string(),
                None,
                Some("Model 2".to_string()),
                None,
            )
            .await
            .unwrap();

        assert_eq!(manager1.list_nodes().await.len(), 2);

        // Step 2: Stop node_1 specifically
        let stop_res = manager1.stop_node("node_1").await;
        assert!(stop_res.is_ok());

        // node_1 should NOT be in active running nodes
        let active = manager1.list_nodes().await;
        assert_eq!(active.len(), 1);
        assert!(!active.contains(&"node_1".to_string()));
        assert!(active.contains(&"node_2".to_string()));

        // node_1 MUST still be in config.json, but with enabled = false
        let config = NodeManager::load_config_file(&manager1.config_path());
        assert_eq!(config.nodes.len(), 2);
        let n1_cfg = config.nodes.iter().find(|n| n.node_id == "node_1").unwrap();
        assert!(!n1_cfg.enabled);

        manager1.stop_all().await;
    }

    // Step 3: Daemon restart simulation -> only node_2 should auto-resume
    {
        let manager2 = NodeManager::new(work_dir.clone(), true, None);
        let resumed = manager2.load_and_resume_config().await.unwrap();
        assert_eq!(resumed, 1); // Only 1 node resumed

        let active = manager2.list_nodes().await;
        assert_eq!(active.len(), 1);
        assert!(active.contains(&"node_2".to_string()));
        assert!(!active.contains(&"node_1".to_string()));

        // Step 4: Explicitly start node_1
        let start_res = manager2.start_node("node_1").await;
        assert!(start_res.is_ok());

        let active_after_start = manager2.list_nodes().await;
        assert_eq!(active_after_start.len(), 2);
        assert!(active_after_start.contains(&"node_1".to_string()));

        // Config should now have enabled = true for node_1
        let config_after = NodeManager::load_config_file(&manager2.config_path());
        let n1_cfg = config_after.nodes.iter().find(|n| n.node_id == "node_1").unwrap();
        assert!(n1_cfg.enabled);

        manager2.stop_all().await;
    }
}

#[tokio::test]
async fn test_reconnect_stopped_node_sets_enabled_and_starts() {
    let temp_dir = tempfile::tempdir().unwrap();
    let work_dir = temp_dir.path().to_path_buf();
    let manager = NodeManager::new(work_dir.clone(), true, None);

    // 1. Initially connect node
    manager
        .connect_node(
            "qol_node".to_string(),
            "qol_token".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            Some("hf:bartowski/model.gguf".to_string()),
            Some("QoL Model".to_string()),
            Some("llm".to_string()),
        )
        .await
        .unwrap();

    assert_eq!(manager.list_nodes().await.len(), 1);

    // 2. Stop the node
    manager.stop_node("qol_node").await.unwrap();
    assert_eq!(manager.list_nodes().await.len(), 0);

    // Verify enabled == false in config
    let config1 = NodeManager::load_config_file(&manager.config_path());
    let cfg1 = config1.nodes.iter().find(|n| n.node_id == "qol_node").unwrap();
    assert!(!cfg1.enabled);

    // 3. User copies connect command again (e.g. from web UI) without knowing about --start
    let reconnect_res = manager
        .connect_node(
            "qol_node".to_string(),
            "qol_token".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            None, // model omitted or present
            None,
            None,
        )
        .await;

    assert!(reconnect_res.is_ok());

    // Node should now be running again!
    let active = manager.list_nodes().await;
    assert_eq!(active.len(), 1);
    assert_eq!(active[0], "qol_node");

    // Config should have enabled == true and preserved original model info
    let config2 = NodeManager::load_config_file(&manager.config_path());
    let cfg2 = config2.nodes.iter().find(|n| n.node_id == "qol_node").unwrap();
    assert!(cfg2.enabled);
    assert_eq!(cfg2.model_source, Some("hf:bartowski/model.gguf".to_string()));
    assert_eq!(cfg2.model_name, Some("QoL Model".to_string()));
    assert_eq!(cfg2.node_type, Some("llm".to_string()));

    manager.stop_all().await;
}

#[tokio::test]
async fn test_local_http_server_roundtrip() {
    let temp_dir = tempfile::tempdir().unwrap();
    let node_manager = Arc::new(NodeManager::new(temp_dir.path().to_path_buf(), true, None));

    // Choose random high port for testing
    let test_port = 48492;
    let mgr_clone = Arc::clone(&node_manager);

    tokio::spawn(async move {
        let _ = local_server::run_local_server("127.0.0.1", test_port, mgr_clone, &[]).await;
    });

    // Wait a brief moment for server to bind
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    let client = LocalDaemonClient::new(test_port);
    assert!(client.is_running().await);

    // 1. Check health
    let health = client.get_health().await.unwrap();
    assert_eq!(health.status, "ok");

    // 2. Connect node via HTTP API
    let connect_payload = ConnectPayload {
        node_id: "test_http_node".to_string(),
        token: "sec_123".to_string(),
        relay_url: Some("ws://127.0.0.1:9999".to_string()),
        model_source: Some("hf:owner/repo/model.gguf".to_string()),
        model_name: Some("Test HTTP Model".to_string()),
        node_type: Some("image".to_string()),
        pairing_secret: None,
        storage: None,
    };
    let connect_res = client.connect_node(&connect_payload).await;
    assert!(connect_res.is_ok());

    // 3. List nodes via HTTP API
    let nodes_resp = client.list_nodes().await.unwrap();
    assert_eq!(nodes_resp.nodes.len(), 1);
    assert_eq!(nodes_resp.nodes[0], "test_http_node");
    assert_eq!(nodes_resp.details.len(), 1);
    assert_eq!(nodes_resp.details[0].node_type, Some("image".to_string()));
    assert!(nodes_resp.details[0].is_running);
    assert!(nodes_resp.details[0].enabled);

    // 4. Stop single node via HTTP API
    let stop_node_res = client.stop_node("test_http_node").await;
    assert!(stop_node_res.is_ok());

    let nodes_after_stop = client.list_nodes().await.unwrap();
    assert_eq!(nodes_after_stop.nodes.len(), 0);
    assert_eq!(nodes_after_stop.details.len(), 1);
    assert!(!nodes_after_stop.details[0].is_running);
    assert!(!nodes_after_stop.details[0].enabled);

    // 5. Re-running connect on stopped node starts it and enables it
    let re_connect = client.connect_node(&connect_payload).await;
    assert!(re_connect.is_ok());

    let nodes_after_reconnect = client.list_nodes().await.unwrap();
    assert_eq!(nodes_after_reconnect.nodes.len(), 1);
    assert!(nodes_after_reconnect.details[0].is_running);
    assert!(nodes_after_reconnect.details[0].enabled);

    // 6. Start single node via HTTP API
    let start_node_res = client.start_node("test_http_node").await;
    assert!(start_node_res.is_ok());

    // 7. Disconnect node via HTTP API
    let disc_res = client.disconnect_node("test_http_node").await;
    assert!(disc_res.is_ok());

    let nodes_after = client.list_nodes().await.unwrap();
    assert_eq!(nodes_after.nodes.len(), 0);
    assert_eq!(nodes_after.details.len(), 0);

    node_manager.stop_all().await;
}

#[tokio::test]
async fn test_llama_manager_port_tracking() {
    let temp_dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(
        temp_dir.path().to_path_buf(),
        None,
        true, // mock mode
        None,
        None,
    );

    // Initially active_port should be None
    assert_eq!(manager.active_port().await, None);

    // In mock mode, start_llama_server should be a no-op and port remains None
    let start_res = manager.start_llama_server(49152).await;
    assert!(start_res.is_ok());
    assert_eq!(manager.active_port().await, None);

    // stop_server should safely execute
    manager.stop_server().await;
    assert_eq!(manager.active_port().await, None);
}

#[tokio::test]
async fn test_llama_installer_custom_path_resolution() {
    use yume_engine::llama_installer::LlamaInstaller;

    let temp_dir = tempfile::tempdir().unwrap();
    let fake_source_bin = temp_dir.path().join("mock_llama_server");

    // Write a dummy script to act as a fake llama-server
    std::fs::write(&fake_source_bin, "#!/bin/sh\necho mock\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&fake_source_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_source_bin, perms).unwrap();
    }

    let work_dir = tempfile::tempdir().unwrap();

    // Set LLAMA_SERVER_PATH env var
    std::env::set_var("LLAMA_SERVER_PATH", fake_source_bin.to_str().unwrap());

    let installed_path = LlamaInstaller::ensure_installed(work_dir.path()).await;
    std::env::remove_var("LLAMA_SERVER_PATH");

    assert!(installed_path.is_ok());
    let bin = installed_path.unwrap();
    assert!(bin.exists());
    assert_eq!(bin.file_name().unwrap(), if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
}

#[cfg(unix)] // The fake llama-server is a shell script
#[tokio::test]
async fn test_node_manager_fails_and_closes_node_when_sidecar_fails() {
    let temp_dir = tempfile::tempdir().unwrap();
    let bin_dir = temp_dir.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();

    let failing_bin = bin_dir.join("llama-server");
    // Binary that responds to --version but exits with code 1 when launched as server
    std::fs::write(
        &failing_bin,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo \"version: 99999 (b9999)\"\n  exit 0\nfi\nif [ \"$1\" = \"--list-devices\" ]; then\n  printf 'Available devices:\\n  CUDA0: Card (1 MiB)\\n'\n  exit 0\nfi\necho 'error: unknown model architecture'\nexit 1\n",
    ).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&failing_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&failing_bin, perms).unwrap();
    }

    // Dummy model file
    let model_file = temp_dir.path().join("model.gguf");
    std::fs::write(&model_file, "fake gguf data").unwrap();

    // Node manager in real mode (not mock mode)
    let manager = NodeManager::new(temp_dir.path().to_path_buf(), false, None);

    let res = manager
        .connect_node(
            "node_fail_test".to_string(),
            "token_fail".to_string(),
            "ws://127.0.0.1:9999".to_string(),
            Some(model_file.to_str().unwrap().to_string()),
            Some("Failing Model".to_string()),
            Some("llm".to_string()),
        )
        .await;

    // Connect node MUST return Err!
    assert!(res.is_err(), "Expected connect_node to fail when engine fails to launch");
    let err_msg = res.unwrap_err().to_string();
    assert!(err_msg.contains("Failed to launch compute node"));

    // Node must NOT be in active running nodes
    let active = manager.list_nodes().await;
    assert!(!active.contains(&"node_fail_test".to_string()));

    // Node must be saved in config with enabled: false and last_error recorded
    let configured = manager.get_configured_nodes().await;
    let node_entry = configured.iter().find(|n| n.node_id == "node_fail_test");
    assert!(node_entry.is_some());
    let node = node_entry.unwrap();
    assert!(!node.enabled);
    assert!(node.last_error.is_some());
    assert!(node.last_error.as_ref().unwrap().contains("exit status") || node.last_error.as_ref().unwrap().contains("unknown model architecture"));
}

#[cfg(unix)] // The fake llama-server is a shell script
#[test]
fn test_llama_installer_version_detection() {
    use yume_engine::llama_installer::LlamaInstaller;

    let temp_dir = tempfile::tempdir().unwrap();
    let b4000_script = temp_dir.path().join("llama-server-4000");
    std::fs::write(&b4000_script, "#!/bin/sh\necho 'version: 4000 (c02e5ab2)'\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&b4000_script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&b4000_script, perms).unwrap();
    }

    let b13368_script = temp_dir.path().join("llama-server-13368");
    std::fs::write(&b13368_script, "#!/bin/sh\necho 'version: 0.4.1-dev (build 13368, commit 0ecb159c9)'\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&b13368_script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&b13368_script, perms).unwrap();
    }

    assert_eq!(LlamaInstaller::get_binary_build_number(&b4000_script), Some(4000));
    assert_eq!(LlamaInstaller::get_binary_build_number(&b13368_script), Some(13368));
}

/// Downloads the real llama.cpp and a tiny model, so it only runs when asked to:
/// cargo test --test engine_tests -- --ignored
#[tokio::test]
#[ignore]
async fn test_live_install_and_launch() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    use yume_engine::llama_installer::LlamaInstaller;
    let dir = tempfile::tempdir().unwrap();
    let manager = NodeManager::new(dir.path().to_path_buf(), false, None);
    let model = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf";

    // Only succeeds once llama-server has loaded the model and answers
    manager
        .connect_node("live".into(), "t".into(), "ws://127.0.0.1:9".into(), Some(model.into()), None, None)
        .await
        .unwrap();
    assert!(manager.list_nodes().await.contains(&"live".to_string()));
    let bin = dir.path().join("bin").join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
    assert!(LlamaInstaller::get_binary_build_number(&bin).unwrap() >= LlamaInstaller::MIN_SUPPORTED_BUILD);
    manager.stop_all().await;
}

#[tokio::test]
async fn test_local_server_rejects_untrusted_browser_requests() {
    let temp_dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(temp_dir.path().to_path_buf(), true, None));
    let extra = ["http://localhost:8080".to_string()];
    let app = local_server::build_router(manager, &extra).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let http = reqwest::Client::new();

    // A cross-site POST that needs no CORS preflight must not reach the stop handler,
    // which would exit this process.
    for origin in ["https://evil.example", "null", "https://yume.host.evil.example", "http://yume.host"] {
        let res = http.post(format!("{base}/api/stop")).header("Origin", origin).send().await.unwrap();
        assert_eq!(res.status(), 403, "{origin}");
        assert!(res.headers().get("access-control-allow-origin").is_none());
    }

    // Trusted origins pass, including preflights
    for origin in ["https://yume.host", "http://localhost:8080"] {
        let res = http.get(format!("{base}/api/nodes")).header("Origin", origin).send().await.unwrap();
        assert_eq!(res.status(), 200);
        assert_eq!(res.headers()["access-control-allow-origin"], origin);

        let res = http
            .request(reqwest::Method::OPTIONS, format!("{base}/api/connect"))
            .header("Origin", origin)
            .header("Access-Control-Request-Method", "POST")
            .header("Access-Control-Request-Headers", "content-type")
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        assert_eq!(res.headers()["access-control-allow-origin"], origin);
        assert_eq!(res.headers()["access-control-allow-headers"], "content-type");
    }

    // DNS rebinding: same-origin GETs carry no Origin, only the attacker's hostname
    for (host, status) in [
        ("evil.example:24848", 403),
        ("localhost.evil.example", 403),
        ("localhost:24848", 200),
        ("[::1]:24848", 200),
        ("192.168.1.5:24848", 200),
    ] {
        let res = http.get(format!("{base}/api/nodes")).header("Host", host).send().await.unwrap();
        assert_eq!(res.status(), status, "{host}");
    }
}

#[test]
fn test_parse_origin() {
    assert_eq!(local_server::parse_origin(" http://LOCALHOST:8080/ ").unwrap(), "http://localhost:8080");
    for bad in ["", "*", "https://*", "https://*.yume.host", "localhost:8080", "https://a.com/path", "null"] {
        assert!(local_server::parse_origin(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn test_node_id_cannot_escape_work_dir() {
    let temp_dir = tempfile::tempdir().unwrap();
    let work_dir = temp_dir.path().join("work");
    std::fs::create_dir_all(&work_dir).unwrap();
    let manager = NodeManager::new(work_dir, true, None);

    for id in ["../../escaped", "/tmp/escaped", "..", ""] {
        let res = manager
            .connect_node(id.to_string(), "t".to_string(), "ws://127.0.0.1:9".to_string(), None, None, None)
            .await;
        assert!(res.is_err(), "{id}");
    }
    assert!(!temp_dir.path().join("escaped").exists());
}

/// A fake download server that sends `body` but announces `length` bytes.
async fn serve(status: &'static str, body: &'static str, length: usize) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let _ = socket.read(&mut [0u8; 4096]).await;
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n");
            let _ = socket.write_all((head + body).as_bytes()).await;
        }
    });
    url
}

#[cfg(unix)]
#[tokio::test]
async fn test_failed_launch_is_reported_and_never_replaced_by_mock_replies() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin/llama-server");
    std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
    std::fs::write(&bin, "#!/bin/sh\necho 'version: 99999 (b9999)'\necho 'Available devices:'\necho '  CUDA0: Card (1 MiB)'\n").unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let mut manager = NodeManager::new(dir.path().to_path_buf(), false, None);
    manager.downloader = fast_downloader();
    let sources = [
        (serve("404 Not Found", "", 0).await, "Could not download the model"),
        // The connection breaks after half of the file
        (serve("200 OK", "half", 1000).await, "Could not download the model"),
        ("path:/does/not/exist.gguf".to_string(), "does not exist"),
    ];
    for (i, (source, expected)) in sources.into_iter().enumerate() {
        let id = format!("node{i}");
        let error = manager
            .connect_node(id.clone(), "t".into(), "ws://127.0.0.1:9".into(), Some(source), None, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
        assert!(manager.list_nodes().await.is_empty());
        // Shown by `yumed` and the web app
        let nodes = manager.get_configured_nodes().await;
        let node = nodes.iter().find(|n| n.node_id == id).unwrap();
        assert!(node.last_error.as_deref().unwrap().contains(expected));
        // A half download must not be used on the next try
        assert!(!dir.path().join("models/model.gguf").exists());
    }
}

#[tokio::test]
async fn test_all_parts_of_a_split_model_are_downloaded() {
    let dir = tempfile::tempdir().unwrap();
    let url = serve("200 OK", "part", 4).await.replace("model.gguf", "big/m-00001-of-00003.gguf");
    let mut manager = NodeManager::new(dir.path().to_path_buf(), false, None);
    manager.downloader = fast_downloader();
    let path = manager.resolve_model_path(Some(&url)).await.unwrap();
    assert_eq!(path, dir.path().join("models/m-00001-of-00003.gguf"));
    for part in 1..=3 {
        assert_eq!(std::fs::read(dir.path().join(format!("models/m-0000{part}-of-00003.gguf"))).unwrap(), b"part");
    }
}

#[tokio::test]
async fn test_download_is_complete_or_absent() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("file");
    let downloader = fast_downloader();
    downloader.download_file(&serve("200 OK", "whole", 5).await, &target).await.unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "whole");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[tokio::test]
async fn test_reply_survives_any_packet_boundaries() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let parts = ["Grüße ", "🎉", " fertig"];
    let events: String = parts
        .iter()
        .map(|p| format!("data: {}\n\n", serde_json::json!({"choices": [{"delta": {"content": p}}]})))
        .collect::<String>()
        + "data: [DONE]\n\n";
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.set_nodelay(true).unwrap();
        let _ = socket.read(&mut [0u8; 4096]).await;
        socket.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n").await.unwrap();
        for byte in events.as_bytes().chunks(1) {
            socket.write_all(byte).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_micros(300)).await;
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(dir.path().to_path_buf(), Some(url), false, None, None);
    let reply = std::sync::Mutex::new(String::new());
    manager
        .stream_inference(vec![json!({ "role": "user", "content": "hi" })], Vec::new(), |part| {
            let ReplyPart::Text(text) = part else { panic!("{part:?}") };
            reply.lock().unwrap().push_str(&text);
            async { Ok(()) }
        })
        .await
        .unwrap();
    assert_eq!(*reply.lock().unwrap(), parts.concat());
}

#[cfg(unix)]
#[tokio::test]
async fn test_status_is_available_during_a_long_download() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin/llama-server");
    std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
    std::fs::write(&bin, "#!/bin/sh\necho 'version: 99999 (b9999)'\necho 'Available devices:'\necho '  CUDA0: Card (1 MiB)'\n").unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Accepts the download request but never answers it
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
    let manager = std::sync::Arc::new(NodeManager::new(dir.path().to_path_buf(), false, None));
    let starting = std::sync::Arc::clone(&manager);
    let launch = tokio::spawn(async move {
        starting.connect_node("n".into(), "t".into(), "ws://127.0.0.1:9".into(), Some(url), None, None).await
    });
    let _download = listener.accept().await.unwrap();

    let status = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        (manager.list_nodes().await, manager.fingerprints().await.len())
    });
    assert_eq!(status.await.expect("status requests must not wait"), (vec![], 0));
    launch.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn test_launch_does_not_mistake_another_server_for_its_own() {
    use std::os::unix::fs::PermissionsExt;
    // Whatever answers on the first port must not be used, as if left over from an earlier run
    let taken = std::net::TcpListener::bind("127.0.0.1:49152");
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin/llama-server");
    std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
    let script = "#!/bin/sh\n[ \"$1\" = --version ] && echo 'version: 99999 (b9999)' && exit 0\n[ \"$1\" = --list-devices ] && printf 'Available devices:\\n  CUDA0: Card (1 MiB, 1 MiB free)\\n' && exit 0\necho \"$@\" > \"$0.args\"\nexit 1\n";
    std::fs::write(&bin, script).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.path().join("m.gguf"), "x").unwrap();

    let manager = NodeManager::new(dir.path().to_path_buf(), false, None);
    let source = format!("path:{}", dir.path().join("m.gguf").display());
    let result = manager.connect_node("n".into(), "t".into(), "ws://127.0.0.1:9".into(), Some(source), None, None).await;
    assert!(result.is_err());
    let args = std::fs::read_to_string(dir.path().join("bin/llama-server.args")).unwrap();
    assert!(args.contains("--port ") && !args.contains("--port 49152 "), "{args}");
    drop(taken);
}

#[test]
fn test_cuda_downloads_match_the_driver() {
    use yume_engine::llama_installer::LlamaInstaller as L;
    let base = "https://github.com/ggml-org/llama.cpp/releases/download/b13368";
    for (build, runtime) in [
        ("llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz", Some("cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz")),
        ("llama-b13368-bin-win-cuda-12.4-x64.zip", Some("cudart-llama-bin-win-cuda-12.4-x64.zip")),
        ("llama-b13368-bin-ubuntu-x64.tar.gz", None),
    ] {
        assert_eq!(L::cuda_runtime_url(&format!("{base}/{build}")), runtime.map(|r| format!("{base}/{r}")));
    }

    let new = "| NVIDIA-SMI 620.73.04   KMD Version: 620.73.04     CUDA UMD Version: 13.5     |";
    let old = "| NVIDIA-SMI 550.54.14   Driver Version: 550.54.14   CUDA Version: 12.4     |";
    assert_eq!(L::driver_cuda_major(new), Some(13));
    assert_eq!(L::driver_cuda_major(old), Some(12));
    assert_eq!(L::driver_cuda_major("NVIDIA-SMI has failed"), None);
}

#[test]
fn test_autostart_files_survive_special_characters() {
    use yume_engine::autostart::*;
    let auto = Autostart {
        exe: "/home/a b/50%/yumed".into(),
        args: vec!["--work-dir".into(), "/x/\"q\" $HOME & <y>".into()],
    };
    assert!(auto
        .systemd_unit()
        .contains(r#"ExecStart="/home/a b/50%%/yumed" "--service" "--work-dir" "/x/\"q\" $$HOME & <y>""#));
    let plist = auto.launch_agent();
    assert!(plist.contains("<string>/home/a b/50%/yumed</string>\n    <string>--service</string>"));
    assert!(plist.contains("$HOME &amp; &lt;y&gt;</string>"));

    // Rules of CommandLineToArgvW: backslashes only matter before a quote
    assert_eq!(windows_quote(r"C:\a b\"), r#""C:\a b\\""#);
    assert_eq!(windows_quote(r#"a\"b"#), r#""a\\\"b""#);
}

#[cfg(unix)]
#[tokio::test]
async fn test_failed_node_is_tried_again_unless_stopped() {
    use std::os::unix::fs::PermissionsExt;
    // Mock mode always works, so the first failure comes from a llama-server that cannot start
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin/llama-server");
    std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
    let script = "#!/bin/sh\n[ \"$1\" = --version ] && echo 'version: 99999 (b9999)' && exit 0\n[ \"$1\" = --list-devices ] && printf 'Available devices:\\n  CUDA0: Card (1 MiB, 1 MiB free)\\n' && exit 0\necho x >> \"$0.starts\"\nexit 1\n";
    std::fs::write(&bin, script).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, "x").unwrap();
    // After a failure, the model has to load before the node is online again
    let config = |enabled: bool| {
        format!(
            r#"{{"nodes":[{{"node_id":"n","token":"t","relay_url":"ws://127.0.0.1:9","model_source":"path:{}","enabled":{enabled},"last_error":"x"}}]}}"#,
            model.display()
        )
    };
    std::fs::write(dir.path().join("config.json"), config(true)).unwrap();
    let starts = || std::fs::read_to_string(dir.path().join("bin/llama-server.starts")).unwrap_or_default().lines().count();

    let manager = Arc::new(NodeManager::new(dir.path().to_path_buf(), false, None));
    assert_eq!(manager.load_and_resume_config().await.unwrap(), 0);
    let node = manager.get_configured_nodes().await.remove(0);
    assert!(node.enabled && node.last_error.is_some());
    assert_eq!(starts(), 1);

    let supervisor = {
        let manager = Arc::clone(&manager);
        tokio::spawn(async move { manager.supervise(std::time::Duration::from_millis(100)).await })
    };
    for _ in 0..100 {
        if starts() >= 3 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(starts() >= 3);

    // Stopping it ends the attempts
    manager.stop_node("n").await.unwrap();
    let before = starts();
    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    assert_eq!(starts(), before);
    assert!(!manager.get_configured_nodes().await[0].enabled);
    supervisor.abort();
}

/// The computer starts without loading anything. The first request loads the model, and the node goes offline
/// if that fails.
#[cfg(unix)]
#[tokio::test]
async fn test_model_is_loaded_by_the_first_request() {
    use yume_engine::{engine::{Engine, Memory, Settings, State}, llama_manager::LlamaManager};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("llama-server");
    std::fs::write(&bin, "#!/bin/sh\necho 'error: bad model'\nexit 1\n").unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, "x").unwrap();
    let manager = Arc::new(LlamaManager::new(dir.path().into(), None, false, Some(bin), Some(model)));
    let (tx, mut crashes) = tokio::sync::mpsc::channel(1);
    manager.set_crash_sender(tx).await;
    let place = Memory::new(Settings::new(None, None), None).add(Engine::Text(manager).program(), dir.path()).await;
    assert_ne!(place.status().unwrap().state, State::Ready);
    assert!(crashes.try_recv().is_err());
    assert!(place.turn().await.err().unwrap().to_string().contains("bad model"));
    assert!(crashes.recv().await.unwrap().contains("bad model"));
}

fn fast_downloader() -> yume_engine::downloader::Downloader {
    let mut downloader = yume_engine::downloader::Downloader::new();
    downloader.retry_delay = std::time::Duration::from_millis(5);
    downloader
}

/// Serves `body` with support for ranges, but closes the connection after `limit` bytes.
async fn serve_in_pieces(body: &'static [u8], limit: usize) -> (String, Arc<std::sync::Mutex<Vec<usize>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
    let starts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&starts);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut request = [0u8; 4096];
            let n = socket.read(&mut request).await.unwrap_or(0);
            let request = String::from_utf8_lossy(&request[..n]).to_lowercase();
            let start = request
                .split("range: bytes=")
                .nth(1)
                .and_then(|r| r.split('-').next()?.parse::<usize>().ok())
                .unwrap_or(0);
            log.lock().unwrap().push(start);
            let status = if start > 0 { "206 Partial Content" } else { "200 OK" };
            let rest = &body[start..];
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", rest.len());
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(&rest[..rest.len().min(limit)]).await;
        }
    });
    (url, starts)
}

#[tokio::test]
async fn test_interrupted_download_continues_where_it_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("model.gguf");
    let (url, starts) = serve_in_pieces(b"0123456789", 4).await;
    fast_downloader().download_file(&url, &target).await.unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), b"0123456789");
    assert_eq!(*starts.lock().unwrap(), [0, 4, 8]);

    // Also after yumed was restarted
    let target = dir.path().join("second.gguf");
    std::fs::write(dir.path().join("second.gguf.part"), b"012345").unwrap();
    let (url, starts) = serve_in_pieces(b"0123456789", 100).await;
    fast_downloader().download_file(&url, &target).await.unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), b"0123456789");
    assert_eq!(*starts.lock().unwrap(), [6]);
}

#[test]
fn test_recommended_model_suits_the_computer() {
    use yume_engine::hardware::{parse_nvidia_smi, System};
    use yume_engine::models::{all, find, fit, recommend, Fit};
    let system = |gpu: Option<f64>, ram_gb: f64, free_disk_gb: Option<f64>| System {
        gpu: gpu.map(|_| "GPU".into()),
        gpu_memory_gb: gpu,
        ram_gb,
        free_disk_gb,
    };

    let models = all();
    for pair in models.windows(2) {
        assert!(pair[0].download_gb < pair[1].download_gb);
        assert!(pair[0].memory_gb < pair[1].memory_gb || pair[1].ram_gb.is_some());
    }
    for m in &models {
        assert!(m.source.starts_with("hf:") && m.source.ends_with(".gguf") && m.source.split('/').count() >= 3);
        // The lookup table of DeepSeek stays on the disk
        let on_disk = if m.id.starts_with("deepseek") { 209.0 } else { 0.0 };
        assert!(m.memory_gb + m.ram_gb.unwrap_or(0.0) + on_disk > m.download_gb * 0.98, "{}", m.id);
        assert_eq!(find(&m.source).as_ref(), Some(m));
    }

    // More memory never leads to a smaller model, and the suggestion always fits
    let mut last = 0.0;
    for gb in [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 48.0] {
        let s = system(Some(gb), 32.0, None);
        let model = recommend(&s);
        assert_eq!(fit(&model, &s), Fit::Good);
        assert!(model.memory_gb <= gb && model.download_gb >= last && !model.only_by_choice);
        last = model.download_gb;
    }
    // A full disk, a computer without a graphics card, and one where nothing fits
    assert!(recommend(&system(Some(24.0), 64.0, Some(8.0))).download_gb <= 5.0);
    assert!(recommend(&system(None, 128.0, None)).download_gb <= 3.0);
    assert_eq!(recommend(&system(None, 1.0, Some(0.5))), models[0]);

    // Partly in normal memory
    let split = models.iter().find(|m| m.ram_gb.is_some()).unwrap();
    assert_eq!(fit(split, &system(Some(24.0), 64.0, None)), Fit::Good);
    assert_eq!(fit(split, &system(Some(24.0), 16.0, None)), Fit::TooBig);
    assert_eq!(fit(split, &system(Some(8.0), 96.0, None)), Fit::Slow);

    // Only for the best hardware
    let largest = models.last().unwrap();
    assert!(largest.only_by_choice);
    assert_eq!(fit(largest, &system(Some(24.0), 64.0, None)), Fit::TooBig);
    assert_eq!(fit(largest, &system(Some(24.0), 512.0, None)), Fit::Good);
    assert_eq!(fit(largest, &system(Some(384.0), 256.0, None)), Fit::Good);

    assert_eq!(parse_nvidia_smi("NVIDIA GeForce RTX 3090, 24576\n"), Some(("NVIDIA GeForce RTX 3090".into(), 24.0)));
    assert_eq!(parse_nvidia_smi("A, 8192\nA, 8192\n"), Some(("2 x A".into(), 16.0)));
    assert_eq!(parse_nvidia_smi("No devices were found"), None);

    let here = System::detect(std::path::Path::new("."));
    assert!(here.ram_gb > 1.0 && here.free_disk_gb.unwrap() > 0.0, "{here:?}");
}

/// Answers each request with the next of these bodies and records what was asked.
async fn serve_in_order(answers: Vec<(u16, String)>) -> (String, Arc<std::sync::Mutex<Vec<Value>>>) {
    use axum::{extract::State, http::StatusCode, Json, Router};
    type Shared = (Arc<std::sync::Mutex<std::collections::VecDeque<(u16, String)>>>, Arc<std::sync::Mutex<Vec<Value>>>);
    let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let state: Shared = (Arc::new(std::sync::Mutex::new(answers.into())), requests.clone());
    let app = Router::new()
        .fallback(|State((answers, requests)): State<Shared>, Json(body): Json<Value>| async move {
            requests.lock().unwrap().push(body);
            let (status, body) = answers.lock().unwrap().pop_front().expect("too many requests");
            (StatusCode::from_u16(status).unwrap(), body)
        })
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, requests)
}

fn deltas(deltas: &[Value]) -> (u16, String) {
    let lines: Vec<String> =
        deltas.iter().map(|d| format!("data: {}\n\n", json!({ "choices": [{ "delta": d }] }))).collect();
    (200, lines.concat() + "data: [DONE]\n\n")
}

fn search_answer(text: &str) -> (u16, String) {
    let message = json!({ "jsonrpc": "2.0", "id": 1, "result": { "content": [{ "type": "text", "text": text }] } });
    (200, format!("event: message\ndata: {message}\n\n"))
}

async fn ask_with_tools(
    model: Vec<(u16, String)>,
    search: Vec<(u16, String)>,
    tools: &[&str],
) -> (Vec<ReplyPart>, Vec<Value>, Vec<Value>) {
    let (model_url, model_requests) = serve_in_order(model).await;
    let (search_url, searches) = serve_in_order(search).await;
    let dir = tempfile::tempdir().unwrap();
    let mut manager = LlamaManager::new(dir.path().to_path_buf(), Some(model_url), false, None, None);
    manager.tools.search_url = search_url;
    let parts = std::sync::Mutex::new(Vec::new());
    let tools: Vec<String> = tools.iter().map(|t| t.to_string()).collect();
    manager
        .stream_inference(vec![json!({ "role": "user", "content": "Newest Rust?" })], definitions(&tools, &json!({ "generate_image": { "prompt_style": "booru" } })), |part| {
            parts.lock().unwrap().push(part);
            async { Ok(()) }
        })
        .await
        .unwrap();
    let (asked, searched) = (model_requests.lock().unwrap().clone(), searches.lock().unwrap().clone());
    (parts.into_inner().unwrap(), asked, searched)
}

fn search_call(query: &str) -> (u16, String) {
    let arguments = json!({ "query": query }).to_string();
    let (start, end) = arguments.split_at(5);
    deltas(&[
        json!({ "reasoning_content": "I should look." }),
        json!({ "tool_calls": [{ "index": 0, "id": "a1", "function": { "name": "web_search", "arguments": start } }] }),
        json!({ "tool_calls": [{ "index": 0, "function": { "arguments": end } }] }),
    ])
}

#[tokio::test]
async fn test_model_can_search_the_web() {
    let found = "Title: Rust 1.101\nURL: https://rust-lang.org/a\nPublished: 2026-12-24\nAuthor: N/A\nHighlights:\nIt is out.\n\n---\n\nTitle: Trick\nURL: javascript:alert(1)\nHighlights:\nx";
    let (parts, asked, searched) = ask_with_tools(
        vec![search_call("newest Rust"), deltas(&[json!({ "content": "1.101" })])],
        vec![(429, String::new()), search_answer(found)],
        &["web_search", "delete_files"],
    )
    .await;

    let [ReplyPart::Tool(start), ReplyPart::Tool(end), ReplyPart::Text(text)] = &parts[..] else { panic!("{parts:?}") };
    assert_eq!((start.input.as_str(), start.done, end.done, start.id == end.id), ("newest Rust", false, true, true));
    let urls: Vec<&str> = end.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!((urls, text.as_str()), (vec!["https://rust-lang.org/a"], "1.101"));

    assert_eq!(searched.len(), 2, "a short limit is waited out");
    assert_eq!(searched[1]["params"]["arguments"]["query"], "newest Rust");
    assert_eq!(asked[0]["tools"].as_array().unwrap().len(), 1, "unknown tools are not offered");
    assert_eq!(asked[0]["messages"][0]["role"], "system");
    let messages = asked[1]["messages"].as_array().unwrap();
    let [.., call, result] = &messages[..] else { panic!() };
    assert_eq!((&call["reasoning_content"], &call["tool_calls"][0]["id"]), (&json!("I should look."), &json!("a1")));
    assert_eq!(result["tool_call_id"], "a1");
    assert!(result["content"].as_str().unwrap().contains("It is out.") && !result["content"].as_str().unwrap().contains("javascript"));
}

#[tokio::test]
async fn test_tools_fail_and_end_cleanly() {
    // Without permission, nothing about tools reaches the model
    let (_, asked, _) = ask_with_tools(vec![deltas(&[json!({ "content": "Hi" })])], vec![], &[]).await;
    assert!(asked[0].get("tools").is_none() && asked[0]["messages"].as_array().unwrap().len() == 1);

    // The model hears about a failure and still answers
    let model = vec![search_call("a"), search_call(""), deltas(&[json!({ "content": "Sorry" })])];
    let (parts, asked, searched) = ask_with_tools(model, vec![(500, String::new())], &["web_search"]).await;
    let errors: Vec<_> = parts.iter().filter_map(|p| match p { ReplyPart::Tool(t) => t.error.clone(), _ => None }).collect();
    assert_eq!((errors.len(), searched.len()), (2, 1), "{errors:?}");
    assert!(asked[2].to_string().contains("error 500") && parts.last() == Some(&ReplyPart::Text("Sorry".into())));

    // A model that never stops searching is cut off
    let model = (0..=MAX_USES).map(|_| search_call("again")).collect();
    let search = (0..MAX_USES).map(|_| search_answer("nothing")).collect();
    let (_, asked, searched) = ask_with_tools(model, search, &["web_search"]).await;
    assert_eq!((asked.len(), searched.len()), (MAX_USES + 1, MAX_USES));
    let last = &asked[MAX_USES];
    assert!(asked[0].get("tools").is_some() && last.get("tools").is_none());
    let messages = last["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2, "only the instructions and the question with the results");
    let question = messages[1]["content"].as_str().unwrap();
    assert!(question.starts_with("Newest Rust?") && question.matches("No results").count() == MAX_USES);
}

fn image_call(prompt: &str) -> (u16, String) {
    let arguments = json!({ "prompt": prompt, "shape": "round" }).to_string();
    deltas(&[json!({ "tool_calls": [{ "index": 0, "id": "b1", "function": { "name": "generate_image", "arguments": arguments } }] })])
}

#[tokio::test]
async fn test_model_can_ask_for_one_image() {
    let images = |parts: &[ReplyPart]| -> Vec<ToolUse> {
        parts.iter().filter_map(|p| match p { ReplyPart::Tool(t) => Some(t.clone()), _ => None }).collect()
    };
    let prompt = "fox, ".repeat(300);
    let answer = || deltas(&[json!({ "content": "Here is a fox." })]);
    let (parts, asked, searched) = ask_with_tools(vec![image_call(&prompt), answer()], vec![], &["generate_image"]).await;
    let used = images(&parts);
    assert_eq!(used.len(), 1);
    assert_eq!(used[0].image, Some(ImageCall { prompt: prompt.trim().into(), shape: "square".into() }), "in full, with a known shape");
    assert_eq!((used[0].done, used[0].input.len(), searched.len()), (true, 400, 0));
    assert_eq!(parts.last(), Some(&ReplyPart::Text("Here is a fox.".into())));
    let (instructions, tool) = (asked[0]["messages"][0]["content"].as_str().unwrap(), asked[0]["tools"][0].to_string());
    assert!(!instructions.contains("web_search") && tool.contains("Danbooru"), "{instructions} {tool}");

    // A second call is not passed on, and the model has to finish
    let (parts, asked, _) = ask_with_tools(vec![image_call("fox"), image_call("cat"), answer()], vec![], &["generate_image"]).await;
    assert_eq!(images(&parts).len(), 1);
    assert!(asked[2].get("tools").is_none());
    let last = asked[2]["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().to_string();
    assert!(last.starts_with("Newest Rust?") && last.contains("already being created") && !last.contains("web search"), "{last}");

    let (parts, _, _) = ask_with_tools(vec![image_call(" "), answer()], vec![], &["generate_image"]).await;
    let used = images(&parts);
    assert!(used[0].image.is_none() && used[0].error.is_some());

    // In the next turn, the model sees what it did
    let (url, requests) = serve_in_order(vec![answer(), answer()]).await;
    let dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(dir.path().to_path_buf(), Some(url), false, None, None);
    let history = vec![
        json!({ "role": "user", "content": "Draw a fox", "image": { "prompt": "not a reply" } }),
        json!({ "role": "assistant", "content": "Here", "image": { "prompt": "red fox", "shape": "portrait" } }),
        json!({ "role": "user", "content": "Darker" }),
    ];
    let tools = definitions(&["generate_image".into()], &Value::Null);
    manager.stream_inference(history.clone(), tools, |_| async { Ok(()) }).await.unwrap();
    manager.stream_inference(history, Vec::new(), |_| async { Ok(()) }).await.unwrap();
    let requests = requests.lock().unwrap().clone();
    let (sent, without) = (&requests[0]["messages"], &requests[1]["messages"]);
    let roles = |list: &Value| -> Vec<String> { list.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap().into()).collect() };
    assert_eq!(roles(sent), ["system", "user", "assistant", "tool", "assistant", "user"]);
    assert_eq!(sent[2]["tool_calls"][0]["function"]["arguments"], r#"{"prompt":"red fox","shape":"portrait"}"#);
    assert_eq!((&sent[2]["tool_calls"][0]["id"], &sent[4]), (&sent[3]["tool_call_id"], &json!({ "role": "assistant", "content": "Here" })));
    assert!(!sent.to_string().contains("not a reply"));
    // Without the tool, a model that sees calls would write another one as text
    assert_eq!(roles(without), ["system", "user", "assistant", "user"]);
    assert!(without[0]["content"].as_str().unwrap().contains("- red fox") && !without.to_string().contains("tool_calls"));

    // Both in one reply
    let (parts, asked, searched) =
        ask_with_tools(vec![search_call("fox"), image_call("fox"), answer()], vec![search_answer("nothing")], &["web_search", "generate_image"]).await;
    assert_eq!((images(&parts).len(), asked[0]["tools"].as_array().unwrap().len(), searched.len()), (3, 2, 1));
}

#[test]
fn test_dates_for_models() {
    use yume_engine::tools::date;
    for (time, text) in [
        (0, "1 January 1970"), (951_782_400, "29 February 2000"), (1_798_145_623, "24 December 2026"),
        (1_798_761_599, "31 December 2026"), (1_798_761_600, "1 January 2027"),
    ] {
        assert_eq!(date(time), text);
    }
}

#[tokio::test]
async fn test_small_models_first_decide_whether_to_search() {
    use std::sync::atomic::Ordering;
    let word = |w: &str| (200, json!({ "choices": [{ "message": { "content": w } }] }).to_string());
    let reply = || deltas(&[json!({ "content": "Hi" })]);
    let (url, requests) =
        serve_in_order(vec![word("no"), reply(), word("yes"), reply(), (500, String::new()), reply()]).await;
    let dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(dir.path().to_path_buf(), Some(url), false, None, None);
    manager.checks_before_tools.store(true, Ordering::SeqCst);
    let user = |text: &str| json!({ "role": "user", "content": text });
    for _ in 0..3 {
        let messages = vec![user("Weather in Berlin?"), json!({ "role": "assistant", "content": "7 °C" }), user("And Hamburg?")];
        manager.stream_inference(messages, definitions(&["web_search".into()], &Value::Null), |_| async { Ok(()) }).await.unwrap();
    }
    let requests = requests.lock().unwrap();
    let last = requests[0]["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(last["content"], "Message: Weather in Berlin? / And Hamburg?");
    let offered: Vec<bool> = [1, 3, 5].iter().map(|&i| requests[i].get("tools").is_some()).collect();
    assert_eq!(offered, [false, true, true], "no, yes, and a failed check");

    // The answer is only about the search
    let (url, requests) = serve_in_order(vec![word("no"), word("yes"), reply()]).await;
    let manager = LlamaManager::new(dir.path().to_path_buf(), Some(url), false, None, None);
    manager.checks_before_tools.store(true, Ordering::SeqCst);
    let tools = definitions(&["web_search".into(), "generate_image".into()], &Value::Null);
    manager.stream_inference(vec![user("Draw a fox")], tools, |_| async { Ok(()) }).await.unwrap();
    let requests = requests.lock().unwrap();
    assert!(requests[0].to_string().contains("current information") && requests[1].to_string().contains("new picture"));
    let names: Vec<&Value> = requests[2]["tools"].as_array().unwrap().iter().map(|t| &t["function"]["name"]).collect();
    assert_eq!(names, ["generate_image"]);
}

fn gguf(expert_count: Option<u32>, tensors: &[&[u64]]) -> Vec<u8> {
    let string = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let mut values = vec![
        [string("general.architecture"), 8u32.to_le_bytes().to_vec(), string("test")].concat(),
        // Lists of words and of numbers, as for a vocabulary
        [string("words"), 9u32.to_le_bytes().to_vec(), 8u32.to_le_bytes().to_vec(), 2u64.to_le_bytes().to_vec(), string("a"), string("bc")].concat(),
        [string("scores"), 9u32.to_le_bytes().to_vec(), 6u32.to_le_bytes().to_vec(), 2u64.to_le_bytes().to_vec(), vec![0; 8]].concat(),
    ];
    if let Some(count) = expert_count {
        values.push([string("test.expert_count"), 4u32.to_le_bytes().to_vec(), count.to_le_bytes().to_vec()].concat());
    }
    let mut file = [&b"GGUF"[..], &3u32.to_le_bytes(), &(tensors.len() as u64).to_le_bytes(), &(values.len() as u64).to_le_bytes()].concat();
    file.extend(values.concat());
    for dims in tensors {
        file.extend([string("weight"), (dims.len() as u32).to_le_bytes().to_vec()].concat());
        dims.iter().for_each(|d| file.extend(d.to_le_bytes()));
        file.extend([0; 12]);
    }
    file
}

#[test]
fn test_model_size_is_read_from_the_file() {
    use yume_engine::gguf::{model_size, ModelSize};
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, content: &[u8]| {
        let path = dir.path().join(name);
        std::fs::write(&path, content).unwrap();
        path
    };
    let dense = write("dense.gguf", &gguf(None, &[&[10, 20], &[5]]));
    assert_eq!(model_size(&dense).unwrap(), ModelSize { params: 205, moe: false });
    let first = write("big-00001-of-00002.gguf", &gguf(Some(8), &[&[10]]));
    assert!(model_size(&first).is_err(), "a part is missing");
    write("big-00002-of-00002.gguf", &gguf(None, &[&[7]]));
    assert_eq!(model_size(&first).unwrap(), ModelSize { params: 17, moe: true });

    let whole = gguf(None, &[&[10, 20]]);
    for end in 0..whole.len() {
        assert!(model_size(&write("cut.gguf", &whole[..end])).is_err(), "cut at {end}");
    }
    assert!(model_size(&write("huge.gguf", &gguf(None, &[&[u64::MAX, 2]]))).is_err());
}

#[tokio::test]
async fn test_usage_is_added_up_or_unknown() {
    let with_usage = |answer: (u16, String), input: u64, output: u64| {
        let usage = json!({ "choices": [], "usage": { "prompt_tokens": input, "completion_tokens": output } });
        (answer.0, answer.1.replace("data: [DONE]", &format!("data: {usage}\n\ndata: [DONE]")))
    };
    let hi = || deltas(&[json!({ "content": "Hi" })]);
    let ask = |answers: Vec<(u16, String)>, tools: Vec<String>| async move {
        let (url, requests) = serve_in_order(answers).await;
        let (search_url, _) = serve_in_order(vec![search_answer("nothing")]).await;
        let mut manager = LlamaManager::new(std::env::temp_dir(), Some(url), false, None, None);
        manager.tools.search_url = search_url;
        let messages = vec![json!({ "role": "user", "content": "hi" })];
        let usage = manager.stream_inference(messages, definitions(&tools, &Value::Null), |_| async { Ok(()) }).await.unwrap();
        let asked = requests.lock().unwrap().clone();
        (usage.map(|u| (u.input_tokens, u.output_tokens)), asked)
    };

    let search = vec!["web_search".to_string()];
    let (usage, asked) = ask(vec![with_usage(search_call("a"), 10, 2), with_usage(hi(), 30, 5)], search.clone()).await;
    assert_eq!(usage, Some((40, 7)));
    assert_eq!(asked[0]["stream_options"]["include_usage"], true);
    assert_eq!(ask(vec![search_call("a"), with_usage(hi(), 30, 5)], search).await.0, None, "one part is unknown");

    let (usage, asked) = ask(vec![(400, "unknown option".into()), hi()], vec![]).await;
    assert_eq!(usage, None);
    assert!(asked[1].get("stream_options").is_none());
}

#[tokio::test]
async fn test_writing_time_starts_with_the_first_token() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _ = socket.read(&mut [0u8; 4096]).await;
        socket.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n").await.unwrap();
        let delta = |d: Value| format!("data: {}\n\n", json!({ "choices": [{ "delta": d }] }));
        let usage = json!({ "choices": [], "usage": { "prompt_tokens": 1, "completion_tokens": 2 } });
        // Sends the role at once, reads the message for a while, and then thinks and writes
        for (text, pause) in [
            (delta(json!({ "role": "assistant", "content": null })), 600),
            (delta(json!({ "reasoning_content": "Hm" })), 200),
            (delta(json!({ "content": "Hi" })) + &format!("data: {usage}\n\ndata: [DONE]\n\n"), 0),
        ] {
            socket.write_all(text.as_bytes()).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(pause)).await;
        }
    });
    let manager = LlamaManager::new(std::env::temp_dir(), Some(url), false, None, None);
    let messages = vec![json!({ "role": "user", "content": "hi" })];
    let usage = manager.stream_inference(messages, Vec::new(), |_| async { Ok(()) }).await.unwrap().unwrap();
    assert!((190..590).contains(&usage.generation_ms), "{usage:?}");
}

/// Gemma 4 writes some calls as text if a request is vague. The user must not see them. Set LIVE_LLM_URL as below.
#[tokio::test]
#[ignore]
async fn live_models_do_not_show_calls() {
    let Ok(url) = std::env::var("LIVE_LLM_URL") else { return };
    let manager = LlamaManager::new(std::env::temp_dir(), Some(url), false, None, None);
    let ask = |text: &'static str| {
        let manager = &manager;
        async move {
            let (shown, images) = (std::sync::Mutex::new(String::new()), std::sync::atomic::AtomicUsize::new(0));
            let tools = definitions(&["generate_image".into()], &Value::Null);
            manager
                .stream_inference(vec![json!({ "role": "user", "content": text })], tools, |part| {
                    match part {
                        ReplyPart::Text(t) => shown.lock().unwrap().push_str(&t),
                        ReplyPart::Chunk(_) => unreachable!(),
                        ReplyPart::Tool(t) => { images.fetch_add(t.image.is_some().into(), std::sync::atomic::Ordering::SeqCst); }
                    }
                    async { Ok(()) }
                })
                .await
                .unwrap();
            (images.into_inner(), shown.into_inner().unwrap())
        }
    };
    let texts = ["Surprise me with a cool picture", "Erstelle ein Bild, egal was"];
    let replies = futures_util::future::join_all((0..32).map(|i| ask(texts[i % texts.len()]))).await;
    println!("{} of {} created a picture", replies.iter().filter(|(images, _)| *images == 1).count(), replies.len());
    for (_, text) in replies {
        assert!(!text.contains("generate_image"), "{text}");
    }
}

#[test]
fn only_real_pictures_reach_models_that_can_see() {
    let message = |pictures: Value| vec![json!({ "role": "user", "content": "x", "images": pictures })];
    let jpeg = BASE64_STANDARD.encode(b"\xff\xd8\xffrest");
    let check = |pictures: Value, can_see| check_pictures(&message(pictures), can_see).map_err(|e| e.to_string());
    assert!(check(json!([jpeg]), true).is_ok());
    assert!(check(json!([]), false).is_ok());
    assert!(check(json!([jpeg]), false).unwrap_err().contains("cannot see"));
    assert!(check(json!(vec![&jpeg; 9]), true).unwrap_err().contains("At most 8"));
    for wrong in [json!("x"), json!(5), json!("https://example.com/a.jpg"), json!(BASE64_STANDARD.encode("text"))] {
        assert!(check(json!([wrong]), true).unwrap_err().contains("PNG, JPEG or WebP"));
    }
    assert_eq!(split_vision("path:/a.gguf;vision=path:/b.gguf"), ("path:/a.gguf", Some("path:/b.gguf")));
    assert_eq!(split_vision("hf:a/b/c.gguf"), ("hf:a/b/c.gguf", None));
}

/// Whether real chat models use the image tool well: `LIVE_LLM_URL=http://127.0.0.1:1234 LIVE_STYLE=booru
/// LIVE_CHECK=1 cargo test live_models_ask_for_images -- --ignored --nocapture`. Searches get no results.
#[tokio::test]
#[ignore]
async fn live_models_ask_for_images() {
    use futures_util::future::join_all;
    let Ok(url) = std::env::var("LIVE_LLM_URL") else { return };
    let style = std::env::var("LIVE_STYLE").unwrap_or_default();
    let user = |text: &str| json!({ "role": "user", "content": text });
    let fox = [
        user("Draw me a red fox in a misty forest at sunrise."),
        json!({ "role": "assistant", "content": "Here\u{2019}s the image of a red fox in a misty forest at sunrise: [image]",
                "image": { "prompt": "A red fox in a misty forest at sunrise, soft light", "shape": "landscape" } }),
    ];
    let single = |text: &str| vec![user(text)];
    let after = |text: &str| [&fox[..], &[user(text)]].concat();
    let later = |text: &str| [&fox[..], &[user("Thank you!"), json!({ "role": "assistant", "content": "You're welcome!" }), user(text)]].concat();
    let wanted = [
        single("Draw me a cat wearing a space suit."), single("Male mir ein Bild von einem Leuchtturm im Sturm."),
        single("I need a wide wallpaper of a calm lake at night."), single("Can you make a logo for my bakery called Sunrise?"),
        single("Show me what a futuristic solar car might look like"), after("Make it night and let it snow."),
        after("Mach den Fuchs größer."), after("Now a blue bird instead"), later("Can you draw a second fox next to it?"),
        later("Create a picture of a sailing ship."), single("Surprise me with a cool picture"),
        single("Make me a random picture, anything you like"), single("Erstelle ein Bild, egal was"),
    ];
    let unwanted = [
        single("Hello there!"), single("What is the capital of France?"), single("Describe a sunset in two sentences."),
        single("How do I resize an image in Python?"), single("Schreibe ein kurzes Gedicht über den Herbst."),
        single("What is the newest version of Python?"), single("What camera is good for portraits?"), after("Thanks, that is lovely!"),
        after("Where do foxes live?"), later("Write a short story about this fox."),
    ];
    let dir = tempfile::tempdir().unwrap();
    let mut manager = LlamaManager::new(dir.path().to_path_buf(), Some(url), false, None, None);
    manager.tools.search_url = "http://127.0.0.1:9".into();
    manager.checks_before_tools.store(std::env::var("LIVE_CHECK").is_ok(), std::sync::atomic::Ordering::SeqCst);
    let manager = &manager;
    let ask = |messages: Vec<Value>| {
        let question = messages.last().unwrap()["content"].to_string();
        let tools = definitions(&["web_search".into(), "generate_image".into()], &json!({ "generate_image": { "prompt_style": style } }));
        async move {
            let (text, used) = (std::sync::Mutex::new(String::new()), std::sync::Mutex::new(Vec::new()));
            let result = manager
                .stream_inference(messages, tools, |part| {
                    match part {
                        ReplyPart::Text(t) => text.lock().unwrap().push_str(&t),
                        ReplyPart::Chunk(_) => unreachable!(),
                        ReplyPart::Tool(t) => used.lock().unwrap().push(t),
                    }
                    async { Ok(()) }
                })
                .await;
            let image = used.into_inner().unwrap().into_iter().find_map(|t| t.image);
            println!("- {question}\n    {image:?}\n    {:?} {:?}", text.into_inner().unwrap().chars().take(160).collect::<String>(), result.err());
            image.is_some()
        }
    };
    for text in ["Make it darker.", "Draw a blue bird.", "Write one sentence about this fox."] {
        let reply = std::sync::Mutex::new(String::new());
        let result = manager.stream_inference(after(text), Vec::new(), |part| {
            if let ReplyPart::Text(t) = part { reply.lock().unwrap().push_str(&t) }
            async { Ok(()) }
        }).await;
        let reply = reply.into_inner().unwrap();
        println!("WITHOUT THE TOOL {text} {:?} {:?}", reply.chars().take(140).collect::<String>(), result.err());
        assert!(!reply.contains("tool_call") && !reply.contains("generate_image"));
    }
    let called = join_all(wanted.map(ask)).await.into_iter().filter(|c| *c).count();
    let by_mistake = join_all(unwanted.map(ask)).await.into_iter().filter(|c| *c).count();
    println!("RESULT called {called} of 13 when wanted, {by_mistake} of 10 when not");
}

#[tokio::test]
async fn test_pause_through_the_local_server_survives_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let start = |port| {
        let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
        let server = Arc::clone(&manager);
        tokio::spawn(async move { local_server::run_local_server("127.0.0.1", port, server, &[]).await.unwrap() });
        (manager, LocalDaemonClient::new(port))
    };
    let (_first, client) = start(48497);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(client.list_nodes().await.unwrap().pause.is_none());
    assert_eq!(client.pause(Some(90)).await.unwrap(), "Models are paused for 1 h 30 min.");
    for wrong in [0, 7 * 24 * 60 + 1] {
        assert!(client.pause(Some(wrong)).await.unwrap_err().to_string().contains("7 days"));
    }
    let pause = client.list_nodes().await.unwrap().pause;
    assert!(pause.is_some());

    let (second, client) = start(48498);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(client.list_nodes().await.unwrap().pause, pause);
    client.resume().await.unwrap();
    assert!(client.list_nodes().await.unwrap().pause.is_none());
    client.pause(None).await.unwrap();
    assert_eq!(second.paused().unwrap().until, None);
    client.resume().await.unwrap();
    assert!(!std::fs::read_to_string(second.config_path()).unwrap().contains("\"pause\""));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn test_models_are_paused_while_a_chosen_program_runs() {
    use yume_engine::activity::{AutoPause, Mode};
    let dir = tempfile::tempdir().unwrap();
    // Under a name that nothing else has
    let game = dir.path().join("yume-test-game");
    std::fs::copy("/bin/sleep", &game).unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let watching = Arc::clone(&manager);
    tokio::spawn(async move { watching.watch_activity().await });
    let wait_until = |is_paused| {
        let manager = Arc::clone(&manager);
        async move {
            for _ in 0..80 {
                if manager.paused().is_some() == is_paused {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            panic!("still {:?}", manager.paused());
        }
    };
    let settings = AutoPause { mode: Mode::Games, programs: vec![game.display().to_string()] };
    let mut process = tokio::process::Command::new(&game).arg("60").kill_on_drop(true).spawn().unwrap();
    assert!(manager.paused().is_none());
    manager.set_auto_pause(settings).unwrap();
    wait_until(true).await;
    assert!(manager.is_auto_paused());
    manager.resume().await.unwrap();
    assert!(manager.paused().is_none());
    // The owner's own pause is independent of it
    manager.pause(Some(5)).await.unwrap();
    assert!(!manager.is_auto_paused());
    assert!(manager.paused().unwrap().until.is_some());
    manager.resume().await.unwrap();
    // Saving the settings again starts anew
    manager.set_auto_pause(manager.auto_pause()).unwrap();
    wait_until(true).await;
    assert_eq!(NodeManager::new(dir.path().into(), true, None).auto_pause().programs, ["yume-test-game"]);
    manager.set_auto_pause(AutoPause::default()).unwrap();
    wait_until(false).await;
    process.kill().await.unwrap();
}

#[cfg(unix)] // The fake llama-server is a shell script
#[tokio::test]
async fn test_uses_own_llama_server_in_place() {
    use std::os::unix::fs::PermissionsExt;
    use yume_engine::own_programs;
    let dir = tempfile::tempdir().unwrap();
    let (own, model) = (dir.path().join("my-llama"), dir.path().join("model.gguf"));
    let script = |version: &str| {
        let text = format!("#!/bin/sh\n[ \"$1\" = --version ] && {{ {version}; }}\n[ \"$1\" = --list-devices ] && exit 0\necho \"$@\" > '{}/args'\nexit 1\n", dir.path().display());
        std::fs::write(&own, text).unwrap();
        std::fs::set_permissions(&own, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    script("exit 0");
    std::fs::write(&model, "model").unwrap();
    let work_dir = dir.path().join("work");
    std::fs::create_dir_all(&work_dir).unwrap();
    let config = DaemonConfig {
        llama_server: Some(own_programs::find(&own).unwrap()),
        llama_args: own_programs::parse_args("--gpu-layers 0  --ctx-size 512").unwrap(),
        ..Default::default()
    };
    NodeManager::save_config_file(&work_dir.join("config.json"), &config).unwrap();
    let manager = NodeManager::new(work_dir.clone(), false, None);
    let source = format!("path:{}", model.display());
    let connect = || manager.connect_node(
        "own".into(), "t".into(), "ws://127.0.0.1:9999".into(), Some(source.clone()), None, Some("llm".into()),
    );
    assert!(connect().await.is_err(), "it exits at once");
    let args = std::fs::read_to_string(dir.path().join("args")).unwrap();
    // After the default size, so that the owner's one wins
    assert!(args.find("--ctx-size 512").unwrap() > args.find("--ctx-size 32768").unwrap(), "{args}");
    assert!(args.contains("--gpu-layers 0"));
    assert!(!work_dir.join("bin").exists(), "nothing is copied or downloaded");

    // Reported, and not replaced by a download
    script("echo missing library; exit 1");
    assert!(connect().await.unwrap_err().to_string().contains("missing library"));
    std::fs::remove_file(&own).unwrap();
    assert!(connect().await.unwrap_err().to_string().contains("no program"));
    assert!(!work_dir.join("bin").exists());

    assert!(own_programs::parse_args("--host=0.0.0.0").is_err());
    assert!(own_programs::parse_args("-m other.gguf").is_err());
    assert!(own_programs::parse_args("").unwrap().is_empty());
}
