use std::sync::{Arc, Mutex};
use yume_engine::hardware::HardwareBackend;
use yume_engine::llama_manager::LlamaManager;
use yume_engine::local_server::{self, ConnectPayload, LocalDaemonClient};
use yume_engine::node_manager::NodeManager;

#[test]
fn test_hardware_detection() {
    let hw = HardwareBackend::detect();
    println!("Detected hardware: {:?}", hw);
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
        .stream_inference("Hello yume.host", &[], move |token| {
            let t = Arc::clone(&tokens_clone);
            async move {
                t.lock().unwrap().push(token);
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

#[tokio::test]
async fn test_node_manager_fails_and_closes_node_when_sidecar_fails() {
    let temp_dir = tempfile::tempdir().unwrap();
    let bin_dir = temp_dir.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();

    let failing_bin = bin_dir.join("llama-server");
    // Binary that responds to --version but exits with code 1 when launched as server
    std::fs::write(
        &failing_bin,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo \"version: 9999 (b9999)\"\n  exit 0\nfi\necho 'error: unknown model architecture'\nexit 1\n",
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

    let b10977_script = temp_dir.path().join("llama-server-10977");
    std::fs::write(&b10977_script, "#!/bin/sh\necho 'version: 0.4.1-dev (build 10977, commit 0ecb159c9)'\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&b10977_script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&b10977_script, perms).unwrap();
    }

    assert_eq!(LlamaInstaller::get_binary_build_number(&b4000_script), Some(4000));
    assert_eq!(LlamaInstaller::get_binary_build_number(&b10977_script), Some(10977));
}

#[tokio::test]
#[ignore]
async fn test_live_llama_upgrade() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    use yume_engine::llama_installer::LlamaInstaller;
    let home = std::env::var("HOME").unwrap();
    let work_dir = std::path::PathBuf::from(home).join(".yume");
    let res = LlamaInstaller::ensure_installed(&work_dir).await;
    println!("Upgrade result: {:?}", res);
    assert!(res.is_ok());
    let bin = res.unwrap();
    let build = LlamaInstaller::get_binary_build_number(&bin);
    println!("Installed build: {:?}", build);
    assert!(build.unwrap() >= 5100);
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
    std::fs::write(&bin, "#!/bin/sh\necho 'version: 9999 (b9999)'\n").unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let manager = NodeManager::new(dir.path().to_path_buf(), false, None);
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
async fn test_download_is_complete_or_absent() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("file");
    let downloader = yume_engine::downloader::Downloader::new();
    downloader.download_file(&serve("200 OK", "whole", 5).await, &target, None).await.unwrap();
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
        .stream_inference("hi", &[], |token| {
            reply.lock().unwrap().push_str(&token);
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
    std::fs::write(&bin, "#!/bin/sh\necho 'version: 9999 (b9999)'\n").unwrap();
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
    let script = "#!/bin/sh\n[ \"$1\" = --version ] && echo 'version: 9999 (b9999)' && exit 0\necho \"$@\" > \"$0.args\"\nexit 1\n";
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
