# yumed

`yumed` runs AI models on your own computer and lets you chat with them from anywhere through [yume.host](https://yume.host). It connects outward, so you don't need to open ports or set up a VPN. Messages are end-to-end encrypted between your browser and `yumed`.

**This is a beta.** The encryption has not been reviewed by an outside expert yet.

## Install

You need [Rust](https://rustup.rs) and a C compiler (`build-essential` on Debian and Ubuntu, the Xcode command line tools on macOS, the Visual Studio Build Tools on Windows).

```bash
cargo install --locked --git https://github.com/4-en/yumed
```

To update, run the same command again, then `yumed --stop` and `yumed`. It is mainly tested on Linux; on macOS and Windows, only automated tests have run so far.

## Use

1. Start the daemon:

   ```bash
   yumed
   ```

   The first time, it asks whether to start automatically with your computer. Say yes if you want to reach your models from other devices. A computer that is asleep cannot be reached, so also check its energy settings.

2. Open the Nodes page on [yume.host](https://yume.host) on the same computer. It suggests a model that suits your hardware. Click **Set up**. For a different computer, click **Add Node** and run the `yumed --connect ...` command from the node page there. With the model set to "Automatic", `yumed` chooses one itself.

The first start downloads [llama.cpp](https://github.com/ggml-org/llama.cpp) and the model, which can take several minutes. On Linux, the llama.cpp download needs Ubuntu 22.04 or newer (24.04 on ARM) or a similarly recent system. On older ones `yumed` compiles it, which needs git, CMake and a C++ compiler. Nodes start again on their own the next time you run `yumed`.

| Command | |
| --- | --- |
| `yumed --list` | Show your nodes and their key fingerprints |
| `yumed --stop` | Stop the daemon, or one node with `--stop <node-id>` |
| `yumed --start <node-id>` | Start a stopped node |
| `yumed --disconnect <node-id>` | Remove a node |
| `yumed --local-url <url>` | Use a running OpenAI-compatible server, such as Ollama, instead of llama.cpp |
| `yumed --autostart on` | Start in the background with this computer, or `off` to stop doing that |
| `yumed --help` | Show all options |

NVIDIA cards and Apple Silicon are used automatically. For NVIDIA you only need the driver: the CUDA libraries (about 400 MB) are downloaded if they are missing. AMD cards are not detected yet, so models run on the CPU there.

## What it does on your computer

- Everything is stored in `~/.yume`: settings, node keys, llama.cpp and models. To uninstall, run `yumed --autostart off` and `yumed --stop`, delete that folder and run `cargo uninstall yumed`.
- It connects to the relay (`wss://api.yume.host`, or another one set with `--relay`) and downloads llama.cpp from GitHub and models from the address you choose, usually Hugging Face.
- If you allow it to start automatically, it adds a systemd user service (Linux), a launch agent (macOS) or an entry under `Run` in your part of the registry (Windows).
- It listens on `127.0.0.1:24848`, so that the web app and the commands above can control it. Browsers may only do so from `https://yume.host` and addresses you add with `--allow-origin`. Other programs on your computer can control it too. Don't use `--host 0.0.0.0` in a network you don't trust.

Keep the connect command private: it contains the secrets of your node.

## Tools

Models can use tools while they answer, if the web app allows it for the chat. For now there is one:

- **Web search** sends the search words to [Exa](https://exa.ai), from this computer and without an account. Exa may keep the words and use them to improve its services. Its free access is limited; for heavier use, set your own key in `EXA_API_KEY`. yumed passes the results to the model and does not open the pages itself.

## Encryption

The relay passes messages on but cannot read them. It does see which account uses which node, when, and roughly how much is sent. Whoever runs a node can read what is sent to it.

- **Requests** are encrypted to the long-term key of the node with HPKE (RFC 9180: DHKEM P-256, HKDF-SHA256, AES-256-GCM), using a new temporary key each time. They are bound to the node ID. Old and repeated requests are rejected.
- **Replies** use AES-256-GCM with a key derived from the HPKE exporter secret and a random value, similar to Oblivious HTTP (RFC 9458). Parts are numbered and the end is marked, so changes, gaps and cut-offs are noticed.
- **Node keys** are verified by the browser, not by the server. The connect command contains a pairing secret that the server never sees, and the node uses it to prove its key with an HMAC. Invite links carry a hash of the key.
- **Plain-text requests** are always refused.

If a node's private key is stolen, recorded messages to that node can be decrypted. The code is in [`src/e2ee.rs`](src/e2ee.rs), with test vectors in [`testdata`](testdata).

Please report security problems privately through **Security > Report a vulnerability** on GitHub.

## Development

This repository is a copy of the daemon from a private repository, updated with each release. Issues and pull requests are welcome; accepted changes appear with the next release.

```bash
cargo test
cargo run -- --mock   # answers without a model
```

## License

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option. Unless you state otherwise, any contribution you submit is licensed the same way, without additional terms.
