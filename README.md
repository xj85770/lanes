# Lanes

A thin, local-first cockpit for keeping several model or agent conversations visible and active at the same time. Every lane keeps TTFT, live decode tok/s, output tokens, and E2E latency pinned above the conversation.

Lanes is adapted from Tony Dinh's MIT-licensed [2Wild Coding Agent Latency Monitor](https://github.com/tonyd2wild/2Wild-Coding-Agent-Latency-Monitor). The original benchmark monitor supplied the key pattern: tiny standard-library server, real streaming metrics, and upstream cancellation. This fork changes benchmark runs into independent multi-turn chats.

## What it does

- Shows one to six independent chat lanes; four by default.
- Talks to every OpenAI-compatible model in `~/.config/xav-agent/models.json`.
- Supports raw model conversations and a direct XAV open-harness mode. ERI remains a harness/profile, never a model seat.
- Loads and unloads model seats through XAV from each lane and reports actual backend residency.
- Sends one prompt to one lane or broadcasts it to every visible lane concurrently (**Send all**).
- **Crew room** panel: shared community chat (same `~/vault/crew-room` as `crew-room` CLI). Ask-all can post the prompt + short lane results into the room so every seat sees the project thread.
- Shows live per-lane TTFT, tok/s, E2E, token count, and aggregate tok/s.
- Stops a single upstream generation without disturbing the other lanes.
- **Kill all** (toolbar + `Esc` when any lane is busy) cancels every busy lane and all upstream streams via `/api/stop-all`.
- Persists lane settings and recent conversation history in browser local storage.
- Uses only Python's standard library and one HTML file.

## Run

```sh
cd ~/code/lanes
/opt/homebrew/opt/python@3.14/bin/python3.14 server.py
```

Open <http://127.0.0.1:7901/>.

Options:

```sh
lanes --host 127.0.0.1 --port 7901
LANES_REGISTRY=/path/to/models.json lanes
```

Lanes binds to localhost by default. Each lane's Load/Unload control delegates residency to XAV, so XAV's memory budgets and mutually exclusive heavy-seat rules remain authoritative.

## Two deliberately small paths

- **Raw model** sends one OpenAI-compatible streaming request directly to the selected resident backend. Use this for the least overhead and highest aggregate tok/s.
- **Open harness** calls XAV's agent loop directly with `XAV_OPEN=1`, streaming model and tool events without council, judge, router, or orchestrator model calls. Use it when a lane needs tools. XAV's protected-path guards and the operating system's permissions still apply.

Lanes keeps two explicit owner boundaries: delete operations and external post/push/upload/submit operations return a one-time `APPROVE DELETE …` or `APPROVE POST …` phrase and do not run until the owner sends that exact phrase back. Everything else remains owner-open.

The model selector distinguishes `ready` (weights resident now), `installed` (known to XAV but stopped), and `missing`. Missing seats cannot be loaded from Lanes. Heavy seats such as DSV4/GLM may displace light oMLX seats because XAV owns the memory governor.

## License

MIT. See [LICENSE](LICENSE).
