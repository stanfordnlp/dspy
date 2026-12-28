# Tutorial: Fail-Closed Streamable HTTP MCP with DSPy

The main [MCP tutorial](index.md) demonstrates connecting DSPy to a local stdio MCP server. In production, many MCP servers expose remote **Streamable HTTP** endpoints whose tool catalogs mix public read-only queries, authenticated write operations, and high-impact actions.

This tutorial walks through [`battle_training_mcp.py`](battle_training_mcp.py), a standalone DSPy example connecting `dspy.Tool.from_mcp_tool` and `dspy.ReAct` to the public Streamable HTTP endpoint `https://api.battle.training/mcp` with fail-closed security defaults.

## Install Dependencies

```shell
pip install -U "dspy[mcp]"
```

No API key is required for read-only probing (`--probe`). To run the full `dspy.ReAct` agent, configure an LM provider key (for example `OPENAI_API_KEY`). To opt into authenticated arena operations, export `BATTLE_TRAINING_API_KEY`.

## Architecture & Security Controls

1. **Strict HTTPS Endpoint Validation & Connect-Time DNS Pinning (`validate_mcp_url`, `_PublicAddressHTTPTransport`)**
   - Enforces `https://`, restricts endpoints to `DEFAULT_ALLOWED_HOSTS` (`api.battle.training`, overridable via `allowed_hosts` / `--allowed-host`), and rejects control characters, embedded credentials, URL fragments, empty DNS labels, raw IP literals (including IPv4-mapped IPv6, multicast, NAT64, and octal-ambiguous IPv4), and local/internal hostnames (`localhost`, `.local`, `.internal`, cloud metadata hosts).
   - Resolves DNS at connect time, rejects any non-public resolved IP address, and connects directly to the validated IP (preventing DNS-rebinding SSRF while keeping TLS SNI/certificate verification on the original hostname).
   - Permits `http://localhost` or loopback IPs only when `allow_insecure_local=True` is passed explicitly for local test servers.

2. **Hardened Streamable HTTP Transport (`build_streamable_http_client`, `open_battle_training_session`)**
   - Configures an explicit `httpx.AsyncClient(verify=True, follow_redirects=False, trust_env=False, timeout=httpx.Timeout(...), transport=_PublicAddressHTTPTransport(...))` so redirects, ambient `.netrc`/proxy settings, and private DNS responses never leak credentials or reach internal services.
   - Passes optional `BATTLE_TRAINING_API_KEY` exclusively via the `Authorization: Bearer` header.
   - Supports both MCP SDK v1 (`httpx_client_factory`) and v2 (`http_client`) Streamable HTTP transports while preserving all client hardening settings, and fails closed on transports that accept neither.

3. **Fail-Closed Least-Privilege Tool Partitioning (`classify_arena_tools`, `load_battle_training_tools`)**
   - **12 public read-only tools** are enabled by default (`get_started`, `controller_api`, `get_starter`, `get_starter_sub`, `get_rules`, `get_bot`, `get_ladder`, `list_matches`, `get_match`, `list_ladders`, `get_cup`, `get_live`).
   - **`whoami`** is enabled only when `BATTLE_TRAINING_API_KEY` is configured.
   - **7 non-financial write tools** (`create_account`, `create_bot`, `set_bot_x`, `set_operator_x`, `upload_version`, `enrol_ladder`, `scrimmage`) stay disabled unless `--enable-write-tools` is passed.
   - **`set_payout_wallet`** and any unrecognized remote tool names are permanently excluded and refused.
   - Every exposed tool has any remote `key` schema field stripped (`strip_key_from_mcp_tool`) and refuses inline `key` keyword arguments at runtime.
   - Theater-scoped read tools (`controller_api`, `get_starter`, `get_rules`) optionally bind a default `--theater` (`armor`, `sub`, `air`, or `space`).

4. **Deterministic Local Controller Preflight & Upload Gate (`validate_controller_source`, `ControllerUploadGate`)**
   - Exposes `validate_battle_controller` as a local `dspy.Tool` backed by a comment-, string-, template-, and regex-literal-aware JavaScript scanner checking the 262,144-byte arena cap, required callable `tick(...)` handler, forbidden isolated-VM host APIs, and Season 3 Armor `terrainSpeed` usage.
   - Wraps `upload_version` so uploads are denied with `PermissionError` unless the exact SHA-256 digest of `source` passed `validate_battle_controller` in the current session.

## Keyless Live Probe

Verify Streamable HTTP discovery, tool partitioning, credential stripping, and local starter validation without an LLM key:

```shell
python docs/docs/tutorials/mcp/battle_training_mcp.py \
  --probe \
  --theater armor \
  --validate-starter armor
```

Supported theaters: `armor`, `sub`, `air`, `space`.

## Running the `dspy.ReAct` Agent

```shell
export OPENAI_API_KEY="sk-..."
python docs/docs/tutorials/mcp/battle_training_mcp.py \
  --model openai/gpt-4o-mini \
  --theater armor \
  --prompt "Inspect the current public ladder and summarize how the armor starter uses terrainSpeed."
```

To enable authenticated write operations (still keeping `set_payout_wallet` permanently blocked and gating `upload_version` behind `validate_battle_controller`):

```shell
export BATTLE_TRAINING_API_KEY="..."
python docs/docs/tutorials/mcp/battle_training_mcp.py \
  --enable-write-tools \
  --theater armor \
  --prompt "Validate the official armor starter locally and summarize the preflight report."
```

## Offline Verification

The accompanying deterministic test suite patches `socket.socket`, `socket.create_connection`, and `socket.getaddrinfo` so zero real network traffic occurs:

```shell
uv run pytest tests/utils/test_battle_training_mcp_example.py -v
uv run pytest tests/utils/test_battle_training_mcp_example.py -m extra --extra -v
```
