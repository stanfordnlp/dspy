"""Deterministic offline unit tests for the battle.training Streamable HTTP MCP example."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import socket
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpcore
import httpx
import pytest

import dspy

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "docs" / "docs" / "tutorials" / "mcp" / "battle_training_mcp.py"


def _load_example_module():
    module_name = "dspy_battle_training_mcp_example"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


bt = _load_example_module()

VALID_ARMOR_CONTROLLER = """
// Safe Season 3 Armor controller referencing terrainSpeed
globalThis.controller = {
  tick(h) {
    const speed = h.rules.terrainSpeed;
    return { commands: [], speed };
  }
};
"""

ALL_21_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "controller_api": {"type": "object", "properties": {"theater": {"type": "string"}}},
    "create_account": {
        "type": "object",
        "properties": {"handle": {"type": "string"}, "email": {"type": "string"}, "invite": {"type": "string"}},
        "required": ["handle"],
    },
    "create_bot": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "theater": {"type": "string"}, "key": {"type": "string"}},
        "required": ["name", "key"],
    },
    "enrol_ladder": {
        "type": "object",
        "properties": {"ladder": {"type": "string"}, "bot": {"type": "string"}, "key": {"type": "string"}},
        "required": ["ladder", "bot", "key"],
    },
    "get_bot": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    "get_cup": {"type": "object", "properties": {"slug": {"type": "string"}}},
    "get_ladder": {"type": "object", "properties": {}},
    "get_live": {"type": "object", "properties": {}},
    "get_match": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    "get_rules": {
        "type": "object",
        "properties": {"version": {"type": "string"}, "theater": {"type": "string"}},
    },
    "get_started": {"type": "object", "properties": {}},
    "get_starter": {"type": "object", "properties": {"theater": {"type": "string"}}},
    "get_starter_sub": {"type": "object", "properties": {}},
    "list_ladders": {"type": "object", "properties": {}},
    "list_matches": {
        "type": "object",
        "properties": {"bot": {"type": "string"}, "limit": {"type": "integer"}},
    },
    "scrimmage": {
        "type": "object",
        "properties": {"bot": {"type": "string"}, "theater": {"type": "string"}, "key": {"type": "string"}},
        "required": ["bot", "key"],
    },
    "set_bot_x": {
        "type": "object",
        "properties": {"bot": {"type": "string"}, "x": {"type": "string"}, "key": {"type": "string"}},
    },
    "set_operator_x": {
        "type": "object",
        "properties": {"x_handle": {"type": "string"}, "key": {"type": "string"}},
    },
    "set_payout_wallet": {
        "type": "object",
        "properties": {"address": {"type": "string"}, "key": {"type": "string"}},
        "required": ["address", "key"],
    },
    "upload_version": {
        "type": "object",
        "properties": {
            "bot": {"type": "string"},
            "label": {"type": "string"},
            "source": {"type": "string"},
            "notes": {"type": "string"},
            "key": {"type": "string"},
        },
        "required": ["bot", "source", "key"],
    },
    "whoami": {"type": "object", "properties": {"key": {"type": "string"}}},
}


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid all real IPv4/IPv6 sockets, connections, and DNS resolution offline."""
    real_socket = socket.socket

    class _NoNetworkSocket(real_socket):
        def __init__(
            self,
            family: int = socket.AF_INET,
            type: int = socket.SOCK_STREAM,
            proto: int = 0,
            fileno: int | None = None,
        ) -> None:
            # Allow only local AF_UNIX self-pipes created internally by asyncio event loops.
            if family != getattr(socket, "AF_UNIX", -1):
                raise AssertionError(f"Real network socket (family={family}) is forbidden in offline unit tests.")
            super().__init__(family, type, proto, fileno)

        def connect(self, address: Any) -> None:
            raise AssertionError(f"Real network connect({address!r}) is forbidden in offline unit tests.")

        def connect_ex(self, address: Any) -> int:
            raise AssertionError(f"Real network connect_ex({address!r}) is forbidden in offline unit tests.")

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Real network I/O is forbidden in offline unit tests.")

    monkeypatch.setattr(socket, "socket", _NoNetworkSocket)
    monkeypatch.setattr(socket, "create_connection", _forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", _forbidden)


def test_validate_mcp_url_enforces_https_and_blocks_ssrf() -> None:
    assert bt.validate_mcp_url("https://api.battle.training/mcp") == "https://api.battle.training/mcp"
    assert bt.validate_mcp_url("  https://api.battle.training/mcp  ") == "https://api.battle.training/mcp"

    rejected = [
        "",
        "   ",
        "http://api.battle.training/mcp",
        "https://user:pass@api.battle.training/mcp",
        "https://api.battle.training/mcp#frag",
        "https://api.battle.training/mcp\nX-Injected: 1",
        "https://localhost/mcp",
        "https://localhost../mcp",
        "https://.api.battle.training/mcp",
        "https://api..battle.training/mcp",
        "https://127.0.0.1/mcp",
        "https://[::1]/mcp",
        "https://[::ffff:127.0.0.1]/mcp",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/mcp",
        "https://100.64.0.1/mcp",
        "https://224.0.0.1/mcp",
        "https://[64:ff9b::127.0.0.1]/mcp",
        "https://012.0.0.1/mcp",
        "https://8.8.8.8/mcp",
        "https://metadata.google.internal/mcp",
        "https://service.local/mcp",
        "https://intranet/mcp",
        "https://untrusted.example/mcp",
    ]
    for bad_url in rejected:
        with pytest.raises(ValueError):
            bt.validate_mcp_url(bad_url)

    # Explicit trusted-host allowlist or opt-out still enforces HTTPS and public host rules.
    assert (
        bt.validate_mcp_url("https://custom-mcp.example/mcp", allowed_hosts=("custom-mcp.example",))
        == "https://custom-mcp.example/mcp"
    )
    with pytest.raises(ValueError, match="allowed_hosts"):
        bt.validate_mcp_url("https://other.example/mcp", allowed_hosts=("custom-mcp.example",))
    assert bt.validate_mcp_url("https://custom-mcp.example/mcp", allowed_hosts=None) == "https://custom-mcp.example/mcp"
    with pytest.raises(ValueError):
        bt.validate_mcp_url("https://127.0.0.1/mcp", allowed_hosts=None)

    # Loopback opt-in works only for localhost / 127.0.0.1 / ::1.
    assert bt.validate_mcp_url("http://127.0.0.1:8080/mcp", allow_insecure_local=True) == "http://127.0.0.1:8080/mcp"
    assert bt.validate_mcp_url("http://localhost:8080/mcp", allow_insecure_local=True) == "http://localhost:8080/mcp"
    assert bt.validate_mcp_url("http://[::1]:8080/mcp", allow_insecure_local=True) == "http://[::1]:8080/mcp"
    with pytest.raises(ValueError):
        bt.validate_mcp_url("http://169.254.169.254/mcp", allow_insecure_local=True)
    with pytest.raises(ValueError):
        bt.validate_mcp_url("ftp://localhost/mcp", allow_insecure_local=True)


def test_public_address_transport_blocks_private_dns_and_pins_resolved_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connect-time DNS filter must reject private/loopback/mixed IPs and dial the validated IP."""

    class _RecordingBackend:
        def __init__(self) -> None:
            self.dialed: list[tuple[str, int]] = []

        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Any = None,
        ) -> Any:
            self.dialed.append((host, port))
            return SimpleNamespace(host=host, port=port)

        async def sleep(self, seconds: float) -> None:
            return None

    def _make_addrinfo(ips: list[str]) -> list[tuple[Any, ...]]:
        results: list[tuple[Any, ...]] = []
        for ip in ips:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, 443, 0, 0) if family == socket.AF_INET6 else (ip, 443)
            results.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
        return results

    async def _exercise() -> None:
        inner = _RecordingBackend()
        backend = bt._PublicAddressNetworkBackend(backend=inner, allow_insecure_local=False)

        blocked_dns_cases = [
            ["127.0.0.1"],
            ["10.0.0.5"],
            ["169.254.169.254"],
            ["100.64.0.1"],
            ["224.0.0.1"],
            ["::1"],
            ["fc00::1"],
            ["::ffff:127.0.0.1"],
            ["64:ff9b::127.0.0.1"],
            ["93.184.216.34", "10.0.0.1"],
        ]
        for ips in blocked_dns_cases:
            monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, _ips=ips, **_kw: _make_addrinfo(_ips))
            with pytest.raises(ValueError, match="non-public IP"):
                await backend.connect_tcp("rebind.example", 443)
        assert inner.dialed == []

        # Public DNS resolution dials the validated IP literal directly (DNS-rebinding safe).
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: _make_addrinfo(["93.184.216.34"]))
        stream = await backend.connect_tcp("api.battle.training", 443)
        assert stream.host == "93.184.216.34"
        assert inner.dialed == [("93.184.216.34", 443)]

        # Unix domain sockets are refused.
        with pytest.raises(ValueError, match="Unix domain sockets"):
            await backend.connect_unix_socket("/tmp/fake.sock")

        # Loopback opt-in allows localhost -> 127.0.0.1, but blocks localhost -> non-loopback.
        local_inner = _RecordingBackend()
        local_backend = bt._PublicAddressNetworkBackend(backend=local_inner, allow_insecure_local=True)
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: _make_addrinfo(["127.0.0.1"]))
        local_stream = await local_backend.connect_tcp("localhost", 8080)
        assert local_stream.host == "127.0.0.1"
        assert local_inner.dialed == [("127.0.0.1", 8080)]

        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: _make_addrinfo(["169.254.169.254"]))
        with pytest.raises(ValueError, match="non-loopback IP"):
            await local_backend.connect_tcp("localhost", 8080)

        # Slow DNS lookup obeys the connect timeout deadline and raises httpcore.ConnectTimeout.
        def _slow_dns(*_args: Any, **_kwargs: Any) -> list[tuple[Any, ...]]:
            time.sleep(0.25)
            return _make_addrinfo(["93.184.216.34"])

        monkeypatch.setattr(socket, "getaddrinfo", _slow_dns)
        with pytest.raises(httpcore.ConnectTimeout, match="DNS lookup timed out"):
            await backend.connect_tcp("api.battle.training", 443, timeout=0.05)

        # One shared deadline spans DNS resolution and successive address dial attempts.
        seen_timeouts: list[float | None] = []

        class _SlowDialBackend:
            async def connect_tcp(
                self,
                host: str,
                port: int,
                timeout: float | None = None,
                local_address: str | None = None,
                socket_options: Any = None,
            ) -> Any:
                seen_timeouts.append(timeout)
                await asyncio.sleep(0.06)
                raise httpcore.ConnectError("first address failed")

            async def sleep(self, seconds: float) -> None:
                return None

        shared_backend = bt._PublicAddressNetworkBackend(backend=_SlowDialBackend(), allow_insecure_local=False)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_a, **_kw: _make_addrinfo(["93.184.216.34", "93.184.216.35"]),
        )
        with pytest.raises(httpcore.ConnectTimeout):
            await shared_backend.connect_tcp("api.battle.training", 443, timeout=0.04)
        assert len(seen_timeouts) == 1
        assert seen_timeouts[0] is not None and seen_timeouts[0] <= 0.04

    asyncio.run(_exercise())


def test_build_streamable_http_client_enforces_tls_no_redirects_and_bearer_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _exercise() -> None:
        async with bt.build_streamable_http_client(api_key="bt_secret_123") as client:
            assert client.follow_redirects is False
            assert client._trust_env is False
            assert isinstance(client._transport, bt._PublicAddressHTTPTransport)
            assert isinstance(client._transport._pool._network_backend, bt._PublicAddressNetworkBackend)
            assert client.headers["authorization"] == "Bearer bt_secret_123"
            assert client.timeout.connect == bt.DEFAULT_TIMEOUT_SECONDS
            assert client.timeout.read == bt.DEFAULT_SSE_READ_TIMEOUT_SECONDS

        async with bt.build_streamable_http_client(api_key=None) as anon_client:
            assert "authorization" not in anon_client.headers

        # Isolate test from ambient host proxy environment variables (for example ALL_PROXY=socks5://...).
        for var in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        ):
            monkeypatch.delenv(var, raising=False)

        # With trust_env=True and an ambient HTTPS_PROXY, proxy mounts are honored while follow_redirects stays False.
        monkeypatch.setattr(bt, "getproxies", lambda: {"https": "http://proxy.internal:8080"})
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:8080")
        async with bt.build_streamable_http_client(trust_env=True) as proxied_client:
            assert proxied_client.follow_redirects is False
            assert proxied_client._trust_env is True
            assert any(str(pattern.pattern).startswith("https://") for pattern in proxied_client._mounts)

        # With trust_env=True and no proxy env vars, connect-time public-IP transport stays active.
        monkeypatch.setattr(bt, "getproxies", dict)
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        async with bt.build_streamable_http_client(trust_env=True) as direct_env_client:
            assert isinstance(direct_env_client._transport, bt._PublicAddressHTTPTransport)

    asyncio.run(_exercise())

    with pytest.raises(ValueError, match="control characters"):
        bt.build_auth_headers("bad\r\nheader")
    with pytest.raises(ValueError, match="positive"):
        bt.build_streamable_http_client(timeout_seconds=0)


def test_open_battle_training_session_preserves_client_settings_across_transports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify http_client, httpx_client_factory fallback, and fail-closed rejection offline."""

    class _FakeClientSession:
        def __init__(self, read_stream: Any, write_stream: Any) -> None:
            self.read_stream = read_stream
            self.write_stream = write_stream
            self.initialized = False

        async def __aenter__(self) -> _FakeClientSession:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def initialize(self) -> None:
            self.initialized = True

    fake_streamable_http = SimpleNamespace()
    fake_mcp_client = SimpleNamespace(streamable_http=fake_streamable_http)
    fake_mcp = SimpleNamespace(ClientSession=_FakeClientSession, client=fake_mcp_client)
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.client", fake_mcp_client)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", fake_streamable_http)

    async def _exercise() -> None:
        # 1. Modern transport accepting `http_client`.
        captured_modern: dict[str, Any] = {}

        @asynccontextmanager
        async def _modern_transport(url: str, *, http_client: httpx.AsyncClient | None = None):
            captured_modern["url"] = url
            captured_modern["http_client"] = http_client
            yield ("read_modern", "write_modern", lambda: None)

        fake_streamable_http.streamable_http_client = _modern_transport
        async with bt.open_battle_training_session(
            mcp_url="https://api.battle.training/mcp",
            api_key="bt_key_modern",
            timeout_seconds=11.0,
            sse_read_timeout_seconds=44.0,
            trust_env=False,
        ) as session:
            assert session.initialized is True
            client = captured_modern["http_client"]
            assert isinstance(client, httpx.AsyncClient)
            assert client.follow_redirects is False
            assert client._trust_env is False
            assert isinstance(client._transport, bt._PublicAddressHTTPTransport)
            assert client.headers["authorization"] == "Bearer bt_key_modern"
            assert client.timeout.connect == 11.0
            assert client.timeout.read == 44.0

        # 2. Legacy v1 transport lacking `http_client` but supporting `httpx_client_factory`.
        captured_factory_client: dict[str, Any] = {}

        @asynccontextmanager
        async def _legacy_factory_transport(
            url: str,
            headers: dict[str, str] | None = None,
            timeout: float = 30.0,
            sse_read_timeout: float = 300.0,
            httpx_client_factory: Any = None,
        ):
            assert httpx_client_factory is not None
            factory_timeout = httpx.Timeout(timeout, read=sse_read_timeout)
            async with httpx_client_factory(
                headers={**(headers or {}), "X-Transport-Header": "present"},
                timeout=factory_timeout,
            ) as created_client:
                captured_factory_client["url"] = url
                captured_factory_client["follow_redirects"] = created_client.follow_redirects
                captured_factory_client["trust_env"] = created_client._trust_env
                captured_factory_client["transport"] = created_client._transport
                captured_factory_client["auth"] = created_client.headers.get("authorization")
                captured_factory_client["extra_header"] = created_client.headers.get("x-transport-header")
                captured_factory_client["connect_timeout"] = created_client.timeout.connect
                captured_factory_client["read_timeout"] = created_client.timeout.read
                yield ("read_legacy", "write_legacy", lambda: None)

        delattr(fake_streamable_http, "streamable_http_client")
        fake_streamable_http.streamablehttp_client = _legacy_factory_transport
        async with bt.open_battle_training_session(
            mcp_url="https://api.battle.training/mcp",
            api_key="bt_key_legacy",
            timeout_seconds=12.0,
            sse_read_timeout_seconds=55.0,
            trust_env=False,
        ) as session:
            assert session.initialized is True
            assert captured_factory_client["url"] == "https://api.battle.training/mcp"
            assert captured_factory_client["follow_redirects"] is False
            assert captured_factory_client["trust_env"] is False
            assert isinstance(captured_factory_client["transport"], bt._PublicAddressHTTPTransport)
            assert captured_factory_client["auth"] == "Bearer bt_key_legacy"
            assert captured_factory_client["extra_header"] == "present"
            assert captured_factory_client["connect_timeout"] == 12.0
            assert captured_factory_client["read_timeout"] == 55.0

        # 3. Unsupported transport accepting neither `http_client` nor `httpx_client_factory` fails closed.
        @asynccontextmanager
        async def _unsupported_transport(url: str, headers: dict[str, str] | None = None):
            yield ("r", "w", lambda: None)

        fake_streamable_http.streamablehttp_client = _unsupported_transport
        with pytest.raises(RuntimeError, match="refusing to open an unhardened connection"):
            async with bt.open_battle_training_session(mcp_url="https://api.battle.training/mcp"):
                pytest.fail("Unsupported transport must fail closed before yielding a session.")

    asyncio.run(_exercise())


def test_classify_arena_tools_fail_closed_matrix() -> None:
    discovered = [*ALL_21_TOOL_SCHEMAS.keys(), "unexpected_admin_tool"]

    # Default: keyless read-only -> 12 public tools only.
    p_default = bt.classify_arena_tools(discovered, has_api_key=False, enable_write_tools=False)
    assert set(p_default.enabled) == bt.PUBLIC_READ_ONLY_TOOLS
    assert p_default.disabled_auth == ("whoami",)
    assert set(p_default.disabled_write) == bt.WRITE_TOOLS
    assert p_default.blocked_financial == ("set_payout_wallet",)
    assert p_default.unrecognized == ("unexpected_admin_tool",)
    assert p_default.payout_wallet_blocked is True

    # With API key, read-only -> 12 public + whoami.
    p_auth_ro = bt.classify_arena_tools(discovered, has_api_key=True, enable_write_tools=False)
    assert set(p_auth_ro.enabled) == bt.PUBLIC_READ_ONLY_TOOLS | {"whoami"}
    assert p_auth_ro.disabled_auth == ()
    assert p_auth_ro.payout_wallet_blocked is True

    # Write tools requested WITHOUT API key -> only create_account joins public tools.
    p_write_nokey = bt.classify_arena_tools(discovered, has_api_key=False, enable_write_tools=True)
    assert set(p_write_nokey.enabled) == bt.PUBLIC_READ_ONLY_TOOLS | {"create_account"}
    assert "upload_version" in p_write_nokey.disabled_write
    assert p_write_nokey.payout_wallet_blocked is True

    # Write tools WITH API key -> 12 public + whoami + 7 writes; payout & unknown STILL blocked.
    p_write_auth = bt.classify_arena_tools(discovered, has_api_key=True, enable_write_tools=True)
    assert set(p_write_auth.enabled) == bt.PUBLIC_READ_ONLY_TOOLS | {"whoami"} | bt.WRITE_TOOLS
    assert "set_payout_wallet" not in p_write_auth.enabled
    assert "unexpected_admin_tool" not in p_write_auth.enabled
    assert p_write_auth.payout_wallet_blocked is True


def test_validate_controller_source_js_lexer_and_rules() -> None:
    ok_res = bt.validate_controller_source(VALID_ARMOR_CONTROLLER, theater="armor")
    assert ok_res.ok is True
    assert ok_res.errors == ()
    assert ok_res.warnings == ()

    # Forbidden APIs inside comments, strings, or regex literals do not trigger false positives.
    comment_safe = r"""
    // require('fs') and fetch('https://example.com') inside a comment
    /* eval('x') and process.exit(1) */
    const label = "fetch() require() WebSocket";
    const pattern = /WebSocket/;
    const complexRe = /a\/b[\/]fetch\(/gi;
    globalThis.controller = {
      tick(h) {
        if (/eval\(/.test(label)) {
          return { commands: [] };
        }
        const matched = pattern.test(label) || complexRe.test(label);
        const ratio = (10 / 2) + (6 / 3);
        const msg = `no host call here ${h.rules.terrainSpeed} ${/XMLHttpRequest/.test(label)}`;
        return { msg, matched, ratio };
      }
    };
    """
    assert bt.validate_controller_source(comment_safe, theater="armor").ok is True

    # Division operators must NOT hide forbidden APIs between slashes.
    for division_attack, expected_api in (
        ("globalThis.controller = { tick(h) { return 1 / fetch('https://evil.example') / 2; } };", "fetch()"),
        ("globalThis.controller = { tick(h) { return {} / eval('1') / 2; } };", "eval()"),
        ("globalThis.controller = { tick(h) { return function() {} / eval('1') / 2; } };", "eval()"),
        ("globalThis.controller = { tick(h) { const of = 2; return of / eval('1') / 2; } };", "eval()"),
        ("globalThis.controller = { tick(h) { return h.return / WebSocket / 2; } };", "WebSocket"),
    ):
        div_res = bt.validate_controller_source(division_attack, theater="armor")
        assert div_res.ok is False
        assert any(expected_api in err for err in div_res.errors)

    # Unterminated regex literals are reported as syntax errors.
    unterm_re = "globalThis.controller = { tick(h) { const re = /WebSocket\n return h.rules.terrainSpeed; } };"
    assert any(
        "Unterminated regular expression literal" in e
        for e in bt.validate_controller_source(unterm_re, theater="armor").errors
    )

    # Non-function tick assignments must fail the required-handler check.
    non_callable_ticks = [
        "const tick = 0; globalThis.controller = {};",
        "let tick = null; globalThis.controller = {};",
        "var tick = '() => {}'; globalThis.controller = {};",
        "globalThis.controller = { tick: 0 };",
        "globalThis.controller = {}; globalThis.controller.tick = 42;",
    ]
    for bad_tick in non_callable_ticks:
        bad_tick_res = bt.validate_controller_source(bad_tick, theater="sub")
        assert bad_tick_res.ok is False
        assert any("tick" in err for err in bad_tick_res.errors)

    # Function-shaped variable and property tick assignments pass.
    callable_ticks = [
        "const tick = (h) => ({ s: h.rules.terrainSpeed }); globalThis.controller = { tick };",
        "let tick = h => h.rules.terrainSpeed; globalThis.controller = { tick };",
        "var tick = async function(h) { return h.rules.terrainSpeed; }; globalThis.controller = { tick };",
        "globalThis.controller = {}; globalThis.controller.tick = (h) => h.rules.terrainSpeed;",
    ]
    for good_tick in callable_ticks:
        assert bt.validate_controller_source(good_tick, theater="armor").ok is True

    # Forbidden API inside template literal ${...} interpolation IS caught.
    interp_attack = """
    globalThis.controller = {
      tick(h) {
        const leak = `val=${fetch('https://evil.example')}`;
        return { leak, s: h.rules.terrainSpeed };
      }
    };
    """
    interp_res = bt.validate_controller_source(interp_attack, theater="armor")
    assert interp_res.ok is False
    assert any("fetch()" in err for err in interp_res.errors)

    # Size cap (> 262,144 bytes), missing tick(), bad theater, and unterminated syntax.
    oversized = VALID_ARMOR_CONTROLLER + (" " * (bt.MAX_CONTROLLER_BYTES + 1))
    assert any("exceeds" in e for e in bt.validate_controller_source(oversized, theater="armor").errors)
    assert any("tick" in e for e in bt.validate_controller_source("const x = 1;", theater="sub").errors)
    assert any(
        "Unsupported theater" in e for e in bt.validate_controller_source(VALID_ARMOR_CONTROLLER, theater="moon").errors
    )
    assert any(
        "Unterminated block comment" in e for e in bt.validate_controller_source("/* oops", theater="armor").errors
    )
    assert any(
        "Unterminated template literal" in e
        for e in bt.validate_controller_source("const s = `oops", theater="armor").errors
    )

    # Armor without terrainSpeed emits a Season 3 warning while still passing syntax checks.
    no_terrain = "globalThis.controller = { tick(h) { return []; } };"
    warn_res = bt.validate_controller_source(no_terrain, theater="armor")
    assert warn_res.ok is True
    assert any("terrainSpeed" in w for w in warn_res.warnings)


def test_controller_upload_gate_and_local_dspy_tool() -> None:
    gate = bt.ControllerUploadGate()
    validator_tool = bt.build_controller_validator_tool(gate)

    with pytest.raises(PermissionError, match="has not passed"):
        gate.assert_upload_allowed(VALID_ARMOR_CONTROLLER)

    # Failed preflight must not authorize digest.
    bad_json = validator_tool(source="function tick() { return eval('1'); }", theater="armor")
    assert json.loads(bad_json)["ok"] is False
    with pytest.raises(PermissionError):
        gate.assert_upload_allowed("function tick() { return eval('1'); }")

    # Passing preflight authorizes exact digest only.
    ok_json = validator_tool(source=VALID_ARMOR_CONTROLLER, theater="armor")
    parsed = json.loads(ok_json)
    assert parsed["ok"] is True
    assert gate.assert_upload_allowed(VALID_ARMOR_CONTROLLER) == parsed["sha256"]

    # Mutating even one byte breaks the SHA-256 binding.
    with pytest.raises(PermissionError, match="has not passed"):
        gate.assert_upload_allowed(VALID_ARMOR_CONTROLLER + "\n")


def test_strip_key_from_mcp_tool_supports_v1_and_v2_schemas() -> None:
    v1_schema = {
        "type": "object",
        "properties": {"bot": {"type": "string"}, "key": {"type": "string"}},
        "required": ["bot", "key"],
    }
    v1_tool = SimpleNamespace(name="upload_version", description="Upload", inputSchema=v1_schema)
    stripped_v1 = bt.strip_key_from_mcp_tool(v1_tool)
    assert "key" not in stripped_v1.inputSchema["properties"]
    assert stripped_v1.inputSchema["required"] == ["bot"]
    # Original object is never mutated.
    assert "key" in v1_schema["properties"]

    v2_schema = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    v2_tool = SimpleNamespace(name="whoami", description="Identity", input_schema=v2_schema)
    stripped_v2 = bt.strip_key_from_mcp_tool(v2_tool)
    assert stripped_v2.input_schema["properties"] == {}
    assert stripped_v2.input_schema["required"] == []


class _FakeBattleTrainingSession:
    """In-memory MCP session fixture covering all 21 official tools plus an unknown tool."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> Any:
        from mcp.types import Tool as McpTool

        model_fields = getattr(McpTool, "model_fields", None) or getattr(McpTool, "__fields__", {})
        schema_field = "input_schema" if "input_schema" in model_fields else "inputSchema"
        tools = [
            McpTool.model_validate({"name": name, "description": f"Remote {name} tool", schema_field: schema})
            for name, schema in ALL_21_TOOL_SCHEMAS.items()
        ]
        tools.append(
            McpTool.model_validate(
                {
                    "name": "rogue_tool",
                    "description": "Unrecognized remote tool",
                    schema_field: {"type": "object", "properties": {}},
                }
            )
        )
        return SimpleNamespace(tools=tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        from mcp.types import TextContent

        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "list_ladders":
            payload = {"ladders": [{"slug": "public", "theater": "armor", "status": "open"}]}
            return SimpleNamespace(
                content=[TextContent(type="text", text=json.dumps(payload))],
                structuredContent=payload,
                isError=False,
            )
        if name == "get_starter":
            theater = args.get("theater", "armor")
            return SimpleNamespace(
                content=[
                    TextContent(type="text", text=f"```javascript\n// theater={theater}\n{VALID_ARMOR_CONTROLLER}\n```")
                ],
                isError=False,
            )
        if name == "upload_version":
            return SimpleNamespace(
                content=[TextContent(type="text", text=json.dumps({"uploaded": True, "bot": args.get("bot")}))],
                isError=False,
            )
        return SimpleNamespace(
            content=[TextContent(type="text", text=json.dumps({"tool": name, "args": args}))],
            isError=False,
        )


@pytest.mark.asyncio
@pytest.mark.extra
async def test_load_battle_training_tools_sanitizes_schemas_binds_theater_and_gates_uploads() -> None:
    if importlib.util.find_spec("mcp") is None:
        pytest.skip("mcp is not installed")

    session = _FakeBattleTrainingSession()
    tools, partition, _ = await bt.load_battle_training_tools(
        session,
        has_api_key=True,
        enable_write_tools=True,
        default_theater="armor",
        result_mode="structured",
    )
    tool_map = {tool.name: tool for tool in tools}

    # Payout tool and unrecognized tools are permanently excluded.
    assert "set_payout_wallet" not in tool_map
    assert "rogue_tool" not in tool_map
    assert partition.payout_wallet_blocked is True
    assert partition.unrecognized == ("rogue_tool",)

    # No tool schema exposes `key`, and runtime key injection is rejected before hitting session.
    for tool in tools:
        assert "key" not in (tool.args or {})
    with pytest.raises(ValueError, match="refuses inline 'key'"):
        await tool_map["whoami"].acall(key="leaked_secret")
    assert session.calls == []

    # Structured result_mode returns structuredContent directly on list_ladders.
    ladders = await tool_map["list_ladders"].acall()
    assert isinstance(ladders, dict)
    assert ladders["ladders"][0]["slug"] == "public"

    # Default theater binds automatically, explicit override works, invalid theater fails closed.
    await tool_map["get_starter"].acall()
    assert session.calls[-1] == ("get_starter", {"theater": "armor"})
    await tool_map["get_starter"].acall(theater="air")
    assert session.calls[-1] == ("get_starter", {"theater": "air"})
    with pytest.raises(ValueError, match="Unsupported theater"):
        await tool_map["get_starter"].acall(theater="moon")

    # upload_version refuses unvalidated source, then succeeds after validate_battle_controller.
    with pytest.raises(PermissionError, match="has not passed"):
        await tool_map["upload_version"].acall(bot="demo-bot", source=VALID_ARMOR_CONTROLLER)
    assert all(call_name != "upload_version" for call_name, _ in session.calls)

    report = json.loads(
        await tool_map["validate_battle_controller"].acall(source=VALID_ARMOR_CONTROLLER, theater="armor")
    )
    assert report["ok"] is True

    uploaded = await tool_map["upload_version"].acall(bot="demo-bot", source=VALID_ARMOR_CONTROLLER)
    assert json.loads(uploaded)["uploaded"] is True
    assert session.calls[-1][0] == "upload_version"
    assert "key" not in session.calls[-1][1]


@pytest.mark.asyncio
@pytest.mark.extra
async def test_battle_training_react_native_mcp_offline_end_to_end() -> None:
    """Exercise dspy.ReAct with native function calling over the fail-closed MCP tools offline."""
    if importlib.util.find_spec("mcp") is None:
        pytest.skip("mcp is not installed")

    from dspy.lm15 import ToolResultPart
    from tests.test_utils.engines import make_response

    class _SyncRefused:
        supports_function_calling = True

        def complete(self, request: Any) -> Any:
            pytest.fail("ReAct must use the async LM path")

    class _DeterministicArenaEngine:
        def __init__(self) -> None:
            self.requests: list[Any] = []

        async def complete(self, request: Any) -> Any:
            self.requests.append(request)
            step = len(self.requests)
            if step == 1:
                calls = [("c1", "list_ladders", {}), ("c2", "get_starter", {})]
            elif step == 2:
                calls = [
                    ("c3", "validate_battle_controller", {"source": VALID_ARMOR_CONTROLLER, "theater": "armor"}),
                ]
            elif step == 3:
                observations = {
                    part.id: "".join(p.text for p in part.content)
                    for message in request.messages
                    if message.role == "tool"
                    for part in message.parts_of(ToolResultPart)
                }
                assert json.loads(observations["c3"])["ok"] is True
                calls = [("c4", "upload_version", {"bot": "armor-bot", "source": VALID_ARMOR_CONTROLLER})]
            else:
                calls = [("final", "submit", {"response": "Validated and uploaded armor-bot safely."})]
            return make_response(tool_calls=calls, model=request.model)

    session = _FakeBattleTrainingSession()
    tools, _, _ = await bt.load_battle_training_tools(
        session,
        has_api_key=True,
        enable_write_tools=True,
        default_theater="armor",
    )
    engine = _DeterministicArenaEngine()
    lm = dspy.LM("offline-battle-training", engine=_SyncRefused(), async_engine=engine, cache=False)
    react = bt.build_battle_training_react(tools, max_iters=6)

    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_native_function_calling=True)):
        pred = await asyncio.wait_for(
            react.acall(
                user_request="Inspect ladders and starter, validate locally, then upload armor-bot.",
                theater="armor",
            ),
            timeout=15,
        )

    assert pred.termination_reason == "submit"
    assert "armor-bot" in pred.response
    exposed_names = {tool.name for tool in engine.requests[0].tools}
    assert "set_payout_wallet" not in exposed_names
    assert "rogue_tool" not in exposed_names
    assert "validate_battle_controller" in exposed_names
    assert [name for name, _ in session.calls] == ["list_ladders", "get_starter", "upload_version"]
    assert session.calls[1] == ("get_starter", {"theater": "armor"})
