"""Fail-closed Streamable HTTP MCP example for battle.training using DSPy.

Demonstrates how to connect DSPy's ``dspy.Tool.from_mcp_tool`` and ``dspy.ReAct``
to the public Streamable HTTP MCP server at ``https://api.battle.training/mcp``
with defense-in-depth defaults:

- Strict HTTPS endpoint validation (enforcing a trusted-host allowlist by
  default, rejecting control characters, embedded credentials, fragments, empty
  DNS labels, raw IP literals including IPv4-mapped IPv6, and local/internal
  hostnames unless ``allow_insecure_local`` is opted in exclusively for
  loopback test servers) paired with connect-time DNS resolution and public-IP
  pinning so DNS rebinding or private-IP records cannot bypass SSRF checks.
- Hardened ``httpx.AsyncClient`` transport (TLS verification enabled, redirects
  disabled, ``trust_env=False`` by default to avoid ambient ``.netrc`` or proxy
  credential leaks, explicit connect/read/write/pool timeouts, connect-time
  public-IP enforcement, and optional ``Authorization: Bearer`` header from
  ``BATTLE_TRAINING_API_KEY``), preserved across both ``http_client`` and
  ``httpx_client_factory`` MCP transports and failing closed otherwise.
- Fail-closed least-privilege tool partitioning:
  - 12 public read-only tools enabled by default.
  - ``whoami`` enabled only when an API key is configured.
  - 7 non-financial write tools gated behind ``--enable-write-tools``.
  - ``set_payout_wallet`` and any unrecognized remote tools permanently
    excluded and refused.
  - Remote ``key`` parameter stripped from every exposed tool schema and
    blocked at runtime so credentials never enter LLM tool arguments.
  - Optional default ``theater`` binding for theater-scoped tools
    (``controller_api``, ``get_starter``, ``get_rules``).
- Deterministic local JavaScript controller preflight scanner exposed as a
  local ``dspy.Tool`` (``validate_battle_controller``) paired with a
  session-scoped ``ControllerUploadGate`` that blocks ``upload_version`` unless
  the exact SHA-256 digest of ``source`` passed local validation.
- Keyless ``--probe`` mode (with optional ``--validate-starter``) verifying live
  Streamable HTTP connectivity without an LLM API key or arena account.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import ipaddress
import json
import os
import re
import socket
import ssl
from collections.abc import AsyncGenerator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, cast
from urllib.parse import urlparse
from urllib.request import getproxies

import httpcore
import httpx

import dspy

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"api.battle.training"})
DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_SSE_READ_TIMEOUT_SECONDS = 120.0
DEFAULT_INIT_TIMEOUT_SECONDS = 15.0
MAX_CONTROLLER_BYTES = 262_144
VALID_THEATERS: tuple[str, ...] = ("armor", "sub", "air", "space")

PUBLIC_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_started",
        "controller_api",
        "get_starter",
        "get_starter_sub",
        "get_rules",
        "get_bot",
        "get_ladder",
        "list_matches",
        "get_match",
        "list_ladders",
        "get_cup",
        "get_live",
    }
)

AUTH_READ_ONLY_TOOLS: frozenset[str] = frozenset({"whoami"})

WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "create_account",
        "create_bot",
        "set_bot_x",
        "set_operator_x",
        "upload_version",
        "enrol_ladder",
        "scrimmage",
    }
)

BLOCKED_FINANCIAL_TOOLS: frozenset[str] = frozenset({"set_payout_wallet"})

THEATER_SCOPED_TOOLS: frozenset[str] = frozenset({"controller_api", "get_starter", "get_rules"})

LOCAL_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "instance-data",
        "metadata.azure.com",
        "kubernetes.default",
    }
)

FORBIDDEN_HOST_API_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("require()", re.compile(r"\brequire\s*\(")),
    ("dynamic import()", re.compile(r"\bimport\s*\(")),
    ("process access", re.compile(r"\bprocess\s*\.")),
    ("fetch()", re.compile(r"\bfetch\s*\(")),
    ("XMLHttpRequest", re.compile(r"\bXMLHttpRequest\b")),
    ("WebSocket", re.compile(r"\bWebSocket\b")),
    ("eval()", re.compile(r"\beval\s*\(")),
    ("Function constructor", re.compile(r"\b(?:new\s+)?Function\s*\(")),
    ("child_process", re.compile(r"\bchild_process\b")),
    ("Deno host API", re.compile(r"\bDeno\s*\.")),
    ("Bun host API", re.compile(r"\bBun\s*\.")),
)

_FUNCTION_EXPR_RE = (
    r"(?:async\s+)?(?:"
    r"function(?:\s*\*)?(?:\s+[A-Za-z_$][\w$]*)?\s*\("
    r"|\([^)]*\)\s*=>"
    r"|[A-Za-z_$][\w$]*\s*=>"
    r")"
)

TICK_ENTRY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfunction\s*\*?\s*tick\s*\("),
    re.compile(rf"\b(?:const|let|var)\s+tick\s*=\s*{_FUNCTION_EXPR_RE}"),
    re.compile(rf"\.\s*tick\s*=\s*{_FUNCTION_EXPR_RE}"),
    re.compile(r"(?:^|[{,;\s])(?:async\s+)?(?:\*\s*)?tick\s*\([^)]*\)\s*\{"),
    re.compile(rf"(?:^|[{{,;\s])tick\s*:\s*{_FUNCTION_EXPR_RE}"),
)

REGEX_PRECEDING_KEYWORDS: frozenset[str] = frozenset(
    {
        "return",
        "case",
        "throw",
        "in",
        "instanceof",
        "typeof",
        "void",
        "delete",
        "new",
        "do",
        "else",
        "yield",
        "await",
    }
)

BLOCK_PRECEDING_KEYWORDS: frozenset[str] = frozenset({"else", "do", "try", "finally"})

CONTROLLER_EXPORT_PATTERN = re.compile(r"\bglobalThis\s*\.\s*controller\b|\bmodule\s*\.\s*exports\b|\bexport\b")

OCTAL_AMBIGUOUS_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


@dataclass(frozen=True)
class ArenaToolPartition:
    """Classification of discovered remote MCP tools against the allowlist policy."""

    discovered: tuple[str, ...]
    enabled: tuple[str, ...]
    disabled_write: tuple[str, ...]
    disabled_auth: tuple[str, ...]
    blocked_financial: tuple[str, ...]
    unrecognized: tuple[str, ...]

    @property
    def payout_wallet_blocked(self) -> bool:
        """Return True when ``set_payout_wallet`` is excluded from enabled tools."""
        return "set_payout_wallet" not in self.enabled

    def to_dict(self) -> dict[str, Any]:
        """Serialize partition details to a JSON-friendly dictionary."""
        return {
            "discovered_count": len(self.discovered),
            "enabled_count": len(self.enabled),
            "enabled": list(self.enabled),
            "disabled_write": list(self.disabled_write),
            "disabled_auth": list(self.disabled_auth),
            "blocked_financial": list(self.blocked_financial),
            "unrecognized": list(self.unrecognized),
            "payout_wallet_blocked": self.payout_wallet_blocked,
        }


@dataclass(frozen=True)
class ControllerValidationResult:
    """Deterministic preflight validation report for a JavaScript bot controller."""

    ok: bool
    theater: str
    byte_length: int
    sha256: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation result to a JSON-friendly dictionary."""
        return {
            "ok": self.ok,
            "theater": self.theater,
            "byte_length": self.byte_length,
            "sha256": self.sha256,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _is_non_public_ip(host: str) -> bool:
    """Return True if ``host`` parses as a non-public IP literal."""
    base_host = host.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(base_host)
    except ValueError:
        return False

    if isinstance(addr, ipaddress.IPv6Address):
        if "%" in host:
            return True
        if addr.ipv4_mapped is not None:
            return _is_non_public_ip(str(addr.ipv4_mapped))
        if addr.sixtofour is not None and _is_non_public_ip(str(addr.sixtofour)):
            return True
        if addr.teredo is not None and any(_is_non_public_ip(str(part)) for part in addr.teredo):
            return True

    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _is_local_ip_or_name(host: str) -> bool:
    """Return True when ``host`` targets loopback or ``localhost``."""
    if host == "localhost":
        return True
    if "%" in host:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def validate_mcp_url(
    url: str,
    *,
    allow_insecure_local: bool = False,
    allowed_hosts: Iterable[str] | None = DEFAULT_ALLOWED_HOSTS,
) -> str:
    """Validate a Streamable HTTP MCP endpoint URL with fail-closed SSRF checks.

    Args:
        url: Candidate MCP endpoint URL.
        allow_insecure_local: When True, permits ``http://`` or ``https://``
            pointing exclusively to ``localhost``, ``127.0.0.1``, or ``[::1]``
            for local development or offline integration tests.
        allowed_hosts: Optional allowlist of trusted public hostnames. Defaults
            to ``DEFAULT_ALLOWED_HOSTS`` (``{"api.battle.training"}``). Pass an
            explicit host collection to allow another trusted HTTPS server, or
            ``None`` to allow any public DNS hostname while still relying on
            connect-time DNS public-IP enforcement.

    Returns:
        The normalized URL string.

    Raises:
        ValueError: If the URL violates scheme, credential, hostname, allowlist,
            or IP policy.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("MCP URL must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("MCP URL must not contain control characters.")

    normalized = url.strip()
    parsed = urlparse(normalized)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("MCP URL must not embed credentials.")
    if parsed.fragment:
        raise ValueError("MCP URL must not contain a URL fragment.")

    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError("MCP URL must include a hostname.")
    raw_host_lower = raw_host.lower()
    if ".." in raw_host_lower or raw_host_lower.startswith("."):
        raise ValueError("MCP URL hostname contains an empty DNS label.")
    hostname = raw_host_lower.rstrip(".")
    if not hostname:
        raise ValueError("MCP URL must include a hostname.")

    if allow_insecure_local and _is_local_ip_or_name(hostname):
        if parsed.scheme not in ("http", "https"):
            raise ValueError("Local MCP URL must use http or https.")
        return normalized

    if parsed.scheme != "https":
        raise ValueError("MCP URL must use https:// (pass allow_insecure_local=True only for localhost test servers).")

    if OCTAL_AMBIGUOUS_IPV4_RE.match(hostname):
        raise ValueError("MCP URL must use a public DNS hostname, not a raw IP.")

    if _is_non_public_ip(hostname):
        raise ValueError(f"MCP URL host {hostname!r} is a non-public IP address.")

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise ValueError("MCP URL must use a public DNS hostname, not a raw IP.")

    if hostname in LOCAL_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")) or "." not in hostname:
        raise ValueError(f"MCP URL host {hostname!r} is not a public DNS hostname.")

    if allowed_hosts is not None:
        normalized_allowed = frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts if h and h.strip())
        if hostname not in normalized_allowed:
            allowed_display = ", ".join(sorted(normalized_allowed)) or "none"
            raise ValueError(f"MCP URL host {hostname!r} is not in allowed_hosts ({allowed_display}).")

    return normalized


def _resolve_validated_ips(
    host: str,
    port: int,
    *,
    allow_insecure_local: bool = False,
) -> tuple[str, ...]:
    """Resolve ``host`` and verify every IP satisfies the public-only SSRF policy."""
    normalized_host = host.strip().lower().rstrip(".")
    if not normalized_host:
        raise ValueError("MCP URL host must not be empty.")
    allow_loopback = allow_insecure_local and _is_local_ip_or_name(normalized_host)

    # Check raw IP literals directly without issuing a DNS query.
    base_host = normalized_host.split("%", 1)[0]
    try:
        parsed_ip = ipaddress.ip_address(base_host)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        if allow_loopback:
            if not _is_local_ip_or_name(normalized_host):
                raise ValueError(f"Local MCP URL host {host!r} is not a loopback IP address.")
            return (str(parsed_ip),)
        if _is_non_public_ip(normalized_host):
            raise ValueError(f"MCP URL host {host!r} is a non-public IP address.")
        raise ValueError("MCP URL must use a public DNS hostname, not a raw IP.")

    infos = socket.getaddrinfo(normalized_host, port, type=socket.SOCK_STREAM)
    resolved: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_text = str(sockaddr[0])
        if allow_loopback:
            if not _is_local_ip_or_name(ip_text):
                raise ValueError(f"Local MCP URL host {host!r} resolved to non-loopback IP address {ip_text!r}.")
        elif _is_non_public_ip(ip_text):
            raise ValueError(f"MCP URL host {host!r} resolved to non-public IP address {ip_text!r}.")
        if ip_text not in resolved:
            resolved.append(ip_text)

    if not resolved:
        raise ValueError(f"MCP URL host {host!r} did not resolve to any IP address.")
    return tuple(resolved)


class _PublicAddressNetworkBackend(httpcore.AsyncNetworkBackend):
    """``httpcore`` backend that enforces public-only IPs and pins connections to resolved IPs."""

    def __init__(
        self,
        *,
        backend: httpcore.AsyncNetworkBackend,
        allow_insecure_local: bool = False,
    ) -> None:
        self._backend = backend
        self._allow_insecure_local = allow_insecure_local

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        loop = asyncio.get_running_loop()
        deadline = (loop.time() + timeout) if timeout is not None else None

        def _remaining() -> float | None:
            if deadline is None:
                return None
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise httpcore.ConnectTimeout(f"Timed out connecting to {host!r}:{port}.")
            return remaining

        try:
            validated_ips = await asyncio.wait_for(
                asyncio.to_thread(
                    _resolve_validated_ips,
                    host,
                    port,
                    allow_insecure_local=self._allow_insecure_local,
                ),
                timeout=_remaining(),
            )
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout(f"DNS lookup timed out for {host!r}:{port}.") from exc

        last_exc: Exception | None = None
        for resolved_ip in validated_ips:
            remaining = _remaining()
            try:
                return await self._backend.connect_tcp(
                    resolved_ip,
                    port,
                    timeout=remaining,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout, OSError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise ValueError("Unix domain sockets are disabled for Streamable HTTP MCP connections.")

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


class _PublicAddressHTTPTransport(httpx.AsyncHTTPTransport):
    """``httpx`` transport enforcing connect-time DNS validation and IP pinning."""

    def __init__(
        self,
        *,
        allow_insecure_local: bool = False,
        verify: ssl.SSLContext | str | bool = True,
        trust_env: bool = False,
    ) -> None:
        super().__init__(verify=verify, trust_env=trust_env)
        base_backend = getattr(self._pool, "_network_backend", None)
        if base_backend is None:
            raise RuntimeError("Underlying httpcore pool did not initialize a network backend.")
        self._pool._network_backend = _PublicAddressNetworkBackend(
            backend=base_backend,
            allow_insecure_local=allow_insecure_local,
        )


def normalize_theater(theater: str | None) -> str | None:
    """Validate and normalize an optional battle.training theater name."""
    if theater is None:
        return None
    normalized = theater.strip().lower()
    if normalized not in VALID_THEATERS:
        raise ValueError(f"Unsupported theater {theater!r}; expected one of {', '.join(VALID_THEATERS)}.")
    return normalized


def build_auth_headers(api_key: str | None) -> dict[str, str]:
    """Build HTTP headers carrying optional Bearer authentication cleanly."""
    if api_key is None:
        return {}
    token = api_key.strip()
    if not token:
        return {}
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in token):
        raise ValueError("API key must not contain control characters.")
    return {"Authorization": f"Bearer {token}"}


def build_streamable_http_client(
    *,
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    sse_read_timeout_seconds: float = DEFAULT_SSE_READ_TIMEOUT_SECONDS,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
    extra_headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """Build a hardened ``httpx.AsyncClient`` for Streamable HTTP MCP transport.

    Enforces TLS verification, disables HTTP redirects (so Bearer tokens are
    never forwarded across origins), sets explicit timeouts, disables ambient
    environment proxy/``.netrc`` reading by default, and installs a connect-time
    DNS/IP filter rejecting non-public addresses. When ``trust_env=True`` and an
    ambient proxy (``HTTP_PROXY``/``HTTPS_PROXY``/``ALL_PROXY``) is configured,
    proxy routing delegates DNS resolution to the configured proxy while URL
    allowlisting, TLS verification, and redirect blocking remain enforced.
    """
    if timeout_seconds <= 0 or sse_read_timeout_seconds <= 0:
        raise ValueError("Timeouts must be positive numbers.")
    merged_headers = httpx.Headers(extra_headers or {})
    merged_headers.update(build_auth_headers(api_key))
    effective_timeout = (
        timeout
        if timeout is not None
        else httpx.Timeout(
            connect=timeout_seconds,
            read=sse_read_timeout_seconds,
            write=timeout_seconds,
            pool=timeout_seconds,
        )
    )
    use_env_proxy = trust_env and any(k.lower() in ("http", "https", "all") for k in getproxies())
    client_kwargs: dict[str, Any] = {
        "headers": merged_headers,
        "timeout": effective_timeout,
        "verify": True,
        "follow_redirects": False,
        "trust_env": trust_env,
    }
    if not use_env_proxy:
        client_kwargs["transport"] = _PublicAddressHTTPTransport(
            allow_insecure_local=allow_insecure_local,
            verify=True,
            trust_env=trust_env,
        )
    if auth is not None:
        client_kwargs["auth"] = auth
    return httpx.AsyncClient(**client_kwargs)


def _build_hardened_client_factory(
    *,
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    sse_read_timeout_seconds: float = DEFAULT_SSE_READ_TIMEOUT_SECONDS,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
) -> Callable[..., httpx.AsyncClient]:
    """Build an MCP ``httpx_client_factory`` that preserves all hardened settings."""

    def _factory(
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.AsyncClient:
        return build_streamable_http_client(
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            sse_read_timeout_seconds=sse_read_timeout_seconds,
            allow_insecure_local=allow_insecure_local,
            trust_env=trust_env,
            extra_headers=headers,
            timeout=timeout,
            auth=auth,
        )

    return _factory


def classify_arena_tools(
    discovered_names: Iterable[str],
    *,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
) -> ArenaToolPartition:
    """Partition discovered remote tool names under a fail-closed policy.

    - ``PUBLIC_READ_ONLY_TOOLS`` are always enabled.
    - ``AUTH_READ_ONLY_TOOLS`` (``whoami``) require ``has_api_key=True``.
    - ``WRITE_TOOLS`` require ``enable_write_tools=True`` (and ``has_api_key``
      except for ``create_account``).
    - ``BLOCKED_FINANCIAL_TOOLS`` (``set_payout_wallet``) and any unrecognized
      remote tool names are never enabled.
    """
    discovered_sorted = tuple(sorted(set(discovered_names)))
    enabled: list[str] = []
    disabled_write: list[str] = []
    disabled_auth: list[str] = []
    blocked_financial: list[str] = []
    unrecognized: list[str] = []

    for name in discovered_sorted:
        if name in BLOCKED_FINANCIAL_TOOLS:
            blocked_financial.append(name)
        elif name in PUBLIC_READ_ONLY_TOOLS:
            enabled.append(name)
        elif name in AUTH_READ_ONLY_TOOLS:
            if has_api_key:
                enabled.append(name)
            else:
                disabled_auth.append(name)
        elif name in WRITE_TOOLS:
            if enable_write_tools and (has_api_key or name == "create_account"):
                enabled.append(name)
            else:
                disabled_write.append(name)
        else:
            unrecognized.append(name)

    return ArenaToolPartition(
        discovered=discovered_sorted,
        enabled=tuple(enabled),
        disabled_write=tuple(disabled_write),
        disabled_auth=tuple(disabled_auth),
        blocked_financial=tuple(blocked_financial),
        unrecognized=tuple(unrecognized),
    )


def strip_js_comments_and_strings(source: str) -> tuple[str, list[str]]:
    """Strip JS comments, strings, templates, and regex literals while checking syntax.

    Replaces comment bodies, string/template text, and regular-expression
    literals with spaces so downstream checks inspect executable JavaScript
    rather than prose or literal patterns. Expressions inside template literal
    interpolations (``${...}``) remain visible as code, and division operators
    (``/``) stay visible so forbidden calls between slashes cannot be hidden.

    Returns:
        A tuple of ``(code_only_text, syntax_errors)``.
    """
    out: list[str] = []
    errors: list[str] = []
    i = 0
    n = len(source)
    template_brace_depths: list[int] = []
    paren_stack: list[tuple[bool, bool]] = []
    brace_is_block: list[bool] = []
    regex_allowed = True
    brace_can_be_block = True
    last_ident = ""
    after_dot = False

    def consume_template_body(pos: int) -> tuple[int, bool, bool]:
        closed = False
        entered_interp = False
        while pos < n:
            cur = source[pos]
            if cur == "\\":
                pos += 2
                continue
            if cur == "$" and pos + 1 < n and source[pos + 1] == "{":
                out.append(" ")
                template_brace_depths.append(1)
                pos += 2
                closed = True
                entered_interp = True
                break
            if cur == "`":
                pos += 1
                closed = True
                break
            if cur == "\n":
                out.append("\n")
            pos += 1
        return pos, closed, entered_interp

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch in (" ", "\t", "\r", "\n", "\f", "\v"):
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            out.append(" ")
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            if not closed:
                errors.append("Unterminated block comment (/* ... */).")
                break
            continue

        if ch in ("'", '"'):
            quote = ch
            out.append(" ")
            i += 1
            closed = False
            while i < n:
                cur = source[i]
                if cur == "\\":
                    i += 2
                    continue
                if cur == quote:
                    i += 1
                    closed = True
                    break
                if cur == "\n":
                    break
                i += 1
            if not closed:
                errors.append(f"Unterminated string literal ({quote}).")
                break
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == "`":
            out.append(" ")
            i, closed, entered_interp = consume_template_body(i + 1)
            if not closed:
                errors.append("Unterminated template literal (`).")
                break
            regex_allowed = entered_interp
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == "/" and regex_allowed:
            i += 1
            in_char_class = False
            closed = False
            while i < n:
                cur = source[i]
                if cur in ("\n", "\r"):
                    break
                if cur == "\\":
                    if i + 1 >= n or source[i + 1] in ("\n", "\r"):
                        break
                    i += 2
                    continue
                if cur == "[":
                    in_char_class = True
                    i += 1
                    continue
                if cur == "]":
                    in_char_class = False
                    i += 1
                    continue
                if cur == "/" and not in_char_class:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                errors.append("Unterminated regular expression literal (/).")
                break
            while i < n and source[i].isalpha():
                i += 1
            out.append(" ")
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == "{":
            if template_brace_depths:
                template_brace_depths[-1] += 1
            brace_is_block.append(brace_can_be_block)
            out.append(ch)
            i += 1
            regex_allowed = True
            brace_can_be_block = True
            last_ident = ""
            after_dot = False
            continue

        if ch == "}":
            if template_brace_depths and template_brace_depths[-1] == 1:
                template_brace_depths.pop()
                out.append(" ")
                i, closed, entered_interp = consume_template_body(i + 1)
                if not closed:
                    errors.append("Unterminated template literal (`).")
                    break
                regex_allowed = entered_interp
                brace_can_be_block = False
                last_ident = ""
                after_dot = False
                continue
            if template_brace_depths:
                template_brace_depths[-1] -= 1
            was_block = brace_is_block.pop() if brace_is_block else False
            out.append(ch)
            i += 1
            regex_allowed = was_block
            brace_can_be_block = was_block
            last_ident = ""
            after_dot = False
            continue

        if ch.isalpha() or ch in ("_", "$"):
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in ("_", "$")):
                i += 1
            ident = source[start:i]
            out.append(ident)
            if not after_dot and ident in REGEX_PRECEDING_KEYWORDS:
                regex_allowed = True
            else:
                regex_allowed = False
            brace_can_be_block = (not after_dot) and (ident in BLOCK_PRECEDING_KEYWORDS)
            last_ident = "" if after_dot else ident
            after_dot = False
            continue

        if ch.isdigit():
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in (".", "_")):
                if source[i] in ("e", "E") and i + 1 < n and source[i + 1] in ("+", "-"):
                    i += 2
                    continue
                i += 1
            out.append(source[start:i])
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == "=" and nxt == ">":
            out.append("=>")
            i += 2
            regex_allowed = True
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch in ("+", "-") and nxt == ch:
            out.append(ch + nxt)
            i += 2
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == "(":
            is_regex_header = last_ident in ("if", "while", "for", "with")
            is_block_header = is_regex_header or last_ident == "catch"
            paren_stack.append((is_regex_header, is_block_header))
            out.append(ch)
            i += 1
            regex_allowed = True
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == ")":
            is_regex_header, is_block_header = paren_stack.pop() if paren_stack else (False, False)
            regex_allowed = is_regex_header
            out.append(ch)
            i += 1
            brace_can_be_block = is_block_header
            last_ident = ""
            after_dot = False
            continue

        if ch == "]":
            out.append(ch)
            i += 1
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = False
            continue

        if ch == ".":
            out.append(ch)
            i += 1
            regex_allowed = False
            brace_can_be_block = False
            last_ident = ""
            after_dot = True
            continue

        out.append(ch)
        i += 1
        regex_allowed = True
        brace_can_be_block = ch == ";"
        last_ident = ""
        after_dot = False

    if template_brace_depths and not errors:
        errors.append("Unterminated template literal interpolation (${...}).")

    return "".join(out), errors


def validate_controller_source(
    source: str,
    *,
    theater: str = "armor",
) -> ControllerValidationResult:
    """Run deterministic local preflight checks on a battle.training JS controller."""
    normalized_theater = theater.strip().lower()
    encoded = source.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    errors: list[str] = []
    warnings: list[str] = []

    if normalized_theater not in VALID_THEATERS:
        errors.append(f"Unsupported theater {theater!r}; expected one of {', '.join(VALID_THEATERS)}.")

    if not source.strip():
        errors.append("Controller source must not be empty.")
        return ControllerValidationResult(
            ok=False,
            theater=normalized_theater,
            byte_length=len(encoded),
            sha256=digest,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    if len(encoded) > MAX_CONTROLLER_BYTES:
        errors.append(f"Controller size {len(encoded)} bytes exceeds the {MAX_CONTROLLER_BYTES}-byte arena limit.")

    code_only, lex_errors = strip_js_comments_and_strings(source)
    errors.extend(lex_errors)

    if not any(pattern.search(code_only) for pattern in TICK_ENTRY_PATTERNS):
        errors.append("Missing required tick(...) handler definition in controller.")

    for label, pattern in FORBIDDEN_HOST_API_PATTERNS:
        if pattern.search(code_only):
            errors.append(f"Forbidden isolated-VM host API detected: {label}.")

    if not CONTROLLER_EXPORT_PATTERN.search(code_only):
        warnings.append(
            "No globalThis.controller assignment found; battle.training "
            "controllers register hooks on globalThis.controller."
        )

    if normalized_theater == "armor" and "terrainSpeed" not in code_only:
        warnings.append(
            "Season 3 Armor controllers should check h.rules.terrainSpeed "
            "rather than hardcoding impassable terrain classes."
        )

    return ControllerValidationResult(
        ok=len(errors) == 0,
        theater=normalized_theater,
        byte_length=len(encoded),
        sha256=digest,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


@dataclass
class ControllerUploadGate:
    """Session-scoped fail-closed upload gate keyed by validated source SHA-256."""

    approved_digests: set[str] = field(default_factory=set)

    def validate_and_record(
        self,
        source: str,
        theater: str = "armor",
    ) -> ControllerValidationResult:
        """Validate ``source`` and record its SHA-256 digest when preflight passes."""
        result = validate_controller_source(source, theater=theater)
        if result.ok:
            self.approved_digests.add(result.sha256)
        return result

    def assert_upload_allowed(self, source: Any) -> str:
        """Verify ``source`` passed local preflight in the current session.

        Raises:
            PermissionError: If ``source`` is not a non-empty string or its
                SHA-256 digest was not validated in this session.
        """
        if not isinstance(source, str) or not source:
            raise PermissionError("Upload denied: 'source' must be a non-empty JavaScript string.")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest not in self.approved_digests:
            raise PermissionError(
                "Upload denied: controller source SHA-256 "
                f"{digest[:12]}... has not passed validate_battle_controller "
                "in this session."
            )
        return digest


def build_controller_validator_tool(gate: ControllerUploadGate) -> dspy.Tool:
    """Build a local ``dspy.Tool`` for deterministic JS controller preflight."""

    def validate_battle_controller(
        source: str,
        theater: str = "armor",
    ) -> str:
        """Validate JavaScript controller source locally before any upload.

        Args:
            source: Full JavaScript controller source text.
            theater: Arena theater (``armor``, ``sub``, ``air``, or ``space``).

        Returns:
            JSON report containing ``ok``, ``sha256``, ``errors``, and ``warnings``.
        """
        report = gate.validate_and_record(source=source, theater=theater)
        return json.dumps(report.to_dict(), indent=2)

    return dspy.Tool(
        validate_battle_controller,
        name="validate_battle_controller",
        desc=(
            "Run deterministic local preflight checks on a battle.training "
            "JavaScript controller (256 KiB cap, tick() entry point, "
            "forbidden host APIs, Season 3 Armor terrainSpeed check) and "
            "authorize its SHA-256 digest for upload_version in this session."
        ),
    )


def _read_mcp_input_schema(mcp_tool: Any) -> dict[str, Any]:
    """Read an MCP tool's JSON input schema across SDK v1 (camelCase) and v2 (snake_case)."""
    for attr in ("input_schema", "inputSchema"):
        schema = getattr(mcp_tool, attr, None)
        if isinstance(schema, dict):
            return copy.deepcopy(schema)
    return {}


def strip_key_from_mcp_tool(mcp_tool: Any) -> SimpleNamespace:
    """Return a sanitized MCP tool view with any ``key`` credential field removed.

    Credentials must flow through the HTTP ``Authorization: Bearer`` header,
    never through model-visible tool schemas or arguments.
    """
    schema = _read_mcp_input_schema(mcp_tool)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        properties.pop("key", None)
    required = schema.get("required")
    if isinstance(required, list):
        schema["required"] = [item for item in required if item != "key"]

    return SimpleNamespace(
        name=mcp_tool.name,
        description=getattr(mcp_tool, "description", "") or "",
        inputSchema=schema,
        input_schema=schema,
    )


def _wrap_arena_tool(
    base_tool: dspy.Tool,
    *,
    gate: ControllerUploadGate,
    default_theater: str | None = None,
) -> dspy.Tool:
    """Wrap a DSPy MCP tool with fail-closed runtime guardrails."""
    tool_name = base_tool.name or ""
    args_schema = copy.deepcopy(base_tool.args or {})
    arg_types = dict(base_tool.arg_types or {})
    arg_desc = dict(base_tool.arg_desc or {})

    # Defense-in-depth: guarantee `key` never survives in DSPy tool metadata.
    args_schema.pop("key", None)
    arg_types.pop("key", None)
    arg_desc.pop("key", None)

    bind_theater = default_theater is not None and tool_name in THEATER_SCOPED_TOOLS and "theater" in args_schema

    async def guarded_call(**kwargs: Any) -> Any:
        if "key" in kwargs:
            raise ValueError(
                f"Tool {tool_name!r} refuses inline 'key' arguments; "
                "configure BATTLE_TRAINING_API_KEY via Authorization: Bearer."
            )
        call_kwargs = dict(kwargs)
        if bind_theater and not call_kwargs.get("theater"):
            call_kwargs["theater"] = default_theater
        if "theater" in call_kwargs and call_kwargs["theater"] is not None:
            call_kwargs["theater"] = normalize_theater(str(call_kwargs["theater"]))
        if tool_name == "upload_version":
            gate.assert_upload_allowed(call_kwargs.get("source"))
        return await base_tool.acall(**call_kwargs)

    return dspy.Tool(
        func=guarded_call,
        name=tool_name,
        desc=base_tool.desc,
        args=args_schema,
        arg_types=arg_types,
        arg_desc=arg_desc,
    )


async def load_battle_training_tools(
    session: Any,
    *,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
    default_theater: str | None = None,
    result_mode: Literal["text", "structured"] = "text",
    gate: ControllerUploadGate | None = None,
) -> tuple[list[dspy.Tool], ArenaToolPartition, ControllerUploadGate]:
    """Discover, partition, sanitize, and wrap battle.training MCP tools for DSPy.

    Uses ``dspy.Tool.from_mcp_tool`` for every allowlisted remote tool and
    prepends the local ``validate_battle_controller`` preflight tool.
    """
    normalized_theater = normalize_theater(default_theater)
    upload_gate = gate if gate is not None else ControllerUploadGate()

    list_response = await session.list_tools()
    remote_tools = list(getattr(list_response, "tools", ()))
    partition = classify_arena_tools(
        (tool.name for tool in remote_tools),
        has_api_key=has_api_key,
        enable_write_tools=enable_write_tools,
    )
    enabled_set = frozenset(partition.enabled)
    tools_by_name: dict[str, Any] = {tool.name: tool for tool in remote_tools}

    dspy_tools: list[dspy.Tool] = [build_controller_validator_tool(upload_gate)]
    for name in partition.enabled:
        if name not in enabled_set or name in BLOCKED_FINANCIAL_TOOLS:
            continue
        sanitized = strip_key_from_mcp_tool(tools_by_name[name])
        raw_tool = dspy.Tool.from_mcp_tool(session, cast(Any, sanitized), result_mode=result_mode)
        dspy_tools.append(
            _wrap_arena_tool(
                raw_tool,
                gate=upload_gate,
                default_theater=normalized_theater,
            )
        )

    return dspy_tools, partition, upload_gate


@asynccontextmanager
async def open_battle_training_session(
    *,
    mcp_url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    sse_read_timeout_seconds: float = DEFAULT_SSE_READ_TIMEOUT_SECONDS,
    init_timeout_seconds: float = DEFAULT_INIT_TIMEOUT_SECONDS,
    allow_insecure_local: bool = False,
    allowed_hosts: Iterable[str] | None = DEFAULT_ALLOWED_HOSTS,
    trust_env: bool = False,
) -> AsyncGenerator[Any, None]:
    """Open an initialized Streamable HTTP MCP session (compatible with MCP v1 & v2)."""
    if timeout_seconds <= 0 or sse_read_timeout_seconds <= 0 or init_timeout_seconds <= 0:
        raise ValueError("Timeouts must be positive numbers.")
    validated_url = validate_mcp_url(
        mcp_url,
        allow_insecure_local=allow_insecure_local,
        allowed_hosts=allowed_hosts,
    )
    from mcp import ClientSession
    from mcp.client import streamable_http

    transport_fn = getattr(
        streamable_http,
        "streamable_http_client",
        getattr(streamable_http, "streamablehttp_client", None),
    )
    if transport_fn is None:
        raise RuntimeError("Installed 'mcp' package does not expose a Streamable HTTP client.")

    sig = inspect.signature(transport_fn)
    if "http_client" in sig.parameters:
        async with build_streamable_http_client(
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            sse_read_timeout_seconds=sse_read_timeout_seconds,
            allow_insecure_local=allow_insecure_local,
            trust_env=trust_env,
        ) as http_client:
            async with transport_fn(validated_url, http_client=http_client) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await asyncio.wait_for(
                        session.initialize(),
                        timeout=init_timeout_seconds,
                    )
                    yield session
        return

    if "httpx_client_factory" in sig.parameters:
        client_factory = _build_hardened_client_factory(
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            sse_read_timeout_seconds=sse_read_timeout_seconds,
            allow_insecure_local=allow_insecure_local,
            trust_env=trust_env,
        )
        transport_kwargs: dict[str, Any] = {"httpx_client_factory": client_factory}
        if "headers" in sig.parameters:
            transport_kwargs["headers"] = build_auth_headers(api_key) or None
        if "timeout" in sig.parameters:
            transport_kwargs["timeout"] = timeout_seconds
        if "sse_read_timeout" in sig.parameters:
            transport_kwargs["sse_read_timeout"] = sse_read_timeout_seconds
        async with transport_fn(validated_url, **transport_kwargs) as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(
                    session.initialize(),
                    timeout=init_timeout_seconds,
                )
                yield session
        return

    raise RuntimeError(
        "Installed 'mcp' Streamable HTTP client accepts neither 'http_client' nor "
        "'httpx_client_factory'; refusing to open an unhardened connection."
    )


class BattleTrainingTask(dspy.Signature):
    """Inspect battle.training rules, ladders, matches, or starter controllers safely.

    Follow least-privilege arena rules: never request or pass raw API keys in
    tool arguments, and run validate_battle_controller before any upload_version.
    """

    user_request: str = dspy.InputField(desc="Arena research, starter-inspection, or bot-development request.")
    theater: str = dspy.InputField(desc="Default battle.training theater (armor, sub, air, or space).")
    response: str = dspy.OutputField(desc="Concise, grounded summary referencing observed MCP tool outputs.")


def build_battle_training_react(
    tools: Sequence[dspy.Tool],
    *,
    max_iters: int = 8,
) -> dspy.ReAct:
    """Create a ``dspy.ReAct`` program wired to the fail-closed arena tools."""
    return dspy.ReAct(BattleTrainingTask, tools=list(tools), max_iters=max_iters)


def _extract_starter_source(raw_payload: Any) -> str:
    """Extract JavaScript controller text from a ``get_starter`` tool response."""
    if isinstance(raw_payload, dict):
        for key in ("source", "code", "starter", "js"):
            value = raw_payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return json.dumps(raw_payload)
    if isinstance(raw_payload, list):
        text = "\n".join(str(item) for item in raw_payload)
    else:
        text = str(raw_payload)

    fenced = re.search(
        r"```(?:javascript|js)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        body = fenced.group(1)
        assert isinstance(body, str)
        return body.strip()
    return text.strip()


async def run_probe(
    *,
    mcp_url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    theater: str = "armor",
    validate_starter: str | None = None,
    allow_insecure_local: bool = False,
    allowed_hosts: Iterable[str] | None = DEFAULT_ALLOWED_HOSTS,
    trust_env: bool = False,
) -> dict[str, Any]:
    """Run a keyless Streamable HTTP probe against ``battle.training``.

    Lists remote tools, verifies fail-closed partitioning, calls public
    read-only ``get_started`` / ``list_ladders``, and optionally fetches and
    validates an official theater starter locally.
    """
    normalized_theater = normalize_theater(theater) or "armor"
    starter_theater = normalize_theater(validate_starter)

    async with open_battle_training_session(
        mcp_url=mcp_url,
        api_key=api_key,
        allow_insecure_local=allow_insecure_local,
        allowed_hosts=allowed_hosts,
        trust_env=trust_env,
    ) as session:
        tools, partition, gate = await load_battle_training_tools(
            session,
            has_api_key=bool(api_key and api_key.strip()),
            enable_write_tools=enable_write_tools,
            default_theater=normalized_theater,
        )
        tool_map = {tool.name: tool for tool in tools}
        summary: dict[str, Any] = {
            "mcp_url": validate_mcp_url(
                mcp_url,
                allow_insecure_local=allow_insecure_local,
                allowed_hosts=allowed_hosts,
            ),
            "default_theater": normalized_theater,
            "partition": partition.to_dict(),
            "local_tools": ["validate_battle_controller"],
            "key_param_exposed": any("key" in (tool.args or {}) for tool in tools),
        }

        if "get_started" in tool_map:
            started_text = await tool_map["get_started"].acall()
            summary["get_started_preview"] = str(started_text)[:240]

        if "list_ladders" in tool_map:
            ladders_text = await tool_map["list_ladders"].acall()
            summary["list_ladders_preview"] = str(ladders_text)[:240]

        if starter_theater is not None:
            if starter_theater == "sub" and "get_starter_sub" in tool_map:
                raw_starter = await tool_map["get_starter_sub"].acall()
            elif "get_starter" in tool_map:
                raw_starter = await tool_map["get_starter"].acall(theater=starter_theater)
            else:
                raise RuntimeError("No starter tool available on remote MCP server.")
            source = _extract_starter_source(raw_starter)
            validation = gate.validate_and_record(source=source, theater=starter_theater)
            summary["starter_validation"] = validation.to_dict()

        return summary


async def run_agent(
    *,
    prompt: str,
    model: str = DEFAULT_MODEL,
    mcp_url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    enable_write_tools: bool = False,
    theater: str = "armor",
    max_iters: int = 8,
    allow_insecure_local: bool = False,
    allowed_hosts: Iterable[str] | None = DEFAULT_ALLOWED_HOSTS,
    trust_env: bool = False,
) -> dspy.Prediction:
    """Connect to battle.training over Streamable HTTP and run a ``dspy.ReAct`` agent."""
    normalized_theater = normalize_theater(theater) or "armor"
    lm = dspy.LM(model)
    adapter = dspy.ChatAdapter(use_native_function_calling=True)

    async with open_battle_training_session(
        mcp_url=mcp_url,
        api_key=api_key,
        allow_insecure_local=allow_insecure_local,
        allowed_hosts=allowed_hosts,
        trust_env=trust_env,
    ) as session:
        tools, _, _ = await load_battle_training_tools(
            session,
            has_api_key=bool(api_key and api_key.strip()),
            enable_write_tools=enable_write_tools,
            default_theater=normalized_theater,
        )
        agent = build_battle_training_react(tools, max_iters=max_iters)
        with dspy.context(lm=lm, adapter=adapter):
            return await agent.acall(user_request=prompt, theater=normalized_theater)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=("Fail-closed DSPy Streamable HTTP MCP client for battle.training (read-only by default).")
    )
    parser.add_argument(
        "--mcp-url",
        default=os.environ.get("BATTLE_TRAINING_MCP_URL", DEFAULT_MCP_URL),
        help=f"Streamable HTTP MCP endpoint (default: {DEFAULT_MCP_URL}).",
    )
    parser.add_argument(
        "--theater",
        choices=VALID_THEATERS,
        default="armor",
        help="Default battle.training theater for scoped tools (default: armor).",
    )
    parser.add_argument(
        "--enable-write-tools",
        action="store_true",
        help=("Opt into non-financial write tools (set_payout_wallet remains permanently blocked)."),
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run a keyless Streamable HTTP probe without calling an LLM.",
    )
    parser.add_argument(
        "--validate-starter",
        choices=VALID_THEATERS,
        default=None,
        help="With --probe, fetch and locally validate the official theater starter.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DSPY_MODEL", DEFAULT_MODEL),
        help=f"DSPy LM identifier for ReAct mode (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Summarize the current battle.training ladders and inspect the "
            "official starter controller for the selected theater."
        ),
        help="Prompt passed to dspy.ReAct when not running --probe.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=8,
        help="Maximum dspy.ReAct reasoning iterations (default: 8).",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=None,
        help="Trusted HTTPS MCP hostname(s) to allow (repeatable; defaults to api.battle.training).",
    )
    parser.add_argument(
        "--allow-insecure-local",
        action="store_true",
        help="Allow http://localhost or 127.0.0.1 for local MCP testing only.",
    )
    parser.add_argument(
        "--trust-env",
        action="store_true",
        help="Honor ambient HTTP(S)_PROXY / .netrc environment variables (delegating DNS to any configured proxy).",
    )
    return parser


async def _async_main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    api_key = os.environ.get("BATTLE_TRAINING_API_KEY")
    allowed_hosts = tuple(args.allowed_host) if args.allowed_host else DEFAULT_ALLOWED_HOSTS

    if args.probe:
        report = await run_probe(
            mcp_url=args.mcp_url,
            api_key=api_key,
            enable_write_tools=args.enable_write_tools,
            theater=args.theater,
            validate_starter=args.validate_starter,
            allow_insecure_local=args.allow_insecure_local,
            allowed_hosts=allowed_hosts,
            trust_env=args.trust_env,
        )
        print(json.dumps(report, indent=2))
        return 0

    prediction = await run_agent(
        prompt=args.prompt,
        model=args.model,
        mcp_url=args.mcp_url,
        api_key=api_key,
        enable_write_tools=args.enable_write_tools,
        theater=args.theater,
        max_iters=args.max_iters,
        allow_insecure_local=args.allow_insecure_local,
        allowed_hosts=allowed_hosts,
        trust_env=args.trust_env,
    )
    print(prediction.response)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    return asyncio.run(_async_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
