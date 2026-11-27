#!/usr/bin/env python3
"""
Localhost-only UTF-8 TCP-to-COM1 serial bridge for asm-llm OS (llm.asm).

Connects to an isolated QEMU / Proxmox VM serial endpoint (TCP or Unix socket),
synchronizes on the bare-metal OS `asm-llm> ` REPL prompt, accepts single-line
UTF-8 requests on a localhost TCP port, forwards them as raw UTF-8 bytes over
COM1, separates `[asm-llm-os]` telemetry lines from the model response, and
returns the model response text to the TCP client.

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import socketserver
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple


PROMPT_SUFFIX = b"\nasm-llm> "
PROMPT_INITIAL = b"asm-llm> "
MAX_OS_LINE_BYTES = 1023  # LINE_BUF_SIZE (1024) minus NUL terminator in os_constants.inc
SAFE_CHUNK_BYTES = 8      # Stay comfortably below 16-byte 16550A UART FIFO
CHUNK_PACING_SEC = 0.002


def is_localhost_address(host: str) -> bool:
    """Return True only if host resolves/refers strictly to a loopback address."""
    if host.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
        return addr.is_loopback
    except ValueError:
        return False


def parse_serial_endpoint(spec: str) -> Tuple[str, Tuple[str, int] | str]:
    """
    Parse serial target specification.

    Accepted forms:
      - tcp:HOST:PORT  (e.g. tcp:127.0.0.1:13501)
      - unix:PATH      (e.g. unix:/var/run/qemu-server/110.serial0)
      - HOST:PORT      (shorthand for tcp)
      - /PATH/TO/SOCK  (shorthand for unix)
    """
    if spec.startswith("unix:"):
        path = spec[len("unix:"):]
        if not path:
            raise ValueError("Empty unix socket path in --serial")
        return ("unix", path)
    if spec.startswith("tcp:"):
        rest = spec[len("tcp:"):]
    elif spec.startswith("/") or spec.startswith("./"):
        return ("unix", spec)
    else:
        rest = spec

    if ":" not in rest:
        raise ValueError(
            f"Invalid --serial endpoint '{spec}'. Use tcp:HOST:PORT or unix:PATH."
        )
    host, port_str = rest.rsplit(":", 1)
    if not host:
        raise ValueError(f"Missing host in --serial endpoint '{spec}'")
    port = int(port_str)
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid port {port} in --serial endpoint '{spec}'")
    return ("tcp", (host, port))


@dataclass
class BridgeReply:
    response_text: str
    metrics: list[str]
    elapsed_ms: float
    echo_exact: bool
    utf8_clean: bool
    raw_output_bytes: int


class SerialSession:
    """Thread-safe COM1 serial session synchronized to the `asm-llm> ` prompt."""

    def __init__(
        self,
        serial_spec: str,
        connect_timeout: float = 15.0,
        boot_timeout: float = 120.0,
        inference_timeout: float = 300.0,
        allow_halt: bool = False,
        verbose: bool = True,
    ) -> None:
        self.kind, self.target = parse_serial_endpoint(serial_spec)
        self.connect_timeout = connect_timeout
        self.boot_timeout = boot_timeout
        self.inference_timeout = inference_timeout
        self.allow_halt = allow_halt
        self.verbose = verbose

        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._rx_buf = bytearray()
        self.boot_banner: str = ""

    def log(self, msg: str) -> None:
        if self.verbose:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", file=sys.stderr, flush=True)

    def connect_and_sync(self) -> None:
        with self._lock:
            self._connect_locked()
            self._sync_prompt_locked()

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._rx_buf.clear()

    def _connect_locked(self) -> None:
        self._close_locked()
        deadline = time.monotonic() + self.connect_timeout
        last_err: Optional[Exception] = None

        while time.monotonic() < deadline:
            sock: Optional[socket.socket] = None
            try:
                if self.kind == "unix":
                    assert isinstance(self.target, str)
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(2.0)
                    sock.connect(self.target)
                else:
                    assert isinstance(self.target, tuple)
                    host, port = self.target
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(2.0)
                    sock.connect((host, port))
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                self._sock = sock
                self.log(f"Connected to serial backend: {self.kind}:{self.target}")
                return
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                time.sleep(0.25)

        raise ConnectionError(
            f"Failed to connect to serial backend {self.kind}:{self.target}: {last_err}"
        )

    def _read_until_prompt_locked(self, timeout: float, probe_if_idle: bool = False) -> bytes:
        assert self._sock is not None
        deadline = time.monotonic() + timeout
        last_rx_time = time.monotonic()
        probed = False

        while True:
            if self._rx_buf.endswith(PROMPT_SUFFIX) or bytes(self._rx_buf) == PROMPT_INITIAL:
                out = bytes(self._rx_buf)
                self._rx_buf.clear()
                return out

            now = time.monotonic()
            if now >= deadline:
                snippet = bytes(self._rx_buf[-256:]).decode("utf-8", errors="replace")
                raise TimeoutError(
                    f"Timed out waiting for 'asm-llm> ' prompt (tail={snippet!r})"
                )

            if (
                probe_if_idle
                and not probed
                and len(self._rx_buf) == 0
                and (now - last_rx_time) >= 3.0
            ):
                # VM may already be sitting silently at `asm-llm> ` before bridge attached.
                self.log("No initial output seen for 3s; probing with empty newline")
                self._sock.sendall(b"\n")
                probed = True

            self._sock.settimeout(min(0.5, max(0.05, deadline - now)))
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout:
                continue

            if not chunk:
                raise ConnectionResetError("Serial backend closed connection unexpectedly")

            self._rx_buf.extend(chunk)
            last_rx_time = time.monotonic()

    def _sync_prompt_locked(self) -> None:
        raw_banner = self._read_until_prompt_locked(
            timeout=self.boot_timeout,
            probe_if_idle=True,
        )
        self.boot_banner = raw_banner.decode("utf-8", errors="replace")
        self.log("OS REPL prompt 'asm-llm> ' ready")

    def _send_line_paced_locked(self, payload: bytes) -> None:
        """Send UTF-8 payload in <=8B chunks to avoid 16550A 16-byte RX FIFO overflow."""
        assert self._sock is not None
        for idx in range(0, len(payload), SAFE_CHUNK_BYTES):
            self._sock.sendall(payload[idx:idx + SAFE_CHUNK_BYTES])
            if idx + SAFE_CHUNK_BYTES < len(payload):
                time.sleep(CHUNK_PACING_SEC)
        time.sleep(CHUNK_PACING_SEC)
        self._sock.sendall(b"\n")

    def query(self, line_text: str) -> BridgeReply:
        cleaned = line_text.rstrip("\r\n")
        if not cleaned.strip():
            raise ValueError("Empty prompt line")
        if "\n" in cleaned or "\r" in cleaned or "\x00" in cleaned:
            raise ValueError("Prompt must be a single line without control newlines")

        # Replace control characters (< 0x20) such as tab with space because OS ignores < 0x20.
        sanitized = "".join(" " if ord(ch) < 0x20 else ch for ch in cleaned)
        if not self.allow_halt and sanitized.strip() in {"/halt", "/quit", "exit"}:
            raise ValueError("Shutdown commands (/halt, /quit, exit) are disabled on TCP bridge")

        payload = sanitized.encode("utf-8")
        if len(payload) > MAX_OS_LINE_BYTES:
            raise ValueError(
                f"UTF-8 prompt too long ({len(payload)} bytes > {MAX_OS_LINE_BYTES} byte OS limit)"
            )

        with self._lock:
            if self._sock is None:
                self._connect_locked()
                self._sync_prompt_locked()

            t0 = time.monotonic()
            try:
                self._send_line_paced_locked(payload)
                raw = self._read_until_prompt_locked(
                    timeout=self.inference_timeout,
                    probe_if_idle=False,
                )
            except (OSError, TimeoutError, ConnectionResetError):
                # Do not silently eat errors; close broken socket so next attempt can resync cleanly.
                self._close_locked()
                raise
            elapsed_ms = (time.monotonic() - t0) * 1000.0

        return self._parse_turn_output(payload, raw, elapsed_ms)

    @staticmethod
    def _parse_turn_output(payload: bytes, raw: bytes, elapsed_ms: float) -> BridgeReply:
        # Remove trailing prompt `asm-llm> ` (and the preceding `\n` from msg_repl_prompt).
        body = raw
        if body.endswith(PROMPT_SUFFIX):
            body = body[:-len(PROMPT_SUFFIX)]
        elif body.endswith(PROMPT_INITIAL):
            body = body[:-len(PROMPT_INITIAL)]

        # Strip echoed input line `payload + b"\n"` produced by console_readline.
        expected_echo = payload + b"\n"
        echo_exact = False
        if body.startswith(expected_echo):
            echo_exact = True
            body = body[len(expected_echo):]
        elif body.startswith(payload + b"\r\n"):
            echo_exact = True
            body = body[len(payload) + 2:]
        else:
            # Fallback: strip first line if echoed slightly differently (e.g., partial CR/LF)
            nl_pos = body.find(b"\n")
            if nl_pos != -1 and payload in body[:nl_pos]:
                body = body[nl_pos + 1:]

        utf8_clean = True
        try:
            decoded = body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            utf8_clean = False
            decoded = body.decode("utf-8", errors="replace")

        decoded = decoded.replace("\r\n", "\n")

        metrics: list[str] = []
        response_lines: list[str] = []
        for ln in decoded.split("\n"):
            if ln.startswith("[asm-llm-os]"):
                metrics.append(ln)
            else:
                response_lines.append(ln)

        # Remove trailing empty line emitted before `[asm-llm-os]` / `msg_repl_prompt`.
        while response_lines and response_lines[-1] == "":
            response_lines.pop()

        response_text = "\n".join(response_lines)
        return BridgeReply(
            response_text=response_text,
            metrics=metrics,
            elapsed_ms=elapsed_ms,
            echo_exact=echo_exact,
            utf8_clean=utf8_clean,
            raw_output_bytes=len(raw),
        )


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(session: SerialSession, output_format: str):
    class BridgeTCPHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            try:
                raw_line = self.rfile.readline(8192)
                if not raw_line:
                    return
                try:
                    line = raw_line.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    self._send_error(f"Invalid UTF-8 input: {exc}")
                    return

                reply = session.query(line)
                session.log(
                    f"query={line.strip()!r} echo_exact={reply.echo_exact} "
                    f"utf8_clean={reply.utf8_clean} elapsed={reply.elapsed_ms:.1f}ms "
                    f"metrics={reply.metrics!r}"
                )

                if output_format == "json":
                    out = json.dumps(
                        {
                            "ok": True,
                            "response": reply.response_text,
                            "metrics": reply.metrics,
                            "elapsed_ms": round(reply.elapsed_ms, 2),
                            "echo_exact": reply.echo_exact,
                            "utf8_clean": reply.utf8_clean,
                        },
                        ensure_ascii=False,
                    ) + "\n"
                else:
                    out = reply.response_text + "\n"

                self.wfile.write(out.encode("utf-8"))
                self.wfile.flush()
            except Exception as exc:
                session.log(f"Request error: {exc}")
                self._send_error(str(exc))

        def _send_error(self, message: str) -> None:
            if output_format == "json":
                payload = json.dumps({"ok": False, "error": message}, ensure_ascii=False) + "\n"
            else:
                payload = f"[bridge-error] {message}\n"
            try:
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass

    return BridgeTCPHandler


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Localhost TCP <-> COM1 UTF-8 serial bridge for asm-llm OS (llm.asm)"
    )
    parser.add_argument(
        "--serial",
        default="tcp:127.0.0.1:13501",
        help=(
            "Serial backend endpoint: tcp:HOST:PORT or unix:PATH "
            "(e.g. tcp:127.0.0.1:13501 or unix:/var/run/qemu-server/110.serial0)"
        ),
    )
    parser.add_argument(
        "--listen-host",
        default="127.0.0.1",
        help="Localhost bind address only (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--listen-port",
        type=int,
        default=18080,
        help="TCP port to listen on localhost (default: 18080)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Response format returned to TCP client: text (default) or json",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=15.0,
        help="Seconds to retry connecting to serial endpoint (default: 15)",
    )
    parser.add_argument(
        "--boot-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for initial 'asm-llm> ' prompt (default: 120)",
    )
    parser.add_argument(
        "--inference-timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for model inference completion (default: 300)",
    )
    parser.add_argument(
        "--allow-halt",
        action="store_true",
        help="Allow /halt, /quit, exit commands from TCP clients (disabled by default)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stderr diagnostic logs",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not is_localhost_address(args.listen_host):
        print(
            f"Refusing to bind non-localhost address {args.listen_host!r}; "
            "only loopback addresses (e.g. 127.0.0.1, ::1, localhost) are allowed.",
            file=sys.stderr,
        )
        return 2

    bind_host = "127.0.0.1" if args.listen_host.lower() == "localhost" else args.listen_host

    session = SerialSession(
        serial_spec=args.serial,
        connect_timeout=args.connect_timeout,
        boot_timeout=args.boot_timeout,
        inference_timeout=args.inference_timeout,
        allow_halt=args.allow_halt,
        verbose=not args.quiet,
    )

    try:
        session.connect_and_sync()
    except Exception as exc:
        print(f"Serial initialization failed: {exc}", file=sys.stderr)
        return 1

    handler_cls = make_handler(session, args.format)
    try:
        with ReusableTCPServer((bind_host, args.listen_port), handler_cls) as server:
            session.log(
                f"Listening on {bind_host}:{args.listen_port} (format={args.format})"
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                session.log("Shutting down on SIGINT")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
