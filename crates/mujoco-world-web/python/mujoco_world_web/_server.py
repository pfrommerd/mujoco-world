"""Local source compilation and transport for the browser viewer."""

from __future__ import annotations

import json
import re
import socket
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

from . import _BINARY_MODELS, _RUNTIME, _check_task_seed, _native, _urdf_bundle, _viewer_resources

_RUNTIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
}
_WORLD_ENDPOINT = "/api/worlds"


class _Server(ThreadingHTTPServer):
    def __init__(self, root: Path, port: int, task_seed: int, address: IPv4Address | IPv6Address, hosts: Sequence[str]):
        names = tuple(_hostname(host) for host in hosts)
        self.repository = _native.SourceRepository(root)
        self.task_seed = task_seed
        viewer = _viewer_resources()
        self.resources = {
            f"/{name}": (_RUNTIME_TYPES[Path(name).suffix], viewer.joinpath(name).read_bytes())
            for name in _RUNTIME
        }
        self.resources["/"] = self.resources["/index.html"]
        self.resources["/world.json"] = (
            "application/json",
            json.dumps({"loadPath": f".{_WORLD_ENDPOINT}", "taskSeed": str(task_seed)}).encode(),
        )
        self.address_family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        super().__init__((str(address), port), _Handler)
        self.named_authorities = {value for name in names for value in (name, _authority(name, self.server_port))}


def _authority(host: str, port: int) -> str:
    if ":" in host:
        host = f"[{host}]"
    return host if port == 80 else f"{host}:{port}"


def _hostname(value: str) -> str:
    host = value.lower()
    domain = host.removesuffix(".")
    label_pattern = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if len(domain) > 253 or any(not re.fullmatch(label_pattern, label) for label in domain.split(".")):
        raise ValueError(f"Invalid --host {value!r}; enter a hostname without a scheme or port")
    return host


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def do_GET(self) -> None:
        self._get(send_body=True)

    def do_HEAD(self) -> None:
        self._get(send_body=False)

    def _get(self, *, send_body: bool) -> None:
        authority = self._request_authority()
        if authority is None:
            self.send_error(403)
            return
        if self.path.startswith(f"{_WORLD_ENDPOINT}/"):
            if (self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")
                    or self.headers.get("Origin") is not None and not self._same_origin(authority)):
                self._error(403, "World downloads must be same-origin")
                return
            encoded = self.path[len(_WORLD_ENDPOINT) + 1:]
            try:
                if (not encoded or len(encoded) > 16384 or any(ch in encoded for ch in "/?#")
                        or re.search(r"%(?![0-9a-fA-F]{2})", encoded)):
                    raise ValueError("Expected one URL-encoded world entry point")
                path = unquote(encoded, errors="strict").strip()
                if not path or "\0" in path:
                    raise ValueError("Invalid world entry point")
                if Path(path).suffix.lower() == ".urdf":
                    root, source = self.server.repository.source_location(path)
                    model, assets = _urdf_bundle(Path(source), root)
                    body = _native.encode_mjb("model.urdf", model, assets)
                else:
                    body = self.server.repository.compile_mjb(path)
            except (OSError, ValueError) as error:
                self._error(400, str(error))
                return
            try:
                self._headers(200, "application/octet-stream", len(body))
                if send_body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        resource = self.server.resources.get(self.path)
        if resource is None:
            self.send_error(404)
            return
        content_type, body = resource
        self._headers(200, content_type, len(body))
        if send_body:
            self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != _WORLD_ENDPOINT:
            self.send_error(404)
            return
        authority = self._request_authority()
        if authority is None or not self._same_origin(authority):
            self._error(
                403, "Open the viewer from the localhost URL, its bound IP address, or a hostname allowed with --host"
            )
            return
        if self.headers.get_content_type() != "application/json":
            self._error(415, "Expected a JSON world path")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 1 <= length <= 16384:
                raise ValueError("Invalid world path request size")
            request = json.loads(self.rfile.read(length))
            path = request.get("path") if isinstance(request, dict) else None
            if not isinstance(path, str) or not path.strip():
                raise ValueError("Enter a world source path or repository alias")
            path = path.strip()
            source = Path(path)
            binary = source.suffix.lower() in _BINARY_MODELS
            if binary:
                entry = source.name
                model, assets, metadata = self.server.repository.read_model_file(path), {}, None
                _native.validate(entry, model, assets, "", self.server.task_seed)
            elif source.suffix.lower() == ".urdf":
                root, resolved = self.server.repository.source_location(path)
                entry = "model.urdf"
                model, assets = _urdf_bundle(Path(resolved), root)
                metadata = None
            else:
                entry = "model.xml"
                xml, assets, metadata = self.server.repository.compile(path)
                model = xml.encode()
        except (OSError, ValueError) as error:
            self._error(400, str(error))
            return

        names = sorted(assets)
        manifest = {
            "assets": names,
            "task": metadata is not None,
            "taskSeed": str(self.server.task_seed),
            "model": entry,
        }
        boundary = uuid4().hex
        sections = [
            _part(boundary, "manifest", "application/json", json.dumps(manifest).encode()),
            _part(boundary, "model", "application/octet-stream" if binary else "application/xml", model, binary=binary),
        ]
        if metadata is not None:
            sections.append(_part(boundary, "task", "application/json", metadata.encode()))
        for index, name in enumerate(names):
            sections.append(_part(boundary, f"asset-{index}", "application/octet-stream", assets[name], binary=True))
        tail = f"--{boundary}--\r\n".encode()
        size = len(tail) + sum(len(header) + len(content) + 2 for header, content in sections)
        try:
            self._headers(200, f"multipart/form-data; boundary={boundary}", size)
            for header, content in sections:
                self.wfile.write(header)
                self.wfile.write(content)
                self.wfile.write(b"\r\n")
            self.wfile.write(tail)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _request_authority(self) -> str | None:
        # Derive the accepted IP from the socket, including on a wildcard bind.
        address = ip_address(self.connection.getsockname()[0])
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        port = self.server.server_port
        host = self.headers.get("Host", "").lower()
        if port == 80:
            host = host.removesuffix(":80")
        if host in self.server.named_authorities:
            return host
        if host == _authority(str(address), port):
            return host
        if address.is_loopback and host == _authority("localhost", port):
            return host
        return None

    def _same_origin(self, authority: str) -> bool:
        origin = self.headers.get("Origin")
        if origin == f"http://{authority.removesuffix(':80')}":
            return True
        return (
            authority in self.server.named_authorities
            and origin == f"https://{authority.removesuffix(':443')}"
        )

    def _headers(self, status: int, content_type: str, size: int) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def _error(self, status: int, message: str) -> None:
        body = json.dumps({"error": message}).encode()
        self._headers(status, "application/json", len(body))
        self.wfile.write(body)


def _part(boundary: str, name: str, content_type: str, data: bytes, *, binary: bool = False) -> tuple[bytes, bytes]:
    filename = '; filename="asset"' if binary else ""
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{name}"{filename}\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    )
    return header.encode(), data


def serve(root: Path, port: int, task_seed: int, *, ip: str = "127.0.0.1", hosts: Sequence[str] = ()) -> None:
    _check_task_seed(task_seed)
    if not 0 <= port <= 65535:
        raise ValueError("Port must be in 0..65535")
    address = ip_address(ip)
    with _Server(root, port, task_seed, address, hosts) as server:
        host = str(address)
        if address.is_unspecified:
            host = "::1" if address.version == 6 else "127.0.0.1"
        print(f"http://{_authority(host, server.server_port)}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
