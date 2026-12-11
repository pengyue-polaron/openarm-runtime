"""Thin OpenArm MCP stdio bridge backed by ``embodied_ops.skills.SkillMcpBridge``."""

from __future__ import annotations

from typing import Any, TextIO

from embodied_ops.skills import MCP_PROTOCOL_VERSION, SkillMcpBridge

from .skill_server import OpenArmSkillService, build_skill_service

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOLS",
    "OpenArmMcpServer",
    "dispatch_local_tool",
    "handle_mcp_request",
    "serve_mcp_stdio",
]


def _default_mcp_tools() -> list[dict[str, Any]]:
    svc = build_skill_service("dryrun")
    try:
        return svc.build_registry().mcp_tools()
    finally:
        svc.close()


MCP_TOOLS: list[dict[str, Any]] = _default_mcp_tools()


def dispatch_local_tool(
    service: OpenArmSkillService,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch one MCP or canonical skill name against an in-process OpenArmSkillService."""
    return service.build_registry().invoke(tool_name, arguments or {}, caller="mcp").to_dict()


def handle_mcp_request(
    request: dict[str, Any],
    *,
    service: OpenArmSkillService | None = None,
    skill_url: str | None = None,
) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request (compatibility helper)."""
    bridge = SkillMcpBridge(
        registry=service.build_registry() if service is not None else None,
        skill_url=skill_url,
        server_name="openarm-robot-skills",
        server_version="1.1.0",
    )
    try:
        return bridge.handle_request(request)
    finally:
        bridge.close()


class OpenArmMcpServer:
    """Exposes OpenArm's single-source ``SkillRegistry`` as MCP tools over stdio."""

    def __init__(
        self,
        *,
        service: OpenArmSkillService | None = None,
        skill_url: str | None = None,
        max_workers: int = 4,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        if (service is None) == (skill_url is None):
            raise ValueError("Specify either `service` or `skill_url`")
        self.service = service
        self.skill_url = skill_url.rstrip("/") if skill_url else None
        self._bridge = SkillMcpBridge(
            registry=service.build_registry() if service is not None else None,
            skill_url=self.skill_url,
            server_name="openarm-robot-skills",
            server_version="1.1.0",
            max_workers=max_workers,
            stdin=stdin,
            stdout=stdout,
        )

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self._bridge.handle_request(request)

    def serve_stdio(self) -> None:
        self._bridge.serve_stdio()

    def close(self) -> None:
        self._bridge.close()
        if self.service is not None:
            self.service.close()


def serve_mcp_stdio(
    *,
    backend: str = "dryrun",
    skill_url: str | None = None,
) -> int:
    service = None if skill_url else build_skill_service(backend)
    server = OpenArmMcpServer(service=service, skill_url=skill_url)
    try:
        server.serve_stdio()
    finally:
        server.close()
    return 0
