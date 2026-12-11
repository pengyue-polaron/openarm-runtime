"""Thin OpenArm MCP stdio bridge backed by ``embodied_ops.skills.SkillMcpBridge``."""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from embodied_ops.skills import MCP_PROTOCOL_VERSION, SkillMcpBridge, run_skill_mcp_stdio

from .skill_server import OpenArmSkillService, build_skill_service

__all__ = ["MCP_PROTOCOL_VERSION", "OpenArmMcpServer", "serve_mcp_stdio"]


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
            server_version="1.2.0",
            max_workers=max_workers,
            stdin=stdin,
            stdout=stdout,
        )

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self._bridge.handle_request(request)

    def serve_stdio(self) -> None:
        self._bridge.serve_stdio()

    def close(self) -> None:
        try:
            self._bridge.close()
        finally:
            if self.service is not None:
                self.service.close()


def serve_mcp_stdio(
    *,
    backend: str = "dryrun",
    skill_url: str | None = None,
) -> int:
    if skill_url:
        return run_skill_mcp_stdio(
            default_url=skill_url,
            server_name="openarm-robot-skills",
            server_version="1.2.0",
            argv=["--skill-url", skill_url],
        )
    service = build_skill_service(backend)
    server: OpenArmMcpServer | None = None
    try:
        server = OpenArmMcpServer(service=service)
        server.serve_stdio()
    finally:
        if server is not None:
            server.close()
        elif service is not None:
            service.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenArm MCP stdio bridge")
    parser.add_argument("--backend", default="dryrun", choices=("dryrun", "sim", "real"))
    parser.add_argument("--skill-url", default=None)
    args = parser.parse_args(argv)
    return serve_mcp_stdio(backend=args.backend, skill_url=args.skill_url)


if __name__ == "__main__":
    raise SystemExit(main())
