"""Local and HTTP skill client."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from .skill_server import OpenArmSkillService


class SkillClient:
    """Same registered skills for HTTP and local real/sim services. Never retry moves."""

    def __init__(self, service: OpenArmSkillService | None = None, *, url: str | None = None):
        self.registry = service.build_registry() if service else None
        self.url = (url or os.getenv("OPENARM_SKILL_SERVER_URL", "http://127.0.0.1:8780")).rstrip(
            "/"
        )
        self.generation: int | None = None

    def call(self, name: str, **params: Any) -> dict[str, Any]:
        if self.registry is not None:
            result = self.registry.invoke(
                name, params, caller="autonomous", expected_stop_generation=self.generation
            ).to_dict()
        else:
            data = json.dumps(
                {"skill": name, "arguments": params, "expected_stop_generation": self.generation},
                allow_nan=False,
            ).encode()
            req = Request(
                f"{self.url}/api/skills/invoke", data, {"Content-Type": "application/json"}
            )
            try:
                with urlopen(
                    req, timeout=2 if name in ("get_state", "command_sample", "stop") else 60
                ) as response:
                    result = json.load(response)
            except HTTPError as exc:
                if exc.code not in (400, 409):
                    raise
                result = json.load(exc)
                if exc.code == 400:
                    raise RuntimeError(f"{name}: {result.get('detail') or result}") from exc
        if not result.get("ok"):
            raise RuntimeError(f"{name}: {result.get('reason')} {result.get('detail', '')}")
        return result

    def state(self) -> dict[str, Any]:
        st = self.call("get_state")
        if self.generation is None:
            self.generation = st["stop_generation"]
        if st["stop_generation"] != self.generation:
            raise RuntimeError("Stop requested during episode")
        if not st["live"] or st["busy"] or st["clearance"]["collision"]:
            raise RuntimeError("Unavailable, busy or unsafe robot state")
        return st
