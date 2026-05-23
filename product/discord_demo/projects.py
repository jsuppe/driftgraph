"""
Project routing for the multi-tenant Driftgraph Discord bot.

Loads ``projects.yaml`` (next to this file) and exposes:

  * ``ProjectConfig`` — one entry from the yaml, with parsed
    Discord guild + channel allowlists and the Neo4j database name.
  * ``ProjectRegistry`` — the loaded mapping ``name -> ProjectConfig``,
    with a ``lookup(guild_id, channel_id)`` helper that returns the
    project owning a given Discord channel (or None).

The routing key is always ``(guild_id, channel_id)``. A project
matches a message when its guild list contains the message's
``guild_id`` AND either its channel list is non-empty and contains
the message's ``channel_id``, or its channel list is empty (= any
channel in the listed guilds — wildcard).

We enforce at load time that no two projects can match the same
``(guild, channel)`` pair, so routing is deterministic and a
typo can't silently route messages to the wrong graph.

This module is intentionally free of Discord and Neo4j imports so it
can be unit-tested standalone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ProjectConfig:
    name: str
    neo4j_database: str
    guilds: frozenset[int] = field(default_factory=frozenset)
    channels: frozenset[int] = field(default_factory=frozenset)
    repo_manifest: Optional[str] = None
    notes: str = ""
    # GitHub repo for this project, in `owner/name` form. Used by
    # `/decide` to open ADR PRs. None = `/decide` rejects with a
    # "no repo configured" message.
    github_repo: Optional[str] = None
    # Discord usernames (NOT display names) allowed to invoke
    # `/decide` for this project. Empty list = nobody. The check
    # is permissive enough for the prototype — real RBAC is on the
    # GitHub PR review side, not here.
    decide_authors: frozenset[str] = field(default_factory=frozenset)
    # Phase 13 — opt-in flag for the Loom warrants HTTP endpoint.
    # When False, POST /warrants returns 403 even with a valid
    # signature. Default False so a project doesn't accept warrants
    # unless explicitly opted in.
    loom_enabled: bool = False
    # Phase 13.5b — outbound webhook URL the bot fires drift / claim
    # events to so Loom can keep a near-real-time local cache. Empty
    # string = events not fired. HMAC-signed with the same shared
    # secret as inbound (`LOOM_WEBHOOK_SECRET`).
    loom_drift_webhook: str = ""

    def is_routed(self) -> bool:
        """A project is "routed" once at least one guild ID is set.
        Empty channels means wildcard within those guilds."""
        return len(self.guilds) > 0

    def matches(self, guild_id: Optional[int], channel_id: Optional[int]) -> bool:
        if guild_id is None or guild_id not in self.guilds:
            return False
        if not self.channels:
            return True  # wildcard: any channel in the listed guilds
        return channel_id is not None and channel_id in self.channels


class ProjectRegistry:
    def __init__(self, projects: dict[str, ProjectConfig]):
        self._projects = projects

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ProjectRegistry":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        projects: dict[str, ProjectConfig] = {}
        for name, entry in (raw.get("projects") or {}).items():
            entry = entry or {}
            db = entry.get("neo4j_database")
            if not db:
                raise ValueError(
                    f"projects.yaml: project {name!r} missing "
                    f"required 'neo4j_database'"
                )
            guilds = frozenset(int(g) for g in (entry.get("guilds") or []))
            channels = frozenset(int(c) for c in (entry.get("channels") or []))
            authors = frozenset(
                str(a).strip().lower()
                for a in (entry.get("decide_authors") or [])
                if str(a).strip()
            )
            projects[name] = ProjectConfig(
                name=name,
                neo4j_database=db,
                guilds=guilds,
                channels=channels,
                repo_manifest=entry.get("repo_manifest") or None,
                notes=(entry.get("notes") or "").strip(),
                github_repo=entry.get("github_repo") or None,
                decide_authors=authors,
                loom_enabled=bool(entry.get("loom_enabled", False)),
                loom_drift_webhook=(entry.get("loom_drift_webhook")
                                    or "").strip(),
            )
        cls._validate_no_overlap(projects)
        return cls(projects)

    @staticmethod
    def _validate_no_overlap(projects: dict[str, ProjectConfig]) -> None:
        """Refuse to load if two projects would match the same
        (guild, channel) pair. Includes the wildcard-vs-explicit case:
        a project with empty channels in guild G overlaps with any
        other project that lists a channel in G."""
        # Build (guild, channel-or-None) -> project_name index.
        # None represents the wildcard.
        pairs: dict[tuple[int, Optional[int]], str] = {}
        for cfg in projects.values():
            if not cfg.is_routed():
                continue
            for g in cfg.guilds:
                if not cfg.channels:
                    pairs.setdefault((g, None), cfg.name)
                    if pairs[(g, None)] != cfg.name:
                        raise ValueError(
                            f"projects.yaml: guild {g} has wildcard from "
                            f"both {pairs[(g, None)]!r} and {cfg.name!r}"
                        )
                else:
                    for ch in cfg.channels:
                        if (g, ch) in pairs and pairs[(g, ch)] != cfg.name:
                            raise ValueError(
                                f"projects.yaml: (guild={g}, channel={ch}) "
                                f"is claimed by both {pairs[(g, ch)]!r} "
                                f"and {cfg.name!r}"
                            )
                        pairs[(g, ch)] = cfg.name
        # Wildcard-vs-explicit: same guild with a wildcard project AND
        # an explicit-channel project is ambiguous.
        wildcards = {g for (g, ch), name in pairs.items() if ch is None}
        for (g, ch), name in pairs.items():
            if ch is not None and g in wildcards:
                wildcard_name = pairs[(g, None)]
                if wildcard_name != name:
                    raise ValueError(
                        f"projects.yaml: guild {g} is claimed by "
                        f"wildcard project {wildcard_name!r} AND "
                        f"specific-channel project {name!r}"
                    )

    def lookup(
        self, guild_id: Optional[int], channel_id: Optional[int]
    ) -> Optional[ProjectConfig]:
        for cfg in self._projects.values():
            if cfg.matches(guild_id, channel_id):
                return cfg
        return None

    def by_name(self, name: str) -> ProjectConfig:
        return self._projects[name]

    def routed(self) -> list[ProjectConfig]:
        """All projects that have at least one guild assigned."""
        return [p for p in self._projects.values() if p.is_routed()]

    def all(self) -> list[ProjectConfig]:
        return list(self._projects.values())

    def __len__(self) -> int:
        return len(self._projects)


DEFAULT_PROJECTS_YAML = Path(__file__).resolve().parent / "projects.yaml"
