"""Claim check: does each claim in an answer follow from the sources it cites?

The verify step's first check (graph.check_answer) is mechanical: real source ids, and
backticked identifiers present in the cited text. It cannot see an answer that cites
the right file and then says more than that file shows. That was the main way the agent
lost faithfulness on pandas (56% vs 72% for single-shot RAG), so this second check asks
a model to read the answer next to the text of its cited sources and list each claim
they don't support. The verify node sends that list back to the agent once.

The checker sees only the sources the answer cites, as the agent saw them (seen_text),
so it holds the answer to the agent's own rule: cite a source that supports each claim.
If the checker's reply can't be read, the answer passes (the check fails open).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from reposcout.agent.tools import SourceRegistry
from reposcout.llm import message_text, token_usage
from reposcout.project import localize

CLAIM_PROMPT = """You check whether an answer about the Apache Airflow codebase says more \
than its sources show.

You get numbered sources and an answer that cites them as [S#]. List each claim in the \
answer that the sources it cites do not support: a behavior, cause, call path, condition, \
default or history that the cited text does not state or plainly show.

- Reading code is fine: a claim the cited code plainly does is supported. Guessing past \
it is not: what other functions do, why something was written, what happened before a \
fix, unless a cited source shows it.
- A sentence without a citation that makes a claim about the code is unsupported unless \
a source cited elsewhere in the answer shows it.
- Ignore wording, missing detail, and statements that the sources do not show something.
- Judge only against the sources. Do not use what you know about the codebase.

Reply with JSON only, no other text:
{"unsupported": [{"claim": "<short quote from the answer>", "cited": "<ids, or none>", \
"why": "<what the cited text shows instead, one line>"}]}
Use an empty list if every claim is supported."""

_BRACKET = re.compile(r"\[([^\]\n]{1,80})\]")
_ID = re.compile(r"\bS\d+\b")
_JSON = re.compile(r"\{.*\}", re.S)
MAX_SOURCE_CHARS = 60_000  # cap on cited text sent to the checker, to bound cost


@dataclass
class ClaimCheck:
    issues: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    ms: float = 0.0
    skipped: str = ""  # why the model wasn't asked: "no citations", "unparsed reply", ...


def parse_unsupported(text: str) -> list[dict] | None:
    """The checker's list, or None if the reply isn't the JSON we asked for."""
    m = _JSON.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    items = data.get("unsupported") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    return [i for i in items if isinstance(i, dict) and str(i.get("claim", "")).strip()]


def cited_ids(text: str) -> list[str]:
    """Source ids cited in the text, in order: [S3] and also [S3, S4] or [S3][S4]."""
    return list(dict.fromkeys(i for b in _BRACKET.findall(text) for i in _ID.findall(b)))


def cited_sources(answer: str, registry: SourceRegistry) -> str:
    ids = [s for s in cited_ids(answer) if s in registry.sources]
    parts, used = [], 0
    for sid in ids:
        src = registry.sources[sid]
        text = src.seen_text()[: max(0, MAX_SOURCE_CHARS - used)]
        used += len(text)
        parts.append(f"[{sid}] {src.kind} {src.location}\n```\n{text}\n```")
    return "\n\n".join(parts)


class ClaimChecker:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def check(self, answer: str, registry: SourceRegistry) -> ClaimCheck:
        import time

        sources = cited_sources(answer, registry)
        if not sources:
            # Nothing cited: an abstention, or a failure check_answer already reports.
            return ClaimCheck(skipped="no citations")
        t = time.perf_counter()
        reply = self.llm.invoke([
            SystemMessage(localize(CLAIM_PROMPT)),
            HumanMessage(f"Sources:\n{sources}\n\nAnswer:\n{answer}"),
        ])
        tin, tout = token_usage(reply)
        ms = (time.perf_counter() - t) * 1000
        items = parse_unsupported(message_text(reply))
        if items is None:
            return ClaimCheck(input_tokens=tin, output_tokens=tout, ms=ms, skipped="unparsed reply")
        issues = []
        for i in items:
            claim = " ".join(str(i["claim"]).split())[:200]
            why = " ".join(str(i.get("why", "")).split())[:200]
            cited = str(i.get("cited") or "none")
            issues.append(f'"{claim}" ({cited}): {why}' if why else f'"{claim}" ({cited})')
        return ClaimCheck(issues, tin, tout, ms)
