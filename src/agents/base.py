"""Shared agent contract.

Every agent returns a dict compatible with this shape so the orchestrator can
combine them without caring about the underlying model:

    {"agent": str, "file": str, "score": float, "details": dict}
"""

from dataclasses import asdict, dataclass, field


@dataclass
class AgentResult:
    agent: str
    file: str
    score: float
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
