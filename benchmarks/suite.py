"""Bug suite loader. Hidden tests are deliberately NOT part of `Bug`: only judge.py calls load_hidden()."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import orchestrator as orch

BUGS_DIR = Path(__file__).resolve().parent / "bugs"
CATEGORY_RE = re.compile(r"\A# category: (.+)\n")


@dataclass(frozen=True)
class Bug:
    id: str
    title: str
    description: str  # for humans and reports only: never goes into a prompt
    test_cmd: str
    true_category: str
    root: Path

    @property
    def repo(self) -> Path:
        return self.root / "repo"


@dataclass(frozen=True)
class MockCandidate:
    name: str
    category: str
    target: str
    content: str
    weight: float

    def hypothesis(self) -> orch.Hypothesis:
        return orch.Hypothesis(id=self.name, category=self.category, title=f"[mock] {self.name}",
                               rationale="Canned candidate (mock LLM).",
                               patches=[orch.FilePatch(path=self.target, content=self.content)])


def load_bug(bug_id: str) -> Bug:
    root = BUGS_DIR / bug_id
    return Bug(root=root, **json.loads((root / "bug.json").read_text(encoding="utf-8")))


def all_bug_ids() -> list[str]:
    return sorted(p.parent.name for p in BUGS_DIR.glob("*/bug.json"))


def load_hidden(bug: Bug) -> dict[str, str]:
    """Ground-truth tests, keyed by upload path. Call only after a strategy has locked its choice."""
    return {"hidden/test_hidden.py": (bug.root / "hidden" / "test_hidden.py").read_text(encoding="utf-8")}


def load_candidates(bug: Bug) -> list[MockCandidate]:
    folder = bug.root / "candidates"
    spec = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
    out = []
    for name, target in spec["targets"].items():
        text = (folder / name).read_text(encoding="utf-8")
        header = CATEGORY_RE.match(text)
        if not header:
            raise ValueError(f"{folder / name}: missing '# category:' header")
        out.append(MockCandidate(name.removesuffix(".py"), header[1].strip(), target, text[header.end():],
                                 float(spec["weights"].get(name, 1))))
    return out


def weighted_choice(rng: random.Random, pool: list[MockCandidate]) -> MockCandidate:
    return rng.choices(pool, weights=[c.weight for c in pool])[0]
