from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class VerificationResult:
    """Validated verdict; evidence IDs refer to observations from this run."""

    status: str
    reason: str
    summary: str
    checks: list[dict] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_completion(cls, text: str) -> VerificationResult:
        try:
            value = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "Return a JSON object, without Markdown fences or surrounding prose"
            ) from exc
        if not isinstance(value, dict):
            raise ValueError("Completion must be a JSON object")  # noqa: TRY004
        status = value.get("status")
        if status not in ("pass", "fail", "inconclusive"):
            raise ValueError("status must be pass, fail, or inconclusive")
        summary = value.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be nonempty text")
        checks = value.get("checks")
        if not isinstance(checks, list):
            raise ValueError("checks must be a list")  # noqa: TRY004
        for check in checks:
            if (
                not isinstance(check, dict)
                or any(
                    not isinstance(check.get(key), str) or not check[key].strip()
                    for key in ("expected", "observed")
                )
                or type(check.get("passed")) is not bool
            ):
                raise ValueError(
                    "Each check needs nonempty expected/observed text and boolean passed"
                )
        evidence_ids = value.get("evidence_ids")
        if not isinstance(evidence_ids, list) or any(
            not isinstance(item, str) or not item for item in evidence_ids
        ):
            raise ValueError("evidence_ids must be a list of observation ID strings")
        if status != "inconclusive":
            if not checks or not evidence_ids:
                raise ValueError("pass/fail requires checks and screenshot evidence_ids")
            if status == "pass" and not all(check["passed"] for check in checks):
                raise ValueError("pass requires every check to pass")
            if status == "fail" and not any(not check["passed"] for check in checks):
                raise ValueError("fail requires at least one failed check")
        return cls(
            status=status,
            reason={
                "pass": "verified",
                "fail": "check_failed",
                "inconclusive": "insufficient_evidence",
            }[status],
            summary=summary,
            checks=[
                {key: check[key] for key in ("expected", "observed", "passed")} for check in checks
            ],
            evidence_ids=list(dict.fromkeys(evidence_ids)),
        )
