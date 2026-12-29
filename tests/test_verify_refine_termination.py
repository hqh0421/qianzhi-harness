"""Explicit unsuccessful early termination must not trigger another generation."""

from dataclasses import dataclass, field

import pytest

from qianzhi_harness import VerifyRefineResult, VerifyVerdict, run_verify_refine


async def test_budget_denial_stops_without_another_dispatch():
    calls, checks = [], []
    candidate = {"evidence": ["already-collected"], "missing": ["required"]}
    metadata = {"remaining_budget": 0}

    async def generator(round_idx, feedback):
        calls.append((round_idx, feedback))
        return candidate

    def verifier(value):
        checks.append(value)
        return VerifyVerdict(False, "budget unavailable", metadata, stop_reason="budget_exhausted")

    result = await run_verify_refine(generator=generator, verifier=verifier, max_rounds=5)
    assert result.ok is False and result.termination == "stopped"
    assert result.stop_reason == "budget_exhausted" and result.last_feedback == "budget unavailable"
    assert result.output is candidate and result.rounds == 1
    assert result.metadata == metadata and result.metadata is not metadata
    assert calls == [(1, None)] and checks == [candidate]


async def test_async_verifier_can_stop_after_feedback():
    calls = []

    async def generator(round_idx, feedback):
        calls.append((round_idx, feedback))
        return round_idx

    async def verifier(candidate):
        if candidate == 1:
            return VerifyVerdict(False, "repair")
        return VerifyVerdict(False, "cannot repair", stop_reason="unrecoverable")

    result = await run_verify_refine(generator=generator, verifier=verifier, max_rounds=4)
    assert result.ok is False and result.termination == "stopped"
    assert (result.rounds, result.output, result.last_feedback, result.stop_reason) == (2, 2, "cannot repair", "unrecoverable")
    assert calls == [(1, None), (2, "repair")]


async def test_legacy_success_and_positional_construction():
    calls = []

    async def generator(round_idx, feedback):
        calls.append((round_idx, feedback))
        return round_idx

    def verifier(candidate):
        return VerifyVerdict(candidate == 2, "feedback", {"candidate": candidate})

    result = await run_verify_refine(generator=generator, verifier=verifier, max_rounds=3)
    assert result == VerifyRefineResult(True, 2, 2, "feedback", {"candidate": 2})
    assert result.termination == "verified" and result.stop_reason is None
    assert calls == [(1, None), (2, "feedback")]


async def test_legacy_exhausted_rounds_remains_unsuccessful():
    calls = []

    async def generator(round_idx, feedback):
        calls.append((round_idx, feedback))
        return round_idx

    def verifier(candidate):
        return VerifyVerdict(False, f"repair-{candidate}", {"candidate": candidate})

    result = await run_verify_refine(generator=generator, verifier=verifier, max_rounds=2)
    assert result == VerifyRefineResult(False, 2, 2, "repair-2", {"candidate": 2})
    assert result.termination == "max_rounds" and result.stop_reason is None
    assert calls == [(1, None), (2, "repair-1")]


@pytest.mark.parametrize("reason", ["", "  ", 0, True, []])
def test_invalid_stop_reason_rejected(reason):
    with pytest.raises(ValueError, match="non-empty string"):
        VerifyVerdict(False, stop_reason=reason)


def test_success_cannot_carry_unsuccessful_stop_reason():
    with pytest.raises(ValueError, match="unsuccessful verdict"):
        VerifyVerdict(True, stop_reason="not-verified")


async def test_duck_typed_legacy_verifier_still_supported():
    @dataclass
    class LegacyVerdict:
        ok: bool
        feedback: str
        metadata: dict

    async def generator(round_idx, feedback):
        return round_idx

    result = await run_verify_refine(generator=generator,
                                     verifier=lambda _: LegacyVerdict(True, "ok", {}))
    assert result.ok is True and result.termination == "verified"


async def test_invalid_duck_typed_verdict_rejected_without_extra_generator():
    calls = []

    @dataclass
    class InvalidVerdict:
        ok: bool = True
        feedback: str = "mixed"
        metadata: dict = field(default_factory=dict)
        stop_reason: str = "failure"

    async def generator(round_idx, feedback):
        calls.append(round_idx)
        return round_idx

    with pytest.raises(ValueError, match="stop_reason"):
        await run_verify_refine(generator=generator, verifier=lambda _: InvalidVerdict())
    assert calls == [1]
