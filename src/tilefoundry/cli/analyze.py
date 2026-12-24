"""The `analyze` command: type-check and analyse an authored HIR selection."""

from __future__ import annotations

import signal
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from tilefoundry import analysis, inspection
from tilefoundry.interfaces import valuation

from .source import checked_program

EVIDENCE: Mapping[str, str] = MappingProxyType({
    "compute-cost": "the logical work and traffic of every value: flops by dtype, bytes moved",
    "memory": "where traffic lands and what storage remains live against capacity",
    "roofline": "which of compute or memory limits each value, and the limit in time",
    "performance": "when each value runs, where its buffers fit, and the time that takes",
})


ANALYSES: tuple[str, ...] = tuple(EVIDENCE)
ANALYSIS_TIMEOUT_SECONDS = 300.0


class AnalysisTimeout(BaseException):
    """The wall-clock budget expired during the analyze command.

    While loading the authored source, root selection catches Exception and
    continues past unrelated statements. The timeout must bypass that handler.
    """


@contextmanager
def time_limit(seconds: float):
    """Raise on expiry in the main thread and disarm the timer on exit."""

    def stop(signum, frame) -> None:
        raise AnalysisTimeout(f"analysis too complex, timed out after {seconds:.0f}s")

    previous = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def guidance() -> str:
    """What the command reports, and what it leaves to whoever read it.

    What each analysis reports is not restated here: the flags above already say
    it, off the same table, and a second copy is one more thing that can drift.
    """
    return textwrap.dedent(
        """\
        evidence, not a decision. This reports what a program would cost. It
        searches nothing, rewrites nothing, and picks no optimization: what to do
        about a number is yours.

        Complete inferred types are printed whatever the flags are, and with no flag
        that is the whole answer: analyze type-checks the selection and prints it.
        Each flag above adds one root analysis, and every analysis is asked for by
        name.

        It reads the authored program, so it answers before any implementation of it
        exists -- and its numbers are the floor an implementation is read against,
        not a measurement of one. That is the whole use: without an independent
        bound, the fastest thing you have measured becomes the ceiling you believe
        in, and "already at roofline" is a claim about your own best attempt.
        Reading authored HIR is what it takes as input; making something fast is
        what it is for.

        The selection must be a Module that reaches a declared target, so name it
        from the root down. That Module's resolved Target is the hardware every
        number is measured against, which is why there is no --target.

        family         what --topology changes                 pass it when
        ------------   --------------------------------------  ---------------------
        compute-cost   nothing. Every kind states its total     never
                       and every topology's per-unit share
        memory         nothing for traffic, which states every   the program shards
                       topology; address assignment remains Function-wide
        roofline       nothing. The bound is the machine's     never
                       and is unchanged by program splits
        performance    which topology's capacity the           the program shards
                       plan is issued against

        Two assumptions the reported numbers rest on:
          logical traffic omits loop replication that does not change an access;
            total traffic counts every executed occurrence. Per-unit traffic is
            the selected topology unit's share of that executed total.
          a reported memory peak holds under the order this walk took. Which
            order the program really takes is settled by scheduling, so the peak
            is an observation, not a bound.

        Each family's record, how every field is computed, and what it prints:
          tilefoundry spec analysis 1.2.1    compute-cost
          tilefoundry spec analysis 1.2.2    memory
          tilefoundry spec analysis 1.2.3    roofline
          tilefoundry spec analysis 1.2.4    performance
        """
    )


def run_authored_analysis(
    source: str,
    analyses: tuple[str, ...],
    out_path: str | None,
    *,
    topology: str | None = None,
    as_json: bool = False,
    operands: bool = False,
    dims: Sequence[str] | None = None,
) -> int:
    """Analyse one authored HIR selection and print what was found.

    One public call resolves the requested roots' union closure. Each member
    runs once on one view, and Metadata ownership keeps one family from changing
    another's records.
    """
    with time_limit(ANALYSIS_TIMEOUT_SECONDS):
        program = checked_program(
            source, dims, command="analyze", topology=topology if analyses else None
        )
        checked, root = program.module, program.entry
        if not analyses:
            annotated = "\n".join(
                inspection.as_script(ctx.function, options=inspection.PythonPrintOptions(show_types=True))
                for ctx in valuation.definitions(valuation.Context(checked, root))
            )
            write_report(out_path, annotated)
            return 0

        result = analysis.analyze(
            checked,
            root,
            analysis=analyses,
            topology=topology,
        )
        rendered = inspection.render_analysis(result, operands=operands and not as_json)
        if as_json:
            write_report(
                out_path,
                f"{inspection.render_json({**rendered.data, 'source': rendered.annotated})}\n",
            )
            return 0

        write_report(out_path, f"{inspection.render_text(rendered)}\n\n{rendered.annotated}")
        return 0


def write_report(out_path: str | None, text: str) -> None:
    """Write the report to PATH, or to stdout when no PATH was given."""
    if out_path is None:
        sys.stdout.write(text)
        return
    Path(out_path).write_text(text, encoding="utf-8")


__all__ = [
    "ANALYSES",
    "ANALYSIS_TIMEOUT_SECONDS",
    "AnalysisTimeout",
    "EVIDENCE",
    "guidance",
    "run_authored_analysis",
    "time_limit",
]
