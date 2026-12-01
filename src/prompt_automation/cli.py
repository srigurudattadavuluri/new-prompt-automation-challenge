"""Command-line interface with async task concurrency, batch mode, and progress feedback."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import traceback
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from prompt_automation import __version__
from prompt_automation.chains import (
    arun_ecommerce,
    arun_ecommerce_batch,
    arun_medical,
    arun_medical_batch,
    arun_quantum,
    arun_quantum_batch,
)
from prompt_automation.chains.base import BatchResult, TaskName
from prompt_automation.config import Settings, load_settings
from prompt_automation.exceptions import (
    ConfigurationError,
    GuardrailViolationError,
    InputValidationError,
    LLMInvocationError,
    OutputParsingError,
    PromptAutomationError,
)
from prompt_automation.logging_config import configure_logging
from prompt_automation.schemas.common import TaskReport
from prompt_automation.services.report_writer import (
    OutputFormat,
    ReportPaths,
    report_exists,
    write_report,
)

_EXIT_OK = 0
_EXIT_UNEXPECTED = 1
_EXIT_CONFIG_OR_INPUT = 2
_EXIT_LLM_ERROR = 3
_EXIT_OUTPUT_OR_GUARDRAIL = 4
_EXIT_WRITE_OR_GENERAL = 5

AsyncTaskRunner = Callable[[str | None, Settings], Awaitable[TaskReport]]
AsyncBatchRunner = Callable[
    [list[str], Settings], Coroutine[Any, Any, BatchResult[Any]]
]

_TASK_RUNNERS: dict[TaskName, AsyncTaskRunner] = {
    "ecommerce": arun_ecommerce,
    "medical": arun_medical,
    "quantum": arun_quantum,
}

_BATCH_RUNNERS: dict[TaskName, AsyncBatchRunner] = {
    "ecommerce": arun_ecommerce_batch,
    "medical": arun_medical_batch,
    "quantum": arun_quantum_batch,
}


@dataclass(frozen=True)
class _TaskOutcome:
    """Outcome summary for a single task execution inside the CLI."""

    task_name: TaskName
    status: str
    paths: ReportPaths | None = None
    error: PromptAutomationError | None = None


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with operational options."""
    parser = argparse.ArgumentParser(
        prog="prompt-automation",
        description="Run structured AI and quantum feasibility evaluation pipelines.",
    )
    parser.add_argument(
        "--task",
        choices=["ecommerce", "medical", "quantum", "all"],
        default="all",
        help="Task pipeline to execute (default: all).",
    )
    parser.add_argument(
        "--input",
        dest="user_input",
        default=None,
        help="Custom scenario text (requires a single --task, not 'all').",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="UTF-8 file with one scenario per line for concurrent batch processing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override target output directory (filenames remain fixed and safe).",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["both", "json", "markdown"],
        default="both",
        help="Report format to write (default: both).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override primary Gemini model ID from Settings.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip tasks whose output report files already exist.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging and detailed diagnostics on unexpected errors.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _resolve_task_list(task_arg: str) -> list[TaskName]:
    """Expand ``--task`` selection into ordered canonical task names."""
    if task_arg == "all":
        return list(_TASK_RUNNERS.keys())
    if task_arg == "ecommerce":
        return ["ecommerce"]
    if task_arg == "medical":
        return ["medical"]
    if task_arg == "quantum":
        return ["quantum"]
    raise InputValidationError(f"Unsupported task name: {task_arg!r}")


def _apply_cli_overrides(
    settings: Settings,
    *,
    output_dir: Path | None,
    model: str | None,
    verbose: bool,
) -> Settings:
    """Apply CLI flags while re-running Settings Pydantic validation."""
    updates: dict[str, Any] = {}
    if output_dir is not None:
        updates["outputs_dir"] = output_dir
    if model is not None:
        updates["model_name"] = model
    if verbose:
        updates["log_level"] = "DEBUG"
    if not updates:
        return settings
    try:
        return Settings.model_validate({**settings.model_dump(), **updates})
    except Exception as err:
        raise ConfigurationError(f"Invalid CLI configuration override: {err}") from err


def _load_batch_lines(input_file: Path) -> list[str]:
    """Read non-empty scenario lines from a UTF-8 file."""
    try:
        content = input_file.read_text(encoding="utf-8")
    except OSError as err:
        raise InputValidationError(
            f"Unable to read input file '{input_file}': {err}"
        ) from err
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        raise InputValidationError(f"Input file '{input_file}' contains no scenarios.")
    return lines


def _map_exit_code(err: PromptAutomationError) -> int:
    """Map custom exceptions to deterministic non-zero CLI exit codes."""
    if isinstance(err, (ConfigurationError, InputValidationError)):
        return _EXIT_CONFIG_OR_INPUT
    if isinstance(err, LLMInvocationError):
        return _EXIT_LLM_ERROR
    if isinstance(err, (OutputParsingError, GuardrailViolationError)):
        return _EXIT_OUTPUT_OR_GUARDRAIL
    return _EXIT_WRITE_OR_GENERAL


async def _run_single_task(
    task_name: TaskName,
    user_input: str | None,
    settings: Settings,
    output_format: OutputFormat,
    skip_existing: bool,
) -> _TaskOutcome:
    """Execute one async task and persist its report, capturing domain errors."""
    if skip_existing and report_exists(
        task_name, settings.outputs_dir, output_format=output_format
    ):
        return _TaskOutcome(task_name=task_name, status="skipped")

    runner = _TASK_RUNNERS[task_name]
    try:
        report = await runner(user_input, settings)
        paths = write_report(report, settings.outputs_dir, output_format=output_format)
        return _TaskOutcome(task_name=task_name, status="ok", paths=paths)
    except PromptAutomationError as err:
        return _TaskOutcome(task_name=task_name, status="failed", error=err)


async def _execute_tasks_async(
    tasks: list[TaskName],
    user_input: str | None,
    settings: Settings,
    output_format: OutputFormat,
    skip_existing: bool,
    console: Console,
) -> list[_TaskOutcome]:
    """Run selected tasks concurrently with a Rich progress spinner."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(
            description=f"Running {', '.join(tasks)} concurrently...",
            total=None,
        )
        coroutines = [
            _run_single_task(
                task_name, user_input, settings, output_format, skip_existing
            )
            for task_name in tasks
        ]
        return list(await asyncio.gather(*coroutines))


def _print_outcomes(
    outcomes: list[_TaskOutcome],
    console: Console,
    err_console: Console,
) -> int:
    """Print summary for succeeded/skipped/failed tasks and return exit code."""
    first_error: PromptAutomationError | None = None
    for outcome in outcomes:
        if outcome.status == "ok" and outcome.paths is not None:
            written = [
                p.as_posix()
                for p in (outcome.paths.markdown_path, outcome.paths.json_path)
                if p is not None
            ]
            console.print(
                f"[green]Completed[/green] {outcome.task_name} -> {' & '.join(written)}"
            )
        elif outcome.status == "skipped":
            console.print(
                f"[cyan]Skipped[/cyan] {outcome.task_name} (outputs already exist)"
            )
        elif outcome.error is not None:
            if first_error is None:
                first_error = outcome.error
            err_console.print(
                f"[red]Error ({outcome.task_name} - "
                f"{type(outcome.error).__name__}):[/red] {outcome.error}"
            )
    return _map_exit_code(first_error) if first_error is not None else _EXIT_OK


def _run_batch_mode(
    task_name: TaskName,
    scenarios: list[str],
    settings: Settings,
    output_format: OutputFormat,
    console: Console,
    err_console: Console,
) -> int:
    """Execute batch scenarios from ``--input-file`` concurrently via ``.abatch()``."""
    runner = _BATCH_RUNNERS[task_name]
    result: BatchResult[Any] = asyncio.run(runner(scenarios, settings))
    for idx, report in enumerate(result.succeeded, start=1):
        paths = write_report(
            report,
            settings.outputs_dir,
            output_format=output_format,
            filename_suffix=f"_batch_{idx}",
        )
        written = [
            p.as_posix()
            for p in (paths.markdown_path, paths.json_path)
            if p is not None
        ]
        console.print(
            f"[green]Completed[/green] {task_name} batch #{idx} -> {' & '.join(written)}"
        )
    for failure in result.failed:
        err_console.print(
            f"[red]Batch item #{failure.index + 1} failed ({failure.error_type}):[/red] "
            f"{failure.message}"
        )
    if result.failed:
        return (
            _EXIT_OUTPUT_OR_GUARDRAIL
            if not result.succeeded
            else _EXIT_WRITE_OR_GENERAL
        )
    return _EXIT_OK


def _validate_cli_inputs(args: argparse.Namespace) -> list[TaskName]:
    """Validate mutually incompatible flags and resolve target task list."""
    tasks = _resolve_task_list(str(args.task))
    if args.user_input is not None and args.input_file is not None:
        raise InputValidationError("Use either --input or --input-file, not both.")
    if (args.user_input is not None or args.input_file is not None) and len(tasks) > 1:
        raise InputValidationError(
            "Custom --input or --input-file requires a single --task "
            "(ecommerce, medical, or quantum)."
        )
    return tasks


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point handling configuration, concurrency, and safe errors."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()
    err_console = Console(stderr=True)
    logger: logging.Logger | None = None

    try:
        tasks = _validate_cli_inputs(args)
        settings = _apply_cli_overrides(
            load_settings(),
            output_dir=args.output_dir,
            model=args.model,
            verbose=bool(args.verbose),
        )
        logger = configure_logging(settings.log_level)

        if args.input_file is not None:
            scenarios = _load_batch_lines(args.input_file)
            return _run_batch_mode(
                tasks[0],
                scenarios,
                settings,
                cast(OutputFormat, args.output_format),
                console,
                err_console,
            )

        outcomes = asyncio.run(
            _execute_tasks_async(
                tasks,
                args.user_input,
                settings,
                cast(OutputFormat, args.output_format),
                bool(args.skip_existing),
                console,
            )
        )
        return _print_outcomes(outcomes, console, err_console)
    except PromptAutomationError as err:
        if logger is not None:
            logger.error("CLI execution failed with %s", type(err).__name__)
        err_console.print(f"[red]Error ({type(err).__name__}):[/red] {err}")
        return _map_exit_code(err)
    except KeyboardInterrupt:
        err_console.print("[yellow]Interrupted by user.[/yellow]")
        return 130
    except Exception as err:
        if logger is not None:
            logger.error("Unexpected error (%s)", type(err).__name__)
        err_console.print(f"[red]Unexpected Error ({type(err).__name__}):[/red] {err}")
        if args.verbose:
            err_console.print(traceback.format_exc())
        return _EXIT_UNEXPECTED


if __name__ == "__main__":
    sys.exit(main())
