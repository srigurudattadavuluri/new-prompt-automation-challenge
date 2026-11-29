"""Command-line interface for running the prompt automation pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from rich.console import Console

from prompt_automation.chains import run_ecommerce, run_medical, run_quantum
from prompt_automation.chains.base import TaskName
from prompt_automation.config import Settings, load_settings
from prompt_automation.exceptions import (
    ConfigurationError,
    GuardrailViolationError,
    InputValidationError,
    LLMInvocationError,
    OutputParsingError,
    PromptAutomationError,
    ReportWriteError,
)
from prompt_automation.logging_config import configure_logging
from prompt_automation.schemas.common import TaskReport
from prompt_automation.services.report_writer import ReportPaths, write_report

_EXIT_OK = 0
_EXIT_CONFIG_OR_INPUT = 2
_EXIT_LLM_ERROR = 3
_EXIT_OUTPUT_OR_GUARDRAIL = 4
_EXIT_WRITE_OR_GENERAL = 5

_TASK_RUNNERS: dict[TaskName, Callable[[str | None, Settings], TaskReport]] = {
    "ecommerce": lambda text, cfg: run_ecommerce(text, cfg),
    "medical": lambda text, cfg: run_medical(text, cfg),
    "quantum": lambda text, cfg: run_quantum(text, cfg),
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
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
        help="Optional scenario description override (sanitized before use).",
    )
    return parser


def _resolve_task_list(task_arg: str) -> list[TaskName]:
    """Expand ``--task`` selection into ordered canonical task names."""
    if task_arg == "all":
        return ["ecommerce", "medical", "quantum"]
    if task_arg == "ecommerce":
        return ["ecommerce"]
    if task_arg == "medical":
        return ["medical"]
    if task_arg == "quantum":
        return ["quantum"]
    raise InputValidationError(f"Unsupported task name: {task_arg!r}")


def _execute_tasks(
    tasks: list[TaskName],
    user_input: str | None,
    settings: Settings,
    console: Console,
) -> list[ReportPaths]:
    """Run selected tasks and persist JSON + Markdown reports."""
    written: list[ReportPaths] = []
    for task_name in tasks:
        runner = _TASK_RUNNERS[task_name]
        report = runner(user_input, settings)
        paths = write_report(report, settings.outputs_dir)
        written.append(paths)
        console.print(
            f"[green]Completed[/green] {task_name} -> "
            f"{paths.markdown_path.as_posix()} & {paths.json_path.as_posix()}"
        )
    return written


def _map_exit_code(err: PromptAutomationError) -> int:
    """Map custom exceptions to deterministic non-zero CLI exit codes."""
    if isinstance(err, (ConfigurationError, InputValidationError)):
        return _EXIT_CONFIG_OR_INPUT
    if isinstance(err, LLMInvocationError):
        return _EXIT_LLM_ERROR
    if isinstance(err, (OutputParsingError, GuardrailViolationError)):
        return _EXIT_OUTPUT_OR_GUARDRAIL
    if isinstance(err, ReportWriteError):
        return _EXIT_WRITE_OR_GENERAL
    return _EXIT_WRITE_OR_GENERAL


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point handling configuration, execution, and friendly errors."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()
    err_console = Console(stderr=True)
    logger: logging.Logger | None = None

    try:
        settings = load_settings()
        logger = configure_logging(settings.log_level)
        tasks = _resolve_task_list(str(args.task))
        _execute_tasks(tasks, args.user_input, settings, console)
        return _EXIT_OK
    except (
        ConfigurationError,
        InputValidationError,
        LLMInvocationError,
        OutputParsingError,
        GuardrailViolationError,
        ReportWriteError,
        PromptAutomationError,
    ) as err:
        if logger is not None:
            logger.error("CLI execution failed with %s", type(err).__name__)
        err_console.print(f"[red]Error ({type(err).__name__}):[/red] {err}")
        return _map_exit_code(err)
    except KeyboardInterrupt:
        err_console.print("[yellow]Interrupted by user.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
