"""
main.py — Policy Lab: Primary Orchestration & CLI Entry Point
=============================================================
End-to-end pipeline that wires together every core module:

    data_generator  →  MicroEngine  →  MacroEngine  →  AnalyticsEngine  →  Visualization

Provides a rich ``argparse`` CLI with granular control over every simulation
parameter, difficulty preset, output paths, and verbosity.

Author : Policy Lab Team
Date   : 2026-03-23
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

# ── Core imports ────────────────────────────────────────────────────
from config import SimulationConfig, CONSTS
from utils import to_rial, format_pct, safe_div
from micro_engine import MicroEngine
from macro_engine import MacroEngine
from analytics import AnalyticsEngine
from visualization import VisualizationEngine
from data_generator import (
    BranchDataSpec,
    MacroScenarioSpec,
    MicroConfigSpec,
    generate_branch_dataframe,
    generate_macro_scenarios,
    generate_simulation_config,
)

# ── Constants ───────────────────────────────────────────────────────

_VERSION: str = "2.0.0"
_DEFAULT_OUTPUT_DIR: str = "output"
_DEFAULT_BRANCH_CSV: str = "branch_data.csv"
_DEFAULT_MACRO_CSV: str = "macro_scenarios.csv"
_DEFAULT_METRICS_JSON: str = "simulation_metrics.json"
_DEFAULT_REPORT_HTML: str = "analytics_report.html"
_BANNER: str = r"""
╔═══════════════════════════════════════════════════════════════╗
║               🏦  POLICY LAB  v{ver}                        ║
║         Incentive-Plan Simulation & Analytics Engine          ║
╚═══════════════════════════════════════════════════════════════╝
""".format(
    ver=_VERSION
)

# ── Logging setup ───────────────────────────────────────────────────


def _configure_logging(verbosity: int, log_file: Optional[str]) -> logging.Logger:
    """Configure root logger and return the main application logger.

    Parameters
    ----------
    verbosity : int
        0 = WARNING, 1 = INFO, 2+ = DEBUG.
    log_file : str | None
        If provided, a ``FileHandler`` is attached in addition to stderr.

    Returns
    -------
    logging.Logger
    """
    level_map = {0: logging.WARNING, 1: logging.INFO}
    level = level_map.get(verbosity, logging.DEBUG)

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)-8s] %(name)-22s │ %(message)s",
        datefmt="%H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # Clear pre-existing handlers to avoid duplicates on re-entry
    root.handlers.clear()

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(level)
    stderr_handler.setFormatter(fmt)
    root.addHandler(stderr_handler)

    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(file_path), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        root.addHandler(fh)

    return logging.getLogger("PolicyLab.main")


# ── CLI argument parser ─────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the full CLI argument parser.

    Returns
    -------
    argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="policy_lab",
        description="Policy Lab — Incentive-Plan Simulation & Analytics Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --difficulty hard --branches 200 -vv\n"
            "  python main.py --duration 24 --seed 123 --output results/\n"
            "  python main.py --skip-macro --no-charts\n"
        ),
    )

    # ── General ──
    general = parser.add_argument_group("General")
    general.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_VERSION}",
    )
    general.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=1,
        dest="verbosity",
        help="Increase verbosity (-v = INFO, -vv = DEBUG).",
    )
    general.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress all output except errors.",
    )
    general.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to a log file (DEBUG level regardless of -v).",
    )
    general.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility (default: 42).",
    )
    general.add_argument(
        "--output",
        "-o",
        type=str,
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {_DEFAULT_OUTPUT_DIR}).",
    )

    # ── Data Generation ──
    datagen = parser.add_argument_group("Data Generation")
    datagen.add_argument(
        "--branches",
        type=int,
        default=120,
        help="Number of synthetic branches to generate (default: 120).",
    )
    datagen.add_argument(
        "--macro-periods",
        type=int,
        default=8,
        help="Number of quarterly macro-economic periods (default: 8).",
    )
    datagen.add_argument(
        "--branch-csv",
        type=str,
        default=None,
        help="Load branch data from an existing CSV instead of generating it.",
    )
    datagen.add_argument(
        "--no-noise",
        action="store_true",
        help="Disable micro-noise in synthetic branch data.",
    )

    # ── Micro Engine ──
    micro = parser.add_argument_group("MicroEngine Parameters")
    micro.add_argument(
        "--duration",
        type=int,
        default=12,
        help="Simulation duration in months (default: 12).",
    )
    micro.add_argument(
        "--difficulty",
        type=str,
        default="medium",
        choices=["easy", "medium", "hard", "extreme"],
        help="Difficulty preset for MicroEngine config (default: medium).",
    )
    micro.add_argument(
        "--initial-balance",
        type=float,
        default=None,
        help="Override initial balance (Rials). If omitted, sampled from preset.",
    )
    micro.add_argument(
        "--ftp-rate",
        type=float,
        default=None,
        help="Override FTP rate (%%). If omitted, sampled from preset.",
    )
    micro.add_argument(
        "--mizan-rate",
        type=float,
        default=None,
        help="Override Mizan (lending) rate (%%). If omitted, sampled from preset.",
    )
    micro.add_argument(
        "--total-target",
        type=float,
        default=None,
        help="Override total deposit target (Rials).",
    )

    # ── Macro Engine ──
    macro = parser.add_argument_group("MacroEngine Parameters")
    macro.add_argument(
        "--skip-macro",
        action="store_true",
        help="Skip the MacroEngine simulation entirely.",
    )
    macro.add_argument(
        "--macro-total-target",
        type=float,
        default=5000e9,
        help="Macro-level total network target (Rials, default: 5000B).",
    )
    macro.add_argument(
        "--macro-mizan-rate",
        type=float,
        default=26.0,
        help="Macro-level Mizan rate (%%, default: 26).",
    )
    macro.add_argument(
        "--macro-ftp-rate",
        type=float,
        default=20.0,
        help="Macro-level FTP rate (%%, default: 20).",
    )

    # ── Analytics & Visualization ──
    output_grp = parser.add_argument_group("Analytics & Visualization")
    output_grp.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation (analytics report only).",
    )
    output_grp.add_argument(
        "--no-report",
        action="store_true",
        help="Skip HTML analytics report generation.",
    )
    output_grp.add_argument(
        "--chart-format",
        type=str,
        default="html",
        choices=["html", "png", "svg"],
        help="Output format for charts (default: html).",
    )

    return parser


# ── Pipeline stages ─────────────────────────────────────────────────


def _stage_generate_data(
    args: argparse.Namespace,
    log: logging.Logger,
    output_dir: Path,
) -> Dict[str, Any]:
    """Stage 1: Generate or load all input datasets.

    Parameters
    ----------
    args : argparse.Namespace
    log : logging.Logger
    output_dir : Path

    Returns
    -------
    dict with keys 'branch_df', 'macro_df', 'sim_config'
    """
    log.info("═" * 60)
    log.info("STAGE 1 — Data Generation")
    log.info("═" * 60)

    # ── Branch data ──
    if args.branch_csv:
        csv_path = Path(args.branch_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Branch CSV not found: {csv_path}")
        branch_df = pd.read_csv(str(csv_path), encoding="utf-8-sig")
        log.info("Loaded branch data from %s (%d rows)", csv_path, len(branch_df))
    else:
        branch_spec = BranchDataSpec(
            n_branches=args.branches,
            seed=args.seed,
            csv_path=str(output_dir / _DEFAULT_BRANCH_CSV),
            include_noise=not args.no_noise,
        )
        branch_df = generate_branch_dataframe(branch_spec)
        log.info(
            "Generated %d synthetic branches (seed=%d, noise=%s)",
            len(branch_df),
            args.seed,
            not args.no_noise,
        )

    # ── Macro scenarios ──
    macro_spec = MacroScenarioSpec(
        n_periods=args.macro_periods,
        seed=args.seed + 57,
        base_ftp=args.macro_ftp_rate,
    )
    macro_df = generate_macro_scenarios(macro_spec)
    macro_csv_path = output_dir / _DEFAULT_MACRO_CSV
    macro_df.to_csv(str(macro_csv_path), index=False, encoding="utf-8-sig")
    log.info("Macro scenarios saved → %s (%d periods)", macro_csv_path, len(macro_df))

    # ── SimulationConfig for MicroEngine ──
    micro_spec = MicroConfigSpec(
        seed=args.seed,
        duration_months=args.duration,
        difficulty=args.difficulty,
    )
    sim_config = generate_simulation_config(micro_spec)

    # Apply CLI overrides if provided
    if args.initial_balance is not None:
        sim_config.initial_balance = args.initial_balance
        log.info("CLI override → initial_balance = %s", to_rial(args.initial_balance))
    if args.ftp_rate is not None:
        sim_config.ftp_rate = args.ftp_rate
        log.info("CLI override → ftp_rate = %.2f%%", args.ftp_rate)
    if args.mizan_rate is not None:
        sim_config.mizan_rate = args.mizan_rate
        log.info("CLI override → mizan_rate = %.2f%%", args.mizan_rate)
    if args.total_target is not None:
        sim_config.total_target = args.total_target
        log.info("CLI override → total_target = %s", to_rial(args.total_target))

    log.info(
        "SimulationConfig ready: duration=%d months (%d weeks), difficulty=%s",
        sim_config.duration_months,
        sim_config.weeks,
        args.difficulty,
    )

    return {
        "branch_df": branch_df,
        "macro_df": macro_df,
        "sim_config": sim_config,
    }


def _stage_micro_simulation(
    sim_config: SimulationConfig,
    log: logging.Logger,
) -> Dict[str, np.ndarray]:
    """Stage 2: Execute the MicroEngine weekly simulation loop.

    Parameters
    ----------
    sim_config : SimulationConfig
    log : logging.Logger

    Returns
    -------
    dict — MicroEngine result arrays (eva, portfolio_cof, lsi, burnout, …)
    """
    log.info("═" * 60)
    log.info("STAGE 2 — MicroEngine Simulation")
    log.info("═" * 60)

    engine = MicroEngine(sim_config)
    log.info("MicroEngine initialized (weeks=%d)", sim_config.weeks)

    t0 = time.perf_counter()
    micro_result = engine.run()
    elapsed = time.perf_counter() - t0

    # ── Quick sanity summary ──
    total_eva = float(np.sum(micro_result["eva"]))
    avg_cof = float(np.mean(micro_result["portfolio_cof"]))
    max_burnout = float(np.max(micro_result["burnout"]))
    max_lsi = float(np.max(micro_result["lsi"]))
    total_payout = float(
        np.sum(micro_result["payout_cash"])
        + np.sum(micro_result["payout_escrow_released"])
    )

    final_motivation_arr = micro_result.get("motivation")
    if final_motivation_arr is not None and len(final_motivation_arr) > 0:
        final_motivation = float(final_motivation_arr[-1])
    else:
        final_motivation = 0.0

    log.info("MicroEngine completed in %.3f s", elapsed)
    log.info("  ├─ Total EVA        : %s", to_rial(total_eva))
    log.info("  ├─ Avg CoF          : %.2f%%", avg_cof)
    log.info("  ├─ Max LSI          : %.4f", max_lsi)
    log.info("  ├─ Max Burnout      : %.4f", max_burnout)
    log.info("  ├─ Final Motivation : %.2f", final_motivation)
    log.info("  └─ Total Payout     : %s", to_rial(total_payout))

    return micro_result


def _stage_macro_simulation(
    branch_df: pd.DataFrame,
    args: argparse.Namespace,
    log: logging.Logger,
) -> Optional[pd.DataFrame]:
    """Stage 3: Execute the MacroEngine agent-based branch-network simulation.

    Parameters
    ----------
    branch_df : pd.DataFrame
    args : argparse.Namespace
    log : logging.Logger

    Returns
    -------
    pd.DataFrame | None — Enriched branch DataFrame, or None if skipped.
    """
    log.info("═" * 60)
    log.info("STAGE 3 — MacroEngine Simulation")
    log.info("═" * 60)

    if args.skip_macro:
        log.warning("MacroEngine skipped by user (--skip-macro)")
        return None

    engine = MacroEngine(branch_df)
    log.info("MacroEngine initialized (%d branches)", len(branch_df))

    params: Dict[str, Any] = {
        "total_target": args.macro_total_target,
        "mizan_rate": args.macro_mizan_rate,
        "ftp_rate": args.macro_ftp_rate,
    }

    t0 = time.perf_counter()
    macro_result = engine.run(params)
    elapsed = time.perf_counter() - t0

    if isinstance(macro_result, pd.DataFrame):
        result_df = macro_result
    elif isinstance(macro_result, dict) and "df" in macro_result:
        result_df = macro_result["df"]
    elif isinstance(macro_result, dict) and "result_df" in macro_result:
        result_df = macro_result["result_df"]
    else:
        result_df = macro_result

    log.info("MacroEngine completed in %.3f s", elapsed)

    if isinstance(result_df, pd.DataFrame):
        n_branches = len(result_df)
        log.info("  ├─ Branches processed: %d", n_branches)

        if "Net_EVA" in result_df.columns:
            total_net_eva = result_df["Net_EVA"].sum()
            log.info("  ├─ Network Net EVA   : %s", to_rial(total_net_eva))

        if "Final_Actual_Reward" in result_df.columns:
            total_reward = result_df["Final_Actual_Reward"].sum()
            log.info("  ├─ Network Rewards   : %s", to_rial(total_reward))

        if "Total_Achieved" in result_df.columns:
            total_achieved = result_df["Total_Achieved"].sum()
            log.info("  └─ Network Achieved  : %s", to_rial(total_achieved))
    else:
        log.info("  └─ MacroEngine returned type: %s", type(result_df).__name__)

    return result_df


def _stage_analytics(
    micro_result: Dict[str, np.ndarray],
    sim_config: SimulationConfig,
    macro_result: Optional[pd.DataFrame],
    log: logging.Logger,
    output_dir: Path,
    skip_report: bool,
) -> Dict[str, Any]:
    """Stage 4: Run AnalyticsEngine to produce metrics and reports.

    Parameters
    ----------
    micro_result : dict
    sim_config : SimulationConfig
    macro_result : pd.DataFrame | None
    log : logging.Logger
    output_dir : Path
    skip_report : bool

    Returns
    -------
    dict — Consolidated metrics dictionary.
    """
    log.info("═" * 60)
    log.info("STAGE 4 — Analytics & Reporting")
    log.info("═" * 60)

    analytics = AnalyticsEngine()

    # ── Micro-level metrics ──
    micro_metrics = analytics.analyze_micro(micro_result, sim_config)
    log.info("Micro-level analytics computed:")
    for key, val in micro_metrics.items():
        if isinstance(val, float) and abs(val) > 1e6:
            log.info("  ├─ %-20s : %s", key, to_rial(val))
        elif isinstance(val, float):
            log.info("  ├─ %-20s : %.4f", key, val)
        else:
            log.info("  ├─ %-20s : %s", key, val)

    # ── Macro-level metrics ──
    macro_metrics: Dict[str, Any] = {}
    if macro_result is not None and isinstance(macro_result, pd.DataFrame):
        if hasattr(analytics, "analyze_macro"):
            macro_metrics = analytics.analyze_macro(macro_result)
            log.info("Macro-level analytics computed:")
            for key, val in macro_metrics.items():
                if isinstance(val, float) and abs(val) > 1e6:
                    log.info("  ├─ %-20s : %s", key, to_rial(val))
                elif isinstance(val, float):
                    log.info("  ├─ %-20s : %.4f", key, val)
                else:
                    log.info("  ├─ %-20s : %s", key, val)
        else:
            log.info("AnalyticsEngine.analyze_macro not available; skipping macro analytics.")

    # ── Consolidate ──
    consolidated: Dict[str, Any] = {
        "micro": micro_metrics,
        "macro": macro_metrics,
        "timestamp": datetime.now().isoformat(),
        "version": _VERSION,
    }

    # ── Persist metrics JSON ──
    metrics_path = output_dir / _DEFAULT_METRICS_JSON
    with open(str(metrics_path), "w", encoding="utf-8") as fh:
        json.dump(
            consolidated,
            fh,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    log.info("Metrics saved → %s", metrics_path)

    # ── HTML Report ──
    if not skip_report and hasattr(analytics, "generate_report"):
        report_path = output_dir / _DEFAULT_REPORT_HTML
        try:
            analytics.generate_report(
                micro_metrics=micro_metrics,
                macro_metrics=macro_metrics,
                output_path=str(report_path),
            )
            log.info("HTML report saved → %s", report_path)
        except TypeError:
            try:
                analytics.generate_report(consolidated, str(report_path))
                log.info("HTML report saved → %s", report_path)
            except Exception as exc:
                log.warning("Could not generate HTML report: %s", exc)
    elif skip_report:
        log.info("HTML report generation skipped (--no-report)")

    return consolidated


def _stage_visualization(
    micro_result: Dict[str, np.ndarray],
    sim_config: SimulationConfig,
    macro_result: Optional[pd.DataFrame],
    log: logging.Logger,
    output_dir: Path,
    chart_format: str,
) -> None:
    """Stage 5: Render analytical charts & dashboards.

    Parameters
    ----------
    micro_result : dict
    sim_config : SimulationConfig
    macro_result : pd.DataFrame | None
    log : logging.Logger
    output_dir : Path
    chart_format : str
    """
    log.info("═" * 60)
    log.info("STAGE 5 — Visualization")
    log.info("═" * 60)

    viz = VisualizationEngine()
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # ── Micro charts ──
    log.info("Rendering MicroEngine charts …")
    try:
        if hasattr(viz, "plot_micro_dashboard"):
            viz.plot_micro_dashboard(
                micro_result,
                sim_config,
                output_dir=str(charts_dir),
            )
            log.info("  ✔ Micro dashboard saved → %s/", charts_dir)
        else:
            _render_micro_individual_charts(viz, micro_result, sim_config, charts_dir, log)
    except Exception as exc:
        log.error("Micro visualization failed: %s", exc)
        log.debug(traceback.format_exc())

    # ── Macro charts ──
    if macro_result is not None and isinstance(macro_result, pd.DataFrame):
        log.info("Rendering MacroEngine charts …")
        try:
            if hasattr(viz, "plot_macro_dashboard"):
                viz.plot_macro_dashboard(
                    macro_result,
                    output_dir=str(charts_dir),
                )
                log.info("  ✔ Macro dashboard saved → %s/", charts_dir)
            elif hasattr(viz, "plot_branch_scatter"):
                viz.plot_branch_scatter(macro_result, output_dir=str(charts_dir))
                log.info("  ✔ Branch scatter plot saved")
        except Exception as exc:
            log.error("Macro visualization failed: %s", exc)
            log.debug(traceback.format_exc())
    else:
        log.info("Macro charts skipped (no macro result available)")

    log.info("Visualization stage complete")


def _render_micro_individual_charts(
    viz: VisualizationEngine,
    micro_result: Dict[str, np.ndarray],
    sim_config: SimulationConfig,
    charts_dir: Path,
    log: logging.Logger,
) -> None:
    """Fallback: render individual micro charts via per-series methods.

    Parameters
    ----------
    viz : VisualizationEngine
    micro_result : dict
    sim_config : SimulationConfig
    charts_dir : Path
    log : logging.Logger
    """
    chart_methods = [
        ("plot_eva_series", {"series": micro_result.get("eva")}, "eva_series"),
        ("plot_cof_series", {"series": micro_result.get("portfolio_cof")}, "cof_series"),
        ("plot_lsi_series", {"series": micro_result.get("lsi")}, "lsi_series"),
        ("plot_burnout_series", {"series": micro_result.get("burnout")}, "burnout_series"),
        ("plot_motivation_series", {"series": micro_result.get("motivation")}, "motivation_series"),
        ("plot_volume_series", {"series": micro_result.get("total_vol")}, "volume_series"),
        ("plot_payout_series", {
            "cash": micro_result.get("payout_cash"),
            "escrow": micro_result.get("payout_escrow_released"),
        }, "payout_series"),
    ]

    for method_name, kwargs, label in chart_methods:
        if hasattr(viz, method_name):
            try:
                method = getattr(viz, method_name)
                method(**kwargs, output_path=str(charts_dir / f"{label}.html"))
                log.info("  ✔ %s", label)
            except Exception as exc:
                log.warning("  ✘ %s failed: %s", label, exc)
        else:
            log.debug("  ⊘ %s not available on VisualizationEngine", method_name)


# ── Summary printer ─────────────────────────────────────────────────


def _print_final_summary(
    metrics: Dict[str, Any],
    elapsed_total: float,
    output_dir: Path,
    log: logging.Logger,
) -> None:
    """Print a concise execution summary to the logger.

    Parameters
    ----------
    metrics : dict
    elapsed_total : float
    output_dir : Path
    log : logging.Logger
    """
    log.info("")
    log.info("╔═══════════════════════════════════════════════════════╗")
    log.info("║            EXECUTION SUMMARY                        ║")
    log.info("╠═══════════════════════════════════════════════════════╣")

    micro = metrics.get("micro", {})
    if micro:
        log.info("║  [MICRO]                                            ║")
        log.info(
            "║    Total EVA         : %-30s  ║",
            to_rial(micro.get("total_eva", 0)),
        )
        log.info(
            "║    Avg Weekly EVA    : %-30s  ║",
            to_rial(micro.get("avg_weekly_eva", 0)),
        )
        log.info(
            "║    Net Growth %%      : %-30s  ║",
            format_pct(micro.get("growth_pct", 0)),
        )
        log.info(
            "║    Avg CoF           : %-30s  ║",
            format_pct(micro.get("avg_cof", 0)),
        )
        log.info(
            "║    LSI Violations    : %-30s  ║",
            micro.get("lsi_violations", "N/A"),
        )
        log.info(
            "║    Total Payout      : %-30s  ║",
            to_rial(micro.get("total_payout", 0)),
        )

    macro = metrics.get("macro", {})
    if macro:
        log.info("║  [MACRO]                                            ║")
        for k, v in list(macro.items())[:6]:
            if isinstance(v, float) and abs(v) > 1e6:
                log.info("║    %-18s : %-28s  ║", k, to_rial(v))
            elif isinstance(v, float):
                log.info("║    %-18s : %-28.4f  ║", k, v)
            else:
                log.info("║    %-18s : %-28s  ║", k, v)

    log.info("╠═══════════════════════════════════════════════════════╣")
    log.info("║  Total elapsed       : %.2f seconds", elapsed_total)
    log.info("║  Output directory    : %s", output_dir.resolve())
    log.info("╚═══════════════════════════════════════════════════════╝")


# ── Main pipeline ───────────────────────────────────────────────────


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the full Policy Lab pipeline.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    int
        Exit code (0 = success, 1 = failure).
    """
    verbosity = 0 if args.quiet else args.verbosity
    log = _configure_logging(verbosity, args.log_file)

    log.info(_BANNER)
    log.info("Pipeline started at %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", output_dir.resolve())

    t_total_start = time.perf_counter()

    try:
        # ── Stage 1: Data generation ──
        data = _stage_generate_data(args, log, output_dir)
        branch_df: pd.DataFrame = data["branch_df"]
        macro_df: pd.DataFrame = data["macro_df"]
        sim_config: SimulationConfig = data["sim_config"]

        # ── Stage 2: MicroEngine ──
        micro_result = _stage_micro_simulation(sim_config, log)

        # ── Stage 3: MacroEngine ──
        macro_result = _stage_macro_simulation(branch_df, args, log)

        # ── Stage 4: Analytics ──
        metrics = _stage_analytics(
            micro_result=micro_result,
            sim_config=sim_config,
            macro_result=macro_result,
            log=log,
            output_dir=output_dir,
            skip_report=args.no_report,
        )

        # ── Stage 5: Visualization ──
        if not args.no_charts:
            _stage_visualization(
                micro_result=micro_result,
                sim_config=sim_config,
                macro_result=macro_result,
                log=log,
                output_dir=output_dir,
                chart_format=args.chart_format,
            )
        else:
            log.info("Chart generation skipped (--no-charts)")

        # ── Final summary ──
        elapsed_total = time.perf_counter() - t_total_start
        _print_final_summary(metrics, elapsed_total, output_dir, log)

        log.info("Pipeline finished successfully.")
        return 0

    except KeyboardInterrupt:
        log.warning("Pipeline interrupted by user (Ctrl+C).")
        return 130
    except FileNotFoundError as exc:
        log.error("File not found: %s", exc)
        log.debug(traceback.format_exc())
        return 1
    except ValueError as exc:
        log.error("Value error during pipeline execution: %s", exc)
        log.debug(traceback.format_exc())
        return 1
    except Exception as exc:
        log.critical("Unhandled exception: %s", exc)
        log.debug(traceback.format_exc())
        return 1


# ── Convenience wrappers ────────────────────────────────────────────


def run_quick(
    branches: int = 60,
    duration: int = 6,
    difficulty: str = "easy",
    seed: int = 42,
    output: str = "output_quick",
    skip_macro: bool = False,
    no_charts: bool = False,
) -> Dict[str, Any]:
    """Programmatic entry point for notebooks and quick experiments.

    Parameters
    ----------
    branches : int
    duration : int
    difficulty : str
    seed : int
    output : str
    skip_macro : bool
    no_charts : bool

    Returns
    -------
    dict — Pipeline metrics (same structure as ``_stage_analytics`` output).
    """
    parser = _build_parser()
    argv = [
        "--branches", str(branches),
        "--duration", str(duration),
        "--difficulty", difficulty,
        "--seed", str(seed),
        "--output", output,
    ]
    if skip_macro:
        argv.append("--skip-macro")
    if no_charts:
        argv.append("--no-charts")

    args = parser.parse_args(argv)

    verbosity = args.verbosity
    log = _configure_logging(verbosity, args.log_file)

    log.info(_BANNER)
    log.info("Quick-run started at %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()

    data = _stage_generate_data(args, log, output_dir)
    branch_df = data["branch_df"]
    sim_config = data["sim_config"]

    micro_result = _stage_micro_simulation(sim_config, log)

    macro_result = None
    if not skip_macro:
        macro_result = _stage_macro_simulation(branch_df, args, log)

    metrics = _stage_analytics(
        micro_result=micro_result,
        sim_config=sim_config,
        macro_result=macro_result,
        log=log,
        output_dir=output_dir,
        skip_report=False,
    )

    if not no_charts:
        _stage_visualization(
            micro_result=micro_result,
            sim_config=sim_config,
            macro_result=macro_result,
            log=log,
            output_dir=output_dir,
            chart_format="html",
        )

    elapsed_total = time.perf_counter() - t_total_start
    _print_final_summary(metrics, elapsed_total, output_dir, log)

    return metrics


def run_sensitivity(
    param_name: str,
    param_values: list,
    base_branches: int = 80,
    base_duration: int = 12,
    base_difficulty: str = "medium",
    seed: int = 42,
    output: str = "output_sensitivity",
) -> pd.DataFrame:
    """Run multiple pipeline executions sweeping a single parameter.

    Parameters
    ----------
    param_name : str
        One of: 'ftp_rate', 'mizan_rate', 'initial_balance', 'total_target',
        'branches', 'duration'.
    param_values : list
        Values to sweep.
    base_branches : int
    base_duration : int
    base_difficulty : str
    seed : int
    output : str

    Returns
    -------
    pd.DataFrame — One row per sweep value with key metrics.
    """
    log = _configure_logging(1, None)
    log.info("Sensitivity analysis: sweeping '%s' over %d values", param_name, len(param_values))

    records = []
    for i, val in enumerate(param_values):
        log.info("── Sweep %d/%d: %s = %s ──", i + 1, len(param_values), param_name, val)

        run_output = Path(output) / f"sweep_{param_name}_{i:03d}"
        run_output.mkdir(parents=True, exist_ok=True)

        parser = _build_parser()
        argv = [
            "--branches", str(base_branches),
            "--duration", str(base_duration),
            "--difficulty", base_difficulty,
            "--seed", str(seed + i),
            "--output", str(run_output),
            "--no-charts",
            "--no-report",
        ]

        cli_param_map = {
            "ftp_rate": "--ftp-rate",
            "mizan_rate": "--mizan-rate",
            "initial_balance": "--initial-balance",
            "total_target": "--total-target",
            "macro_ftp_rate": "--macro-ftp-rate",
            "macro_mizan_rate": "--macro-mizan-rate",
            "macro_total_target": "--macro-total-target",
        }

        if param_name == "branches":
            argv[1] = str(int(val))
        elif param_name == "duration":
            argv[3] = str(int(val))
        elif param_name in cli_param_map:
            argv.extend([cli_param_map[param_name], str(val)])
        else:
            log.warning("Unknown sweep param '%s'; skipping.", param_name)
            continue

        args = parser.parse_args(argv)

        try:
            data = _stage_generate_data(args, log, run_output)
            micro_result = _stage_micro_simulation(data["sim_config"], log)

            macro_result = None
            if not args.skip_macro:
                macro_result = _stage_macro_simulation(data["branch_df"], args, log)

            metrics = _stage_analytics(
                micro_result=micro_result,
                sim_config=data["sim_config"],
                macro_result=macro_result,
                log=log,
                output_dir=run_output,
                skip_report=True,
            )

            micro_m = metrics.get("micro", {})
            row = {
                "sweep_param": param_name,
                "sweep_value": val,
                "total_eva": micro_m.get("total_eva", 0),
                "avg_cof": micro_m.get("avg_cof", 0),
                "growth_pct": micro_m.get("growth_pct", 0),
                "total_payout": micro_m.get("total_payout", 0),
                "lsi_violations": micro_m.get("lsi_violations", 0),
                "max_burnout": micro_m.get("max_burnout", 0),
            }

            macro_m = metrics.get("macro", {})
            if macro_m:
                row["macro_total_eva"] = macro_m.get("total_net_eva", 0)
                row["macro_total_reward"] = macro_m.get("total_reward", 0)

            records.append(row)

        except Exception as exc:
            log.error("Sweep %d failed: %s", i, exc)
            records.append({
                "sweep_param": param_name,
                "sweep_value": val,
                "error": str(exc),
            })

    result_df = pd.DataFrame(records)
    csv_path = Path(output) / f"sensitivity_{param_name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(str(csv_path), index=False, encoding="utf-8-sig")
    log.info("Sensitivity results saved → %s", csv_path)

    return result_df


def run_monte_carlo(
    n_iterations: int = 100,
    branches: int = 80,
    duration: int = 12,
    difficulty: str = "medium",
    output: str = "output_monte_carlo",
) -> pd.DataFrame:
    """Run Monte Carlo simulation with varying random seeds.

    Parameters
    ----------
    n_iterations : int
    branches : int
    duration : int
    difficulty : str
    output : str

    Returns
    -------
    pd.DataFrame — One row per iteration with key metrics.
    """
    log = _configure_logging(1, None)
    log.info("Monte Carlo: %d iterations", n_iterations)

    records = []
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    parser = _build_parser()

    for i in range(n_iterations):
        seed_i = i * 97 + 13
        log.info("── MC iteration %d/%d (seed=%d) ──", i + 1, n_iterations, seed_i)

        iter_dir = output_dir / f"iter_{i:04d}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        argv = [
            "--branches", str(branches),
            "--duration", str(duration),
            "--difficulty", difficulty,
            "--seed", str(seed_i),
            "--output", str(iter_dir),
            "--no-charts",
            "--no-report",
            "--skip-macro",
        ]
        args = parser.parse_args(argv)

        try:
            data = _stage_generate_data(args, log, iter_dir)
            micro_result = _stage_micro_simulation(data["sim_config"], log)

            metrics = _stage_analytics(
                micro_result=micro_result,
                sim_config=data["sim_config"],
                macro_result=None,
                log=log,
                output_dir=iter_dir,
                skip_report=True,
            )

            micro_m = metrics.get("micro", {})
            records.append({
                "iteration": i,
                "seed": seed_i,
                "total_eva": micro_m.get("total_eva", 0),
                "avg_cof": micro_m.get("avg_cof", 0),
                "growth_pct": micro_m.get("growth_pct", 0),
                "total_payout": micro_m.get("total_payout", 0),
                "lsi_violations": micro_m.get("lsi_violations", 0),
                "max_burnout": micro_m.get("max_burnout", 0),
                "final_motivation": micro_m.get("final_motivation", 0),
            })

        except Exception as exc:
            log.error("MC iteration %d failed: %s", i, exc)
            records.append({
                "iteration": i,
                "seed": seed_i,
                "error": str(exc),
            })

    result_df = pd.DataFrame(records)
    csv_path = output_dir / "monte_carlo_results.csv"
    result_df.to_csv(str(csv_path), index=False, encoding="utf-8-sig")
    log.info("Monte Carlo results saved → %s", csv_path)

    # ── Summary statistics ──
    numeric_cols = result_df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        summary = result_df[numeric_cols].describe()
        summary_path = output_dir / "monte_carlo_summary.csv"
        summary.to_csv(str(summary_path), encoding="utf-8-sig")
        log.info("Monte Carlo summary saved → %s", summary_path)

    return result_df


# ── CLI entry point ─────────────────────────────────────────────────


def main() -> int:
    """CLI entry point.

    Returns
    -------
    int — Exit code.
    """
    parser = _build_parser()
    args = parser.parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
