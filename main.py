#!/usr/bin/env python3
"""
Clinical Trial Sample Size Agent — CLI Entry Point

Usage:
  # Interactive mode
  python main.py

  # Single query mode
  python main.py "Evaluate SGLT2 inhibitors for HbA1c reduction in T2DM"

  # Dry run (skip LLM parsing)
  python main.py --dry-run "PD-1 inhibitor in NSCLC for OS"

  # Structured JSON output
  python main.py --json "Evaluate SGLT2 inhibitors for HbA1c reduction in T2DM"
"""

import argparse
import json
import sys
import os

# Ensure the package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clinical_trial_agent import setup_logging
from clinical_trial_agent.config import load_config, LOG_LEVELS
from clinical_trial_agent.agent import ClinicalTrialAgent
from clinical_trial_agent.llm_reasoner import LLMReasoner
# from clinical_trial_agent.sample_size_calc import EndpointType, StudyDesign, Sided


def _load_yaml_config(path: str) -> dict:
    """Load and flatten a YAML config template into AgentConfig-compatible kwargs.

    Example YAML structure:
        llm:
          model: "gpt-4o"
        defaults:
          alpha: 0.05
        dry_run: false
        log_level: "INFO"

    Returns a flat dict: {"llm_model": "gpt-4o", "default_alpha": 0.05, ...}
    """
    try:
        import yaml
    except ImportError:
        print("Error: PyYAML is required to load config files.")
        print("  Install with: pip install pyyaml")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    result: dict = {}

    llm = data.get("llm", {})
    if isinstance(llm, dict):
        for key, val in llm.items():
            if val is not None:
                result[f"llm_{key}"] = val

    defaults = data.get("defaults", {})
    if isinstance(defaults, dict):
        for key, val in defaults.items():
            if val is not None:
                result[f"default_{key}"] = val

    for key in ("dry_run", "log_level"):
        if key in data and data[key] is not None:
            result[key] = data[key]

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Clinical Trial Sample Size Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "Evaluate SGLT2 inhibitors for HbA1c reduction in T2DM"
  python main.py --dry-run "PD-1 inhibitor in NSCLC for OS"
  python main.py --json "Antibiotic X vs standard of care for pneumonia cure rate"
        """,
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Clinical trial description in natural language",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM parsing and return empty parsed fields",
    )
    parser.add_argument(
        "--json",
        default=False,
        action="store_true",
        help="Output structured JSON instead of formatted text",
    )

    # Quick calculation mode
    parser.add_argument("--design", type=str, default="superiority",
                        choices=["superiority", "non_inferiority", "equivalence"])
    parser.add_argument("--endpoint", type=str, default="continuous",
                        choices=["continuous", "binary", "time_to_event"])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--p-control", type=float, default=None)
    parser.add_argument("--p-treatment", type=float, default=None)
    parser.add_argument("--hr", type=float, default=None, help="Hazard ratio")
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--allocation", type=float, default=1.0)
    parser.add_argument("--sided", type=str, default="two-sided",
                        choices=["one-sided", "two-sided"])
    parser.add_argument("--accrual", type=float, default=None,
                        help="Accrual period in months (for time-to-event)")
    parser.add_argument("--followup", type=float, default=None,
                        help="Follow-up period in months (for time-to-event)")
    parser.add_argument("--median-survival", type=float, default=None,
                        help="Median survival in control arm, months (for time-to-event)")
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=list(LOG_LEVELS.keys()),
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="/Users/yuz/Work/Projects/clinical_trial_agent/config.template.yaml",
        metavar="PATH",
        help="Path to YAML config file (see config.template.yaml)",
    )

    args = parser.parse_args()

    # ── Step 1: Load YAML config template (if provided) ──
    yaml_overrides = _load_yaml_config(args.config) if args.config else {}

    # ── Step 2: Build config — YAML values as base, CLI args override ──
    cfg = load_config(
        **yaml_overrides,
    )
    setup_logging(level=LOG_LEVELS[cfg.log_level])

    # Normal mode
    agent = ClinicalTrialAgent(config=cfg)

    if args.query:
        # Single query mode
        output = agent.run(args.query)
        print(output)
    else:
        # Interactive mode
        print("╔" + "═" * 58 + "╗")
        print("║  Clinical Trial Sample Size Agent".center(58) + "║")
        print("║  Type 'help' for usage, 'quit' to exit".center(58) + "║")
        if cfg.dry_run:
            print("║  Mode: Dry run (no LLM parsing)".center(58) + "║")
        else:
            print(f"║  Mode: LLM ({cfg.llm_model})".center(58) + "║")
        print("╚" + "═" * 58 + "╝")

        while True:
            try:
                user_input = input("\n🔬 Enter clinical study description: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            if user_input.lower() == "help":
                _print_help()
                continue

            if user_input.lower() == "mode":
                print(f"  Parse mode: {'LLM' if not agent.config.dry_run else 'Dry run (no LLM parsing)'}")
                print(f"  LLM model: {agent.config.llm_model}" if not agent.config.dry_run else "  (no LLM configured)")
                continue

            if user_input.lower().startswith("mode "):
                mode_arg = user_input[5:].strip()
                if mode_arg in ("llm", "openai"):
                    agent.config = load_config(dry_run=False, log_level=agent.config.log_level)
                    agent.reasoner = LLMReasoner(agent.config)
                    print("  Switched to LLM mode")
                elif mode_arg in ("dry-run", "dryrun"):
                    agent.config = load_config(dry_run=True, log_level=agent.config.log_level)
                    agent.reasoner = LLMReasoner(agent.config)
                    print("  Switched to dry-run mode")
                else:
                    print(f"  Unknown mode: {mode_arg}. Use 'llm' or 'dry-run'")
                continue

            # Run the agent
            output = agent.run(user_input)
            print(output)


def _print_help():
    """Print interactive mode help."""
    print("""
  Commands:
    <description>  Describe your trial (disease, drug, population)
    help           Show this help
    mode           Show current mode (LLM or dry-run)
    mode llm       Switch to LLM parsing mode
    mode dry-run   Switch to dry-run mode
    quit/exit/q    Exit the agent

  Examples:
    Evaluate SGLT2 inhibitors for HbA1c reduction in T2DM patients
    PD-1 inhibitor vs chemotherapy in non-small cell lung cancer, overall survival
    New antibiotic vs vancomycin for MRSA, cure rate, non-inferiority with margin 10%
    Biosimilar of adalimumab for rheumatoid arthritis, ACR20 at week 24
  """)


if __name__ == "__main__":
    main()
