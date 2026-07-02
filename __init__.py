"""
Clinical Trial Sample Size Agent

A single-agent system for clinical trial design and sample size calculation.
Accepts casual descriptions of diseases, drugs, or populations and automatically
determines the appropriate study design, endpoint type, statistical test, and
computes the required sample size.
"""

import logging
import sys

__version__ = "0.1.0"

# Package-level logger
logger = logging.getLogger("clinical_trial_agent")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for the clinical trial agent.

    Parameters
    ----------
    level : int
        Logging level (e.g. logging.DEBUG, logging.INFO, logging.WARNING).

    Returns
    -------
    logging.Logger
        The configured package-level logger.
    """
    logger.setLevel(level)

    # Avoid duplicating handlers on repeated calls
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(level)
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
