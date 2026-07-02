"""
Configuration management for the Clinical Trial Agent.
Supports environment variables and keyword overrides.

Usage:
    from clinical_trial_agent.config import load_config, AgentConfig

    # Load with defaults (env vars + built-in)
    config = load_config()

    # With keyword overrides
    config = load_config(dry_run=True, log_level="DEBUG")
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional


# Map string level names to logging constants
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


@dataclass
class AgentConfig:
    """Configuration for the clinical trial sample size agent."""

    # LLM settings
    llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY")
    )
    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL")
    )
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # Calculator defaults (ICH E9 / FDA guidance aligned)
    default_alpha: float = 0.05
    default_power: float = 0.80
    default_allocation_ratio: float = 1.0  # 1:1
    default_dropout_rate: float = 0.10
    default_sided: str = "two-sided"

    # Dry run mode (no LLM parsing)
    dry_run: bool = False

    # Logging
    log_level: str = "INFO"

    def validate(self) -> None:
        """Validate configuration values are within reasonable bounds."""
        if not 0 < self.default_alpha < 1:
            raise ValueError(f"default_alpha must be in (0,1), got {self.default_alpha}")
        if not 0 < self.default_power < 1:
            raise ValueError(f"default_power must be in (0,1), got {self.default_power}")
        if not 0 <= self.default_dropout_rate < 1:
            raise ValueError(
                f"default_dropout_rate must be in [0,1), got {self.default_dropout_rate}"
            )


def load_config(
    dry_run: Optional[bool] = None,
    log_level: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    **extra_kwargs,
) -> AgentConfig:
    """Create an AgentConfig instance, overriding defaults with keyword arguments.

    Priority (low → high):
        1. Built-in dataclass defaults
        2. Environment variables (via default_factory)
        3. Direct keyword arguments

    Parameters
    ----------
    dry_run : bool, optional
        Whether to skip LLM parsing.
    log_level : str, optional
        Log level: DEBUG, INFO, WARNING, ERROR, or CRITICAL.
    api_key : str, optional
        LLM API key.
    base_url : str, optional
        LLM base URL.
    model : str, optional
        LLM model name.
    **extra_kwargs
        Additional overrides passed directly to AgentConfig (e.g. default_alpha).

    Returns
    -------
    AgentConfig
        A validated configuration instance.
    """
    kwargs: dict = dict(extra_kwargs)

    if dry_run is not None:
        kwargs["dry_run"] = dry_run
    if log_level is not None:
        kwargs["log_level"] = log_level
    if api_key is not None:
        kwargs["llm_api_key"] = api_key
    if base_url is not None:
        kwargs["llm_base_url"] = base_url
    if model is not None:
        kwargs["llm_model"] = model

    config = AgentConfig(**kwargs)
    config.validate()
    return config
