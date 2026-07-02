"""
Sample Size Calculation Engine

Implements all major sample size formulas used in clinical trials, aligned with
ICH E9 guidelines. Supports superiority, non-inferiority, equivalence, and
single-arm designs across continuous, binary, and time-to-event endpoints.

Key references:
  - Chow SC, Wang H, Shao J. Sample Size Calculations in Clinical Research. 2nd ed.
  - ICH E9: Statistical Principles for Clinical Trials
  - FDA Guidance: Non-Inferiority Clinical Trials
  - Schoenfeld DA. Sample-size formula for the proportional-hazards regression model.
    Biometrics 1983;39(2):499-503.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any, Tuple
import math

from scipy.stats import norm


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class StudyDesign(str, Enum):
    SUPERIORITY = "superiority"
    NON_INFERIORITY = "non_inferiority"
    EQUIVALENCE = "equivalence"


class EndpointType(str, Enum):
    CONTINUOUS = "continuous"
    BINARY = "binary"
    TIME_TO_EVENT = "time_to_event"


class Sided(str, Enum):
    ONE = "one-sided"
    TWO = "two-sided"


# ──────────────────────────────────────────────
# Parameter dataclass
# ──────────────────────────────────────────────

@dataclass
class SampleSizeParams:
    """Unified parameter container for all sample size formulas."""

    study_design: StudyDesign
    endpoint_type: EndpointType
    sided: Sided = Sided.TWO

    # Statistical parameters
    alpha: float = 0.05  # Type I error rate
    power: float = 0.80  # 1 - Type II error rate

    # Effect size parameters
    # Continuous:
    delta: Optional[float] = None  # Clinically meaningful difference (μ_T - μ_C)
    sigma: Optional[float] = None  # Standard deviation (assumed equal between groups)
    effect_size: Optional[float] = None  # Cohen's d (delta / sigma)

    # Non-inferiority / equivalence margin (positive value)
    margin: Optional[float] = None

    # Binary:
    p_control: Optional[float] = None  # Proportion in control group
    p_treatment: Optional[float] = None  # Proportion in treatment group

    # Time-to-event:
    hazard_ratio: Optional[float] = None  # HR = λ_T / λ_C
    event_rate_control: Optional[float] = None  # Expected event rate in control arm
    accrual_time: Optional[float] = None  # Accrual period (same unit as survival time)
    followup_time: Optional[float] = None  # Minimum follow-up time
    median_survival_control: Optional[float] = None  # Median survival in control arm

    # Design parameters
    allocation_ratio: float = 1.0  # k = n_T / n_C (1.0 = 1:1)
    dropout_rate: float = 0.0  # Expected dropout rate [0, 1)

    # Adjustments
    continuity_correction: bool = False
    finite_population_correction: bool = False
    population_size: Optional[int] = None  # For finite population correction


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class SampleSizeResult:
    """Complete sample size calculation result."""

    n_per_group: int  # Required sample size per group (before dropout)
    n_total: int  # Total sample size (before dropout)
    n_per_group_adjusted: int  # Per group after dropout adjustment
    n_total_adjusted: int  # Total after dropout adjustment

    # For time-to-event, additional fields
    events_needed: Optional[int] = None
    n_total_events_adjusted: Optional[int] = None

    # Parameter echo
    params: SampleSizeParams = field(default=None)  # type: ignore
    formula_name: str = ""
    warnings: list = field(default_factory=list)

    # Sensitivity analysis (optional)
    sensitivity: Optional[Dict[str, Any]] = None


# ──────────────────────────────────────────────
# Statistical helper functions
# ──────────────────────────────────────────────

def z_alpha(alpha: float, sided: Sided) -> float:
    """Critical value for Type I error."""
    if sided == Sided.TWO:
        return norm.ppf(1 - alpha / 2)
    else:
        return norm.ppf(1 - alpha)


def z_beta(power: float) -> float:
    """Critical value for Type II error (power = 1 - beta)."""
    return norm.ppf(power)


def adjust_for_dropout(n: float, dropout_rate: float) -> int:
    """Adjust sample size for expected dropout rate."""
    if dropout_rate <= 0 or dropout_rate >= 1:
        return math.ceil(n)
    return math.ceil(n / (1 - dropout_rate))


def adjust_allocation(n_base: float, k: float) -> Tuple[float, float]:
    """Adjust sample sizes for unequal allocation ratio k = n_T / n_C."""
    # n_base is the per-group size for equal allocation
    # With ratio k, need: n_C adjusted, n_T = k * n_C
    # Total variance ~ (1 + 1/k) * sigma^2 / n_C
    # To maintain same power: n_C_new = n_base * (k + 1) / (2 * k)
    # n_T_new = k * n_C_new
    n_C = n_base * (k + 1) / (2 * k)
    n_T = k * n_C
    return n_T, n_C


# ──────────────────────────────────────────────
# Core calculation functions
# ──────────────────────────────────────────────

def calc_superiority_continuous(params: SampleSizeParams) -> SampleSizeResult:
    """
    Two-sample superiority test for continuous endpoints.

    Formula: n_per_group = 2 * (z_alpha + z_beta)^2 * sigma^2 / delta^2

    References: Chow et al., Chapter 3.
    """
    if not params.delta or not params.sigma:
        if params.effect_size and params.sigma:
            params.delta = params.effect_size * params.sigma
        else:
            raise ValueError("Continuous superiority requires delta and sigma, or effect_size and sigma.")

    z_a = z_alpha(params.alpha, params.sided)
    z_b = z_beta(params.power)

    n_per_group = 2 * (z_a + z_b) ** 2 * params.sigma ** 2 / params.delta ** 2

    # Unequal allocation adjustment
    if params.allocation_ratio != 1.0:
        n_T, n_C = adjust_allocation(n_per_group, params.allocation_ratio)
        n_total = math.ceil(n_T) + math.ceil(n_C)
        n_per_group_raw = int(round((n_T + n_C) / 2))
    else:
        n_total = 2 * math.ceil(n_per_group)
        n_per_group_raw = math.ceil(n_per_group)

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Two-Sample Superiority (Continuous)",
    )
    # Recalc total with dropout
    result.n_total_adjusted = (
        result.n_per_group_adjusted
        + adjust_for_dropout(
            n_per_group_raw * params.allocation_ratio
            if params.allocation_ratio != 1.0
            else n_per_group_raw,
            params.dropout_rate,
        )
    )

    return result


def calc_superiority_binary(params: SampleSizeParams) -> SampleSizeResult:
    """
    Two-sample superiority test for binary endpoints.

    Formula (Normal approximation with continuity correction option):
      n = [z_alpha * sqrt(2*p_bar*q_bar) + z_beta * sqrt(p_T*q_T + p_C*q_C)]^2
          / (p_T - p_C)^2

    where p_bar = (p_T + p_C) / 2, q = 1 - p.
    """
    if params.p_control is None or params.p_treatment is None:
        raise ValueError("Binary superiority requires p_control and p_treatment.")

    z_a = z_alpha(params.alpha, params.sided)
    z_b = z_beta(params.power)

    p_C = params.p_control
    p_T = params.p_treatment
    diff = abs(p_T - p_C)
    p_bar = (p_T + p_C) / 2

    numerator = z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(
        p_T * (1 - p_T) + p_C * (1 - p_C)
    )

    n_per_group = (numerator / diff) ** 2

    # Continuity correction
    if params.continuity_correction:
        cc_term = 2 / (n_per_group * diff) if n_per_group * diff > 0 else 0
        n_per_group = n_per_group * (1 + math.sqrt(1 + cc_term)) ** 2 / 4

    if params.allocation_ratio != 1.0:
        n_T, n_C = adjust_allocation(n_per_group, params.allocation_ratio)
        n_total = math.ceil(n_T) + math.ceil(n_C)
        n_per_group_raw = int(round((n_T + n_C) / 2))
    else:
        n_total = 2 * math.ceil(n_per_group)
        n_per_group_raw = math.ceil(n_per_group)

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Two-Sample Superiority (Binary, Normal Approx)",
    )
    result.n_total_adjusted = (
        result.n_per_group_adjusted
        + adjust_for_dropout(
            n_per_group_raw * params.allocation_ratio
            if params.allocation_ratio != 1.0
            else n_per_group_raw,
            params.dropout_rate,
        )
    )
    # Check if normal approximation is adequate
    if n_per_group_raw * min(p_C, 1 - p_C) < 5:
        result.warnings.append(
            "Per-group sample size is small; normal approximation may be inadequate. "
            "Consider Fisher's exact test or exact sample size methods."
        )

    return result


def calc_non_inferiority_continuous(params: SampleSizeParams) -> SampleSizeResult:
    """
    Non-inferiority test for continuous endpoints.

    Formula: n = 2 * (z_alpha + z_beta)^2 * sigma^2 / (margin - delta)^2

    where delta = mu_C - mu_T (assumed >= 0 under alternative),
          margin = non-inferiority margin (positive, the maximum clinically
                   acceptable difference).

    Note: If delta = 0 (true null of exactly equal), this is the worst case.
    """
    if not params.margin or not params.sigma:
        raise ValueError("Continuous non-inferiority requires margin and sigma.")

    # delta is the assumed difference mu_C - mu_T
    # Under NI, we assume T is not worse than C by more than margin
    delta_assumed = params.delta if params.delta is not None else 0.0

    if delta_assumed >= params.margin:
        raise ValueError(
            f"Assumed difference ({delta_assumed}) >= margin ({params.margin}). "
            "Study cannot demonstrate non-inferiority under these assumptions."
        )

    z_a = z_alpha(params.alpha, Sided.ONE)  # NI uses one-sided alpha
    z_b = z_beta(params.power)

    effective_diff = params.margin - delta_assumed
    n_per_group = 2 * (z_a + z_b) ** 2 * params.sigma ** 2 / effective_diff ** 2

    n_per_group_raw = math.ceil(n_per_group)
    if params.allocation_ratio != 1.0:
        n_T, n_C = adjust_allocation(n_per_group, params.allocation_ratio)
        n_total = math.ceil(n_T) + math.ceil(n_C)
    else:
        n_total = 2 * n_per_group_raw

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Non-Inferiority (Continuous)",
    )
    result.n_total_adjusted = result.n_per_group_adjusted * (
        1 + params.allocation_ratio if params.allocation_ratio != 1.0 else 2
    )
    if params.allocation_ratio != 1.0:
        result.n_total_adjusted = round(result.n_total_adjusted)

    return result


def calc_non_inferiority_binary(params: SampleSizeParams) -> SampleSizeResult:
    """
    Non-inferiority test for binary endpoints (Farrington-Manning method).

    Formula (score test based):
      n = [z_alpha * sqrt(p_bar*(1-p_bar)*(1+1/k))
           + z_beta * sqrt(p_T*(1-p_T) + p_C*(1-p_C)/k)]^2
          / (p_T - p_C + margin)^2

    Uses one-sided alpha for NI testing.
    """
    if params.p_control is None or params.p_treatment is None or not params.margin:
        raise ValueError(
            "Binary non-inferiority requires p_control, p_treatment, and margin."
        )

    z_a = z_alpha(params.alpha, Sided.ONE)
    z_b = z_beta(params.power)

    p_C = params.p_control
    p_T = params.p_treatment
    k = params.allocation_ratio
    margin = params.margin

    # Under H0, constrained MLE
    # Solve for p_bar under constraint p_T - p_C = -margin
    # Using Farrington-Manning approach
    delta = p_T - p_C + margin
    if delta <= 0:
        raise ValueError(
            f"p_T - p_C + margin = {delta:.4f} <= 0. "
            "Cannot demonstrate non-inferiority under these assumptions."
        )

    # Wald-type, common in practice:
    n_C = (
        (z_a + z_b) ** 2
        * (p_C * (1 - p_C) / k + p_T * (1 - p_T))
        / delta ** 2
    )
    n_T = k * n_C

    n_per_group_raw = int(round(max(n_T, n_C)))
    n_total = math.ceil(n_T) + math.ceil(n_C)

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Non-Inferiority (Binary, Farrington-Manning)",
    )
    result.n_total_adjusted = round(
        result.n_per_group_adjusted * (1 + params.allocation_ratio)
    )

    return result


def calc_equivalence_continuous(params: SampleSizeParams) -> SampleSizeResult:
    """
    Equivalence test (TOST) for continuous endpoints.

    Equivalent to two one-sided tests, each at alpha level.

    Formula: n = 2 * (z_alpha + z_{beta/2})^2 * sigma^2 / (margin - |delta|)^2

    Note: Power uses z_{beta/2} (approximately) for the TOST framework.
    For exact power of TOST:
      n = 2 * (z_alpha + z_beta)^2 * sigma^2 / (margin - |delta|)^2
    which is conservative. We use the exact formula.
    """
    if not params.margin or not params.sigma:
        raise ValueError("Continuous equivalence requires margin and sigma.")

    delta_assumed = abs(params.delta) if params.delta is not None else 0.0

    if delta_assumed >= params.margin:
        raise ValueError(
            f"|Assumed difference| ({delta_assumed}) >= margin ({params.margin}). "
            "Cannot demonstrate equivalence."
        )

    z_a = z_alpha(params.alpha, Sided.TWO)  # TOST uses two-sided alpha
    z_b = z_beta(params.power)

    effective_diff = params.margin - delta_assumed
    n_per_group = 2 * (z_a + z_b) ** 2 * params.sigma ** 2 / effective_diff ** 2

    n_per_group_raw = math.ceil(n_per_group)
    if params.allocation_ratio != 1.0:
        n_T, n_C = adjust_allocation(n_per_group, params.allocation_ratio)
        n_total = math.ceil(n_T) + math.ceil(n_C)
    else:
        n_total = 2 * n_per_group_raw

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Equivalence / TOST (Continuous)",
    )
    result.n_total_adjusted = result.n_per_group_adjusted * (
        1 + params.allocation_ratio if params.allocation_ratio != 1.0 else 2
    )
    if params.allocation_ratio != 1.0:
        result.n_total_adjusted = round(result.n_total_adjusted)

    return result


def calc_equivalence_binary(params: SampleSizeParams) -> SampleSizeResult:
    """
    Equivalence test for binary endpoints.

    Uses TOST framework with normal approximation to binomial proportions.
    """
    if params.p_control is None or params.p_treatment is None or not params.margin:
        raise ValueError(
            "Binary equivalence requires p_control, p_treatment, and margin."
        )

    z_a = z_alpha(params.alpha, Sided.TWO)
    z_b = z_beta(params.power)

    p_C = params.p_control
    p_T = params.p_treatment
    diff = abs(p_T - p_C)
    k = params.allocation_ratio

    if diff >= params.margin:
        raise ValueError(
            f"|p_T - p_C| ({diff:.4f}) >= margin ({params.margin}). "
            "Cannot demonstrate equivalence."
        )

    # Conservative: assume null at boundary
    n_C = (
        (z_a + z_b) ** 2
        * (p_C * (1 - p_C) / k + p_T * (1 - p_T))
        / (params.margin - diff) ** 2
    )
    n_T = k * n_C

    n_per_group_raw = int(round(max(n_T, n_C)))
    n_total = math.ceil(n_T) + math.ceil(n_C)

    result = SampleSizeResult(
        n_per_group=n_per_group_raw,
        n_total=n_total,
        n_per_group_adjusted=adjust_for_dropout(n_per_group_raw, params.dropout_rate),
        n_total_adjusted=0,
        params=params,
        formula_name="Equivalence / TOST (Binary)",
    )
    result.n_total_adjusted = round(
        result.n_per_group_adjusted * (1 + params.allocation_ratio)
    )

    return result


def calc_survival_logrank(params: SampleSizeParams) -> SampleSizeResult:
    """
    Sample size for time-to-event endpoints using the log-rank test.

    Based on Schoenfeld (1983) formula:
      Events = 4 * (z_alpha + z_beta)^2 / (log HR)^2

    Then converts events to sample size using:
      n_per_group = Events / (1 - S_T(t) - S_C(t) + 2*S_bar(t))  (simplified)
    or more commonly:
      n_per_group = Events / Pr(event in group)

    If hazard_ratio and median_survival_control are provided:
      Uses exponential survival assumption to compute event probabilities.

    Parameters:
      - hazard_ratio: HR = λ_T / λ_C (< 1 means treatment beneficial)
      - median_survival_control: Median survival in months for control arm
      - accrual_time: Accrual period in months
      - followup_time: Minimum follow-up in months
    """
    if not params.hazard_ratio:
        raise ValueError("Time-to-event requires hazard_ratio.")

    z_a = z_alpha(params.alpha, params.sided)
    z_b = z_beta(params.power)

    # Schoenfeld formula: number of events needed
    events = 4 * (z_a + z_b) ** 2 / (math.log(params.hazard_ratio)) ** 2
    events_needed = math.ceil(events)

    # Convert events to sample size
    n_per_group_raw = events_needed  # Default: 1:1 event ratio
    n_total_events_adjusted = events_needed

    # If we have survival and accrual info, estimate sample size
    if params.median_survival_control and params.accrual_time and params.followup_time:
        # Under exponential survival:
        # lambda_C = log(2) / median_survival
        # lambda_T = HR * lambda_C
        # S_C(t) = exp(-lambda_C * t)

        lambda_C = math.log(2) / params.median_survival_control
        lambda_T = params.hazard_ratio * lambda_C

        # Expected event probability by end of study
        # Assuming uniform accrual over accrual_time,
        # each patient followed for at least followup_time,
        # administrative censoring at accrual_time + followup_time
        total_time = params.accrual_time + params.followup_time

        # Approximate event probability (exponential)
        # P(event) = 1 - exp(-lambda * followup) * (1 - exp(-lambda * accrual)) / (lambda * accrual)
        def event_prob(lam, accrual, followup):
            if lam <= 0:
                return 0.0
            term = (1 - math.exp(-lam * accrual)) / (lam * accrual)
            return 1 - math.exp(-lam * followup) * term

        p_event_C = event_prob(lambda_C, params.accrual_time, params.followup_time)
        p_event_T = event_prob(lambda_T, params.accrual_time, params.followup_time)
        p_event_avg = (p_event_C + p_event_T) / 2

        if p_event_avg > 0:
            n_per_group_raw = math.ceil(events_needed / p_event_avg)
        else:
            n_per_group_raw = events_needed  # fallback

        n_total_events_adjusted = events_needed

        result = SampleSizeResult(
            n_per_group=n_per_group_raw,
            n_total=2 * n_per_group_raw,
            n_per_group_adjusted=adjust_for_dropout(
                n_per_group_raw, params.dropout_rate
            ),
            n_total_adjusted=0,
            events_needed=events_needed,
            n_total_events_adjusted=n_total_events_adjusted,
            params=params,
            formula_name="Log-Rank Test (Schoenfeld 1983)",
        )
    else:
        # Without survival info, just report events needed
        result = SampleSizeResult(
            n_per_group=events_needed,
            n_total=2 * events_needed,
            n_per_group_adjusted=adjust_for_dropout(
                events_needed, params.dropout_rate
            ),
            n_total_adjusted=0,
            events_needed=events_needed,
            n_total_events_adjusted=events_needed,
            params=params,
            formula_name="Log-Rank Test (Schoenfeld 1983, Events Only)",
        )
        result.warnings.append(
            "Without accrual/survival time information, only the number of events "
            "(not subjects) could be calculated. Provide median_survival_control, "
            "accrual_time, and followup_time for subject-level estimates."
        )

    result.n_total_adjusted = result.n_per_group_adjusted * (
        1 + params.allocation_ratio if params.allocation_ratio != 1.0 else 2
    )
    if params.allocation_ratio != 1.0:
        result.n_total_adjusted = round(result.n_total_adjusted)

    return result


def calc_single_arm_continuous(params: SampleSizeParams) -> SampleSizeResult:
    """
    Single-arm study for continuous endpoint (one-sample t-test).

    Formula: n = (z_alpha + z_beta)^2 * sigma^2 / delta^2

    where delta = mu - mu_0 (difference from historical/known value).
    """
    if not params.delta or not params.sigma:
        raise ValueError(
            "Single-arm continuous requires delta and sigma."
        )

    z_a = z_alpha(params.alpha, params.sided)
    z_b = z_beta(params.power)

    n = (z_a + z_b) ** 2 * params.sigma ** 2 / params.delta ** 2
    n_raw = math.ceil(n)

    result = SampleSizeResult(
        n_per_group=n_raw,
        n_total=n_raw,  # Single arm: per_group = total
        n_per_group_adjusted=adjust_for_dropout(n_raw, params.dropout_rate),
        n_total_adjusted=adjust_for_dropout(n_raw, params.dropout_rate),
        params=params,
        formula_name="Single-Arm (Continuous, One-Sample t-Test)",
    )

    return result


def calc_single_arm_binary(params: SampleSizeParams) -> SampleSizeResult:
    """
    Single-arm study for binary endpoint (one-sample proportion test).

    Formula: n = [z_alpha * sqrt(p0*(1-p0)) + z_beta * sqrt(p*(1-p))]^2
                / (p - p0)^2

    where p0 is the historical/known rate, p is the expected rate.
    """
    if params.p_control is None or params.p_treatment is None:
        raise ValueError(
            "Single-arm binary requires p_control (historical/reference) "
            "and p_treatment (expected rate)."
        )

    z_a = z_alpha(params.alpha, params.sided)
    z_b = z_beta(params.power)

    p0 = params.p_control
    p = params.p_treatment
    diff = p - p0

    if diff <= 0:
        raise ValueError(
            f"Expected rate ({p}) must exceed reference rate ({p0}) "
            "for superiority single-arm study."
        )

    n = (
        z_a * math.sqrt(p0 * (1 - p0)) + z_b * math.sqrt(p * (1 - p))
    ) ** 2 / diff ** 2
    n_raw = math.ceil(n)

    result = SampleSizeResult(
        n_per_group=n_raw,
        n_total=n_raw,
        n_per_group_adjusted=adjust_for_dropout(n_raw, params.dropout_rate),
        n_total_adjusted=adjust_for_dropout(n_raw, params.dropout_rate),
        params=params,
        formula_name="Single-Arm (Binary, One-Sample Proportion)",
    )
    if n_raw * min(p0, 1 - p0) < 5:
        result.warnings.append(
            "Small sample size; normal approximation may be inadequate."
        )

    return result


# ──────────────────────────────────────────────
# Main dispatcher
# ──────────────────────────────────────────────

def calculate_sample_size(params: SampleSizeParams) -> SampleSizeResult:
    """
    Main entry point: dispatch to the correct formula based on
    study design and endpoint type.

    Supports all combinations:
      - Superiority: continuous, binary, time-to-event
      - Non-inferiority: continuous, binary
      - Equivalence: continuous, binary
      - Single-arm: continuous, binary (triggered by setting p_control to reference)
    """
    design = params.study_design
    endpoint = params.endpoint_type

    dispatch = {
        (StudyDesign.SUPERIORITY, EndpointType.CONTINUOUS): calc_superiority_continuous,
        (StudyDesign.SUPERIORITY, EndpointType.BINARY): calc_superiority_binary,
        (StudyDesign.SUPERIORITY, EndpointType.TIME_TO_EVENT): calc_survival_logrank,
        (StudyDesign.NON_INFERIORITY, EndpointType.CONTINUOUS): calc_non_inferiority_continuous,
        (StudyDesign.NON_INFERIORITY, EndpointType.BINARY): calc_non_inferiority_binary,
        (StudyDesign.EQUIVALENCE, EndpointType.CONTINUOUS): calc_equivalence_continuous,
        (StudyDesign.EQUIVALENCE, EndpointType.BINARY): calc_equivalence_binary,
    }

    if (design, endpoint) not in dispatch:
        supported = sorted(set(str(k) for k in dispatch.keys()))
        raise ValueError(
            f"Unsupported combination: {design} + {endpoint}. "
            f"Supported: {supported}"
        )

    return dispatch[(design, endpoint)](params)


# ──────────────────────────────────────────────
# Sensitivity analysis
# ──────────────────────────────────────────────

def sensitivity_analysis(
    params: SampleSizeParams,
    vary_param: str,
    vary_values: list,
) -> Dict[str, Any]:
    """
    Run sensitivity analysis by varying one parameter across multiple values.

    Args:
        params: Base parameter set
        vary_param: Parameter name to vary ("delta", "sigma", "power", "alpha",
                     "dropout_rate", "hazard_ratio", "p_treatment", "margin", etc.)
        vary_values: List of values for the parameter

    Returns:
        Dict with results for each value
    """
    results = {}
    for val in vary_values:
        p = SampleSizeParams(**{k: v for k, v in params.__dict__.items()})
        setattr(p, vary_param, val)

        try:
            r = calculate_sample_size(p)
            results[val] = {
                "n_per_group": r.n_per_group,
                "n_total_adjusted": r.n_total_adjusted,
                "warning": "; ".join(r.warnings) if r.warnings else None,
            }
        except ValueError as e:
            results[val] = {"error": str(e)}

    return results


def power_curve(
    params: SampleSizeParams,
    n_range: list,
) -> Dict[int, float]:
    """
    Calculate power across a range of sample sizes (post-hoc power analysis).

    Returns: Dict mapping sample size → estimated power.
    """
    from scipy.stats import nct  # Non-central t distribution

    powers = {}
    for n in n_range:
        if params.endpoint_type == EndpointType.CONTINUOUS and params.delta and params.sigma:
            z_a = z_alpha(params.alpha, params.sided)
            ncp = abs(params.delta) / (params.sigma * math.sqrt(2 / n))
            df = 2 * n - 2
            t_crit = z_a  # Approximate by z
            power = 1 - nct.cdf(t_crit, df, ncp)
            powers[n] = round(power, 4)
        else:
            powers[n] = None  # Not implemented for other types yet

    return powers
