"""
Clinical Trial Sample Size Agent — Core Orchestrator

The main agent class that coordinates the full pipeline:
  1. Parse user input → structured parameters (LLM)
  2. Enrich with knowledge base defaults
  3. Validate parameters
  4. Select and execute the appropriate sample size formula
  5. Format and present results
"""

import logging
import json
import re
import shutil
import subprocess
import tempfile
import copy
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from typing import Dict, Any, Optional, List
from clinical_trial_fetcher import ClinicalTrialsClient

from .config import AgentConfig, load_config
from .knowledge_base import (
    ENDPOINT_TYPE_INFO,
    STUDY_DESIGN_INFO,
)
from .sample_size_calc import (
    SampleSizeParams,
    StudyDesign,
    EndpointType,
    Sided,
)
from .llm_reasoner import LLMReasoner
from .prompts import (  #新增 prompt import
    ELIGIBILITY_BATCH_SUMMARY_SYSTEM_PROMPT,
    ELIGIBILITY_BATCH_SUMMARY_USER_PROMPT_TEMPLATE,
    ELIGIBILITY_FINAL_SUMMARY_SYSTEM_PROMPT,
    ELIGIBILITY_FINAL_SUMMARY_USER_PROMPT_TEMPLATE,
)

# Module-level logger
logger = logging.getLogger(__name__)


SAMPLE_SIZE_DESIGN_METHODS = {
    "fixed_sample_size": {
        "display": "Fixed sample size design",
    },
    "group_sequential": {
        "display": "Group sequential design",
    },
    "sample_size_re_estimation": {
        "display": "Sample size re-estimation design",
    },
    "adaptive": {
        "display": "Adaptive design",
    },
}

R_SAMPLE_SIZE_METHODS = {
    "pwr_fixed": {
        "r_package": "pwr",
        "r_method": "pwr.t.test / pwr.2p.test",
        "description": "Fixed superiority design for continuous or binary endpoints",
    },
    "rpact_fixed": {
        "r_package": "rpact",
        "r_method": "rpact fixed design sample-size functions",
        "description": "Fixed design for survival or margin-based objectives",
    },
    "gsdesign_group_sequential": {
        "r_package": "gsDesign",
        "r_method": "gsDesign::gsDesign",
        "description": "Group sequential design with interim looks",
    },
    "rpact_adaptive": {
        "r_package": "rpact",
        "r_method": "rpact adaptive/sample-size functions",
        "description": "Adaptive or sample-size re-estimation design",
    },
}


@dataclass
class RSampleSizeResult:
    """Result returned from an R package sample-size calculation."""

    status: str
    sample_size_design_type: str
    r_package: str
    r_method: str
    n_per_group: Optional[int] = None
    n_total: Optional[int] = None
    events_needed: Optional[int] = None
    raw_output: str = ""
    error: str = ""
    warnings: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


# ──────────────────────────────────────────────
# Agent output formatting
# ──────────────────────────────────────────────

def _format_param_table(params: SampleSizeParams, endpoint_label: str) -> str:
    """Format input parameters as a readable table."""
    lines = []
    lines.append("─" * 60)
    lines.append(f"  {'Parameter':<35} {'Value':<20}")
    lines.append("─" * 60)
    lines.append(f"  {'Study Design':<35} {STUDY_DESIGN_INFO.get(params.study_design.value, {}).get('display', params.study_design.value):<20}")
    lines.append(f"  {'Endpoint Type':<35} {ENDPOINT_TYPE_INFO.get(params.endpoint_type.value, {}).get('display', params.endpoint_type.value):<20}")
    lines.append(f"  {'Endpoint':<35} {endpoint_label:<20}")
    lines.append(f"  {'Significance Level (α)':<35} {params.alpha:<20}")
    lines.append(f"  {'Power (1-β)':<35} {params.power:<20}")
    lines.append(f"  {'Test Sidedness':<35} {params.sided.value:<20}")
    lines.append(f"  {'Allocation Ratio (T:C)':<35} {params.allocation_ratio}:1{'':<15}")
    lines.append(f"  {'Expected Dropout Rate':<35} {params.dropout_rate*100:.0f}%{'':<15}")

    if params.endpoint_type == EndpointType.CONTINUOUS:
        lines.append("─" * 60)
        if params.effect_size:
            label = "Effect Size (Cohen's d)"
            lines.append(f"  {label:<35} {params.effect_size:<20}")
        if params.delta is not None:
            lines.append(f"  {'Clinically Meaningful Diff (δ)':<35} {params.delta:<20}")
        if params.sigma is not None:
            lines.append(f"  {'Standard Deviation (σ)':<35} {params.sigma:<20}")
    elif params.endpoint_type == EndpointType.BINARY:
        lines.append("─" * 60)
        if params.p_control is not None:
            lines.append(f"  {'Control Group Rate':<35} {params.p_control*100:.1f}%{'':<15}")
        if params.p_treatment is not None:
            lines.append(f"  {'Treatment Group Rate':<35} {params.p_treatment*100:.1f}%{'':<15}")
    elif params.endpoint_type == EndpointType.TIME_TO_EVENT:
        lines.append("─" * 60)
        if params.hazard_ratio is not None:
            lines.append(f"  {'Hazard Ratio (HR)':<35} {params.hazard_ratio:<20}")
        if params.median_survival_control is not None:
            lines.append(f"  {'Median Survival Control':<35} {params.median_survival_control} months{'':<8}")
        if params.accrual_time is not None:
            lines.append(f"  {'Accrual Period':<35} {params.accrual_time} months{'':<8}")
        if params.followup_time is not None:
            lines.append(f"  {'Follow-up Period':<35} {params.followup_time} months{'':<8}")

    if params.study_design in (StudyDesign.NON_INFERIORITY, StudyDesign.EQUIVALENCE):
        lines.append("─" * 60)
        if params.margin is not None:
            design_label = "NI Margin" if params.study_design == StudyDesign.NON_INFERIORITY else "Equivalence Margin"
            lines.append(f"  {design_label + ' (δ_margin)':<35} {params.margin:<20}")

    lines.append("─" * 60)
    return "\n".join(lines)


def _format_result(result: RSampleSizeResult, endpoint_label: str) -> str:
    """Format R package calculation results."""
    lines = []
    lines.append("")
    lines.append("╔" + "═" * 58 + "╗")
    lines.append("║" + "  RESULTS".center(58) + "║")
    lines.append("╠" + "═" * 58 + "╣")

    design_display = SAMPLE_SIZE_DESIGN_METHODS.get(
        result.sample_size_design_type, {}
    ).get("display", result.sample_size_design_type)
    method_display = f"{result.r_package} / {result.r_method}"
    lines.append(f"║  Design: {design_display[:48]:<48}║")
    lines.append(f"║  R Method: {method_display[:46]:<46}║")
    lines.append("╠" + "═" * 58 + "╣")

    if result.status == "success":
        if result.n_per_group is not None:
            lines.append(f"║  Per Group:                   {result.n_per_group:>6d} subjects{'':>17}║")
        if result.n_total is not None:
            lines.append(f"║  Total:                       {result.n_total:>6d} subjects{'':>17}║")
        if result.events_needed is not None:
            lines.append(f"║  Events Needed:               {result.events_needed:>6d} events{'':>17}║")
    else:
        lines.append(f"║  Status: {result.status[:48]:<48}║")

    if result.error:
        lines.append("╠" + "─" * 58 + "╣")
        lines.append("║  R calculation did not complete. See details below.     ║")

    lines.append("╚" + "═" * 58 + "╝")

    if result.error:
        lines.append("")
        lines.append("R package execution detail:")
        lines.append(f"   {result.error}")

    if result.warnings:
        lines.append("")
        lines.append("⚠️  Warnings:")
        for w in result.warnings:
            lines.append(f"   • {w}")

    return "\n".join(lines)


def _format_assumptions(parsed: Dict[str, Any]) -> str:
    """Format assumptions and missing info."""
    lines = []
    assumptions = parsed.get("assumptions", {})
    missing = parsed.get("missing_info", [])

    if assumptions:
        lines.append("")
        lines.append("📋 Assumptions:")
        lines.append(f"   • Effect size source: {assumptions.get('effect_size_source', 'N/A')}")
        lines.append(f"   • Variability source: {assumptions.get('variability_source', 'N/A')}")
        lines.append(f"   • Confidence: {assumptions.get('confidence', 'N/A')}")
        if parsed.get("rationale"):
            lines.append(f"   • Rationale: {parsed['rationale']}")

        if parsed.get("sample_size_design_evidence"):
            lines.append("")
            lines.append("🧭 Sample Size Design Evidence:")
            lines.append(f"   • {parsed['sample_size_design_evidence']}")

    parameter_evidence = parsed.get("sample_size_parameter_evidence", {})
    if parameter_evidence:
        lines.append("")
        lines.append("🧪 CT.gov Parameter Evidence:")
        for key, item in parameter_evidence.items():
            if item and isinstance(item, dict):
                value = item.get("value")
                confidence = item.get("confidence", "N/A")
                source = item.get("source", "N/A")
                lines.append(f"   • {key}: {value} ({confidence}, {source})")

    parameter_recommendations = parsed.get("sample_size_parameter_recommendations", {})
    if parameter_recommendations:
        lines.append("")
        lines.append("🤖 LLM Parameter Recommendations:")
        for key, item in parameter_recommendations.items():
            if item and isinstance(item, dict):
                value = item.get("value")
                confidence = item.get("confidence", "N/A")
                rationale = item.get("rationale", "N/A")
                lines.append(f"   • {key}: {value} ({confidence}) — {rationale}")

    if missing:
        lines.append("")
        lines.append("❓ Missing / Suggested Information:")
        for item in missing:
            lines.append(f"   • {item}")

    return "\n".join(lines)


def _format_eligibility_rules(parsed: Dict[str, Any]) -> str:
    """Format LLM-summarized patient eligibility rules."""
    rules = parsed.get("eligibility_rules") or {}
    if not rules:
        return ""
    if isinstance(rules, dict) and "summary_text" in rules:
        return str(rules.get("summary_text") or "").strip()

    lines = []
    lines.append("")
    lines.append("👥 Patient Enrollment Criteria:")

    summary_text = rules.get("summary_text")
    if summary_text:
        lines.append("")
        lines.append(str(summary_text).strip())

        evidence_summary = rules.get("evidence_summary") or {}
        status = rules.get("status")
        notes = evidence_summary.get("notes")

        if status and status != "success":
            lines.append("")
            lines.append(f"Status: {status}")
        if notes:
            lines.append(f"Notes: {notes}")

        return "\n".join(lines)

    status = rules.get("status")
    message = rules.get("message")
    if status:
        lines.append(f"   • Status: {status}")
    if message:
        lines.append(f"   • {message}")

    return "\n".join(lines)

# ──────────────────────────────────────────────
# Agent class
# ──────────────────────────────────────────────

class ClinicalTrialAgent:
    """
    Single-agent system for clinical trial sample size calculation.

    Parameters
    ----------
    config : AgentConfig, optional
        Configuration instance. If None, loads defaults via load_config().
    verbose : bool
        Whether to print verbose output (deprecated, use logging instead).

    Usage:
        agent = ClinicalTrialAgent()
        result = agent.run("Evaluate SGLT2 inhibitors in T2DM patients for HbA1c reduction")
        print(result)

        # Or with custom config
        from clinical_trial_agent.config import load_config
        cfg = load_config(dry_run=True, log_level="DEBUG")
        agent = ClinicalTrialAgent(config=cfg)
    """
    def __init__(self, config: Optional[AgentConfig] = None, verbose: bool = True):
        self.ct = ClinicalTrialsClient()
        self.config = config or load_config()
        self.reasoner = LLMReasoner(self.config)
        self.verbose = verbose

    def __post_init__(self):
        """Initialize the LLM reasoner with this agent's config."""
        self.reasoner = LLMReasoner(self.config)

    def run(self, user_input: str) -> str:
        """
        Full pipeline: parse → enrich → calculate → format.

        Returns a formatted string suitable for display.
        """
        # Step 1: Parse user input
        parsed = self._parse(user_input)

        fields_to_enrich = self._missing_design_fields(parsed)
        sample_size_design_evidence = self._extract_sample_size_design_type_evidence(
            user_input
        )
        if sample_size_design_evidence:
            parsed["sample_size_design_type"] = sample_size_design_evidence["sample_size_design_type"]
            parsed["sample_size_design_evidence"] = sample_size_design_evidence["evidence"]

        needs_sample_size_design = self._is_missing_value(
            parsed.get("sample_size_design_type")
        )
        clinical_trial_infos = []
        sample_size_parameter_evidence = {}
        eligibility_evidence = []
        sample_size_parameter_fields = self._missing_sample_size_parameter_fields(parsed)
        needs_ct_evidence = fields_to_enrich or needs_sample_size_design
        needs_ct_evidence = needs_ct_evidence or bool(sample_size_parameter_fields)
        if needs_ct_evidence and parsed.get("disease") and parsed.get("drug_or_intervention"):
            clinical_trial_infos = self.ct.fetch_trial_info(
                disease_name=parsed["disease"],
                drug_name=parsed["drug_or_intervention"],
                max_results=50,
                phase=None,
            )
            sample_size_parameter_evidence = self.ct.fetch_sample_size_evidence(
                disease_name=parsed["disease"],
                drug_name=parsed["drug_or_intervention"],
                max_results=50,
                phase=None,
            )
            parsed = self._apply_sample_size_parameter_evidence(
                parsed=parsed,
                evidence=sample_size_parameter_evidence,
                fields_to_fill=sample_size_parameter_fields,
            )
        if fields_to_enrich and clinical_trial_infos:
            parsed = self._enrich_missing_design_fields(
                parsed=parsed,
                user_input=user_input,
                clinical_trial_infos=clinical_trial_infos,
                fields_to_enrich=fields_to_enrich,
            )
        if needs_sample_size_design:
            parsed = self._enrich_sample_size_design_type(
                parsed=parsed,
                user_input=user_input,
                clinical_trial_infos=clinical_trial_infos,
            )
        if sample_size_parameter_evidence:
            parsed = self._apply_sample_size_parameter_evidence(
                parsed=parsed,
                evidence=sample_size_parameter_evidence,
                fields_to_fill=self._missing_sample_size_parameter_fields(parsed),
            )
        parsed = self._recommend_missing_continuous_parameters(
            parsed=parsed,
            user_input=user_input,
            clinical_trial_infos=clinical_trial_infos,
            sample_size_parameter_evidence=sample_size_parameter_evidence,
        )
        if parsed.get("disease") and parsed.get("drug_or_intervention"):
            parsed["eligibility_rules"] = self._summarize_eligibility_rules_by_phase(
                parsed
            )
        logger.info("Final parsed and enriched parameters: %s", parsed)

        # Step 2: Convert to SampleSizeParams
        params = self._to_params(parsed)
        logger.info("Computed SampleSizeParams: design=%s, endpoint=%s, alpha=%s, power=%s, "
                     "delta=%s, sigma=%s, dropout=%s, allocation=%s, sided=%s",
                     params.study_design.value, params.endpoint_type.value,
                     params.alpha, params.power, params.delta, params.sigma,
                     params.dropout_rate, params.allocation_ratio, params.sided.value)

        # Step 3: Validate
        warnings = self._validate(params, parsed)
        if warnings:
            logger.warning("Validation warnings: %s", warnings)

        # Step 4: Calculate via configured R package
        result = self._calculate_sample_size_with_r(params, parsed)
        result.warnings.extend(warnings)

        # Step 5: Format output
        endpoint_label = parsed.get("endpoint", "Not specified")
        output_parts = []

        # Header
        output_parts.append("")
        output_parts.append("╔" + "═" * 58 + "╗")
        output_parts.append("║" + "  Clinical Trial Sample Size Calculator".center(58) + "║")
        output_parts.append("╠" + "═" * 58 + "╣")
        disease = parsed.get("disease") or "Not specified"
        drug = parsed.get("drug_or_intervention") or "Not specified"
        output_parts.append(f"║  Disease:      {disease[:40]:<40}║")
        output_parts.append(f"║  Intervention: {drug[:40]:<40}║")
        therapeutic = parsed.get("therapeutic_area") or "Not identified"
        output_parts.append(f"║  Ther. Area:   {therapeutic[:40]:<40}║")
        method = parsed.get("_method", "N/A")
        output_parts.append(f"║  Parse Method: {method:<40}║")
        sample_size_design = parsed.get("sample_size_design_type") or "fixed_sample_size"
        sample_size_design_display = SAMPLE_SIZE_DESIGN_METHODS.get(
            sample_size_design, {}
        ).get("display", sample_size_design)
        output_parts.append(f"║  SS Design:    {sample_size_design_display[:40]:<40}║")
        output_parts.append("╚" + "═" * 58 + "╝")

        # Parameter table
        output_parts.append(_format_param_table(params, endpoint_label))

        # Results
        output_parts.append(_format_result(result, endpoint_label))

        # Patient eligibility rules
        eligibility_output = _format_eligibility_rules(parsed)
        if eligibility_output:
            output_parts.append(eligibility_output)

        # Assumptions
        output_parts.append(_format_assumptions(parsed))

        output_parts.append("")
        return "\n".join(output_parts)

    def run_sensitivity(
        self,
        user_input: str,
        vary_param: str,
        vary_values: List[float],
    ) -> Dict[str, Any]:
        """
        Sensitivity analysis is no longer implemented in Python formulas.
        """
        raise NotImplementedError(
            "Sensitivity analysis should be implemented through the selected R package."
        )

    # ── Internal methods ──

    def _parse(self, user_input: str) -> Dict[str, Any]:
        """Parse user input using LLM."""
        logger.info("Parsing user input: %s", user_input)
        parsed = self.reasoner.parse(user_input)
        logger.info("Raw parsed result: %s", parsed)
        return parsed

    @staticmethod
    def _is_missing_value(value: Any) -> bool:
        """Return True for None, empty strings, and common LLM null-like strings."""
        if value is None:
            return True
        if isinstance(value, str):
            return value.strip().lower() in {
                "",
                "null",
                "none",
                "n/a",
                "na",
                "not specified",
                "no specified",
                "unknown",
            }
        return False

    def _missing_design_fields(self, parsed: Dict[str, Any]) -> List[str]:
        """Find design fields that should be completed from ClinicalTrials.gov evidence."""
        fields = ["phase", "trial_objective", "endpoint", "endpoint_type", "study_design"]
        return [field for field in fields if self._is_missing_value(parsed.get(field))]

    def _missing_sample_size_parameter_fields(self, parsed: Dict[str, Any]) -> List[str]:
        """Find sample-size inputs where CT.gov evidence may be useful."""
        parameters = parsed.get("parameters", {}) or {}
        fields = [
            "alpha",
            "sided",
            "power",
            "allocation_ratio",
            "effect_size",
            "dropout_rate",
        ]
        return [field for field in fields if self._is_missing_value(parameters.get(field))]

    def _apply_sample_size_parameter_evidence(
        self,
        parsed: Dict[str, Any],
        evidence: Dict[str, Any],
        fields_to_fill: List[str],
    ) -> Dict[str, Any]:
        """
        Attach CT.gov parameter evidence and conservatively fill usable missing inputs.

        alpha/power are deliberately not auto-filled from CT.gov because they are
        weakly structured or inferred from analysis outputs rather than design assumptions.
        """
        if not evidence:
            return parsed

        evidence_payload = {
            key: evidence.get(key)
            for key in [
                "alpha",
                "sidedness",
                "power",
                "allocation_ratio",
                "effect_size",
                "dropout_rate",
            ]
            if evidence.get(key)
        }
        if evidence_payload:
            parsed["sample_size_parameter_evidence"] = evidence_payload

        parameters = parsed.setdefault("parameters", {})

        if "sided" in fields_to_fill and evidence.get("sidedness"):
            parameters["sided"] = evidence["sidedness"].get("value")

        if "allocation_ratio" in fields_to_fill and evidence.get("allocation_ratio"):
            parameters["allocation_ratio"] = evidence["allocation_ratio"].get("value")

        if "dropout_rate" in fields_to_fill and evidence.get("dropout_rate"):
            parameters["dropout_rate"] = evidence["dropout_rate"].get("value")

        effect_evidence = evidence.get("effect_size")
        endpoint_type = self._normalize_endpoint_type_value(
            parameters.get("endpoint_type") or parsed.get("endpoint_type") or ""
        )
        if "effect_size" in fields_to_fill and effect_evidence:
            effect_type = effect_evidence.get("type")
            effect_value = effect_evidence.get("value")
            if endpoint_type == "time_to_event" and effect_type == "hazard_ratio":
                if self._is_missing_value(parameters.get("hazard_ratio")):
                    parameters["hazard_ratio"] = effect_value
            elif endpoint_type == "continuous" and effect_type == "mean_difference":
                if self._is_missing_value(parameters.get("delta")):
                    parameters["delta"] = abs(effect_value)
            elif endpoint_type == "continuous" and effect_type in {
                "standardized_mean_difference",
                "cohens_d",
            }:
                parameters["effect_size"] = abs(effect_value)

        parsed["parameters"] = parameters
        return parsed

    def _recommend_missing_continuous_parameters(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
        sample_size_parameter_evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ask the LLM to recommend continuous effect inputs still missing after evidence."""
        missing_fields = self._missing_continuous_effect_fields(parsed)
        if not missing_fields:
            return parsed

        recommendation = self._llm_recommend_continuous_parameters(
            parsed=parsed,
            user_input=user_input,
            clinical_trial_infos=clinical_trial_infos,
            sample_size_parameter_evidence=sample_size_parameter_evidence,
            missing_fields=missing_fields,
        )
        if not recommendation:
            return parsed

        parameters = parsed.setdefault("parameters", {})
        applied: Dict[str, Dict[str, Any]] = {}

        effect_size = self._coerce_float(recommendation.get("effect_size"))
        if (
            ("effect_size_or_delta" in missing_fields or "sigma" in missing_fields)
            and self._is_missing_value(parameters.get("effect_size"))
            and effect_size is not None
            and effect_size > 0
        ):
            parameters["effect_size"] = abs(effect_size)
            applied["effect_size"] = {
                "value": parameters["effect_size"],
                "confidence": recommendation.get("confidence", "low"),
                "rationale": recommendation.get(
                    "rationale", "Recommended by LLM from available design context."
                ),
                "source": "llm_recommendation",
            }

        delta = self._coerce_float(recommendation.get("delta"))
        sigma = self._coerce_float(recommendation.get("sigma"))
        current_delta = self._coerce_float(parameters.get("delta"))
        current_effect_size = self._coerce_float(parameters.get("effect_size"))
        if (
            "effect_size_or_delta" in missing_fields
            and not applied
            and self._is_missing_value(parameters.get("delta"))
            and delta is not None
            and delta > 0
        ):
            parameters["delta"] = abs(delta)
            applied["delta"] = {
                "value": parameters["delta"],
                "confidence": recommendation.get("confidence", "low"),
                "rationale": recommendation.get(
                    "rationale", "Recommended by LLM from available design context."
                ),
                "source": "llm_recommendation",
            }

        if sigma is None:
            planning_delta = current_delta or self._coerce_float(parameters.get("delta")) or delta
            planning_effect_size = (
                current_effect_size
                or self._coerce_float(parameters.get("effect_size"))
                or effect_size
            )
            if (
                planning_delta is not None
                and planning_delta > 0
                and planning_effect_size is not None
                and planning_effect_size > 0
            ):
                sigma = abs(planning_delta / planning_effect_size)

        if (
            "sigma" in missing_fields
            and self._is_missing_value(parameters.get("sigma"))
            and sigma is not None
            and sigma > 0
        ):
            parameters["sigma"] = abs(sigma)
            applied["sigma"] = {
                "value": parameters["sigma"],
                "confidence": recommendation.get("confidence", "low"),
                "rationale": recommendation.get(
                    "rationale", "Recommended by LLM from available design context."
                ),
                "source": "llm_recommendation",
            }

        if applied:
            parsed["parameters"] = parameters
            parsed.setdefault("sample_size_parameter_recommendations", {}).update(applied)
            assumptions = parsed.setdefault("assumptions", {})
            assumptions["effect_size_source"] = "LLM recommendation"
            if "sigma" in applied:
                assumptions["variability_source"] = "LLM recommendation"
            assumptions["confidence"] = recommendation.get("confidence", "low")

        return parsed

    def _missing_continuous_effect_fields(self, parsed: Dict[str, Any]) -> List[str]:
        """Return missing continuous effect inputs that should be recommended by LLM."""
        parameters = parsed.get("parameters", {}) or {}
        endpoint_type = self._normalize_endpoint_type_value(
            parameters.get("endpoint_type") or parsed.get("endpoint_type") or ""
        )
        if endpoint_type != "continuous":
            return []

        missing_fields: List[str] = []
        effect_size_missing = self._is_missing_value(parameters.get("effect_size"))
        delta_missing = self._is_missing_value(parameters.get("delta"))
        sigma_missing = self._is_missing_value(parameters.get("sigma"))

        if effect_size_missing and delta_missing:
            missing_fields.append("effect_size_or_delta")
        if sigma_missing:
            missing_fields.append("sigma")
        return missing_fields

    def _llm_recommend_continuous_parameters(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
        sample_size_parameter_evidence: Dict[str, Any],
        missing_fields: List[str],
    ) -> Dict[str, Any]:
        """Ask LLM for conservative continuous endpoint parameter recommendations."""
        if self.config.dry_run or not self.reasoner.client:
            return {}

        ct_summary = (
            self._summarize_clinical_trial_infos(clinical_trial_infos, max_examples=15)
            if clinical_trial_infos
            else {}
        )
        prompt = f"""
You are a clinical trial statistician helping choose inputs for sample size calculation.
The user did not provide some continuous endpoint effect parameters, and CT.gov evidence did not provide usable values.
Recommend conservative, defensible planning assumptions from the available context.

Missing fields:
{missing_fields}

User request:
{user_input}

Current parsed fields and parameters:
{json.dumps(parsed, ensure_ascii=False, default=str)}

ClinicalTrials.gov design summary, if available:
{json.dumps(ct_summary, ensure_ascii=False, indent=2)}

CT.gov parameter evidence, if available:
{json.dumps(sample_size_parameter_evidence, ensure_ascii=False, indent=2, default=str)}

Return ONLY JSON:
{{
  "effect_size": 0.3,
  "delta": null,
  "sigma": null,
  "confidence": "low | medium",
  "rationale": "concise rationale for the recommended planning assumption"
}}

Rules:
- For continuous endpoints, sigma must not be null. If "sigma" is in Missing fields, return a positive sigma.
- If sigma is missing and you recommend/use effect_size, also return sigma when possible.
- If delta and effect_size are both available but sigma is unclear, sigma may be derived as abs(delta / effect_size).
- Prefer a standardized effect_size when endpoint units and variability are unclear, but do not use it as a substitute for sigma.
- Use delta and sigma only when the endpoint scale makes both values defensible.
- Do not return zero or negative values.
- Use null for values you do not recommend.
- These are planning assumptions, not observed CT.gov evidence; keep confidence low unless the context is unusually specific.
"""
        try:
            response = self.reasoner.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            logger.warning("Continuous parameter LLM recommendation failed: %s", exc)
            return {}

    @staticmethod
    def _coerce_float(value: Any) -> Optional[float]:
        """Convert numeric-looking LLM values to float."""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            value = value.strip()
            if not value or value.lower() in {"null", "none", "n/a", "na"}:
                return None
            try:
                return float(value)
            except ValueError:
                return None
        return None

    def _enrich_missing_design_fields(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
        fields_to_enrich: List[str],
    ) -> Dict[str, Any]:
        """Use ClinicalTrials.gov evidence and the LLM to complete missing design fields."""
        if not clinical_trial_infos:
            logger.info("No ClinicalTrials.gov records found; skipping design-field enrichment.")
            return parsed

        llm_suggestion = self._llm_select_design_fields(
            parsed=parsed,
            user_input=user_input,
            clinical_trial_infos=clinical_trial_infos,
            fields_to_enrich=fields_to_enrich,
        )
        if not llm_suggestion:
            llm_suggestion = self._fallback_select_design_fields(
                clinical_trial_infos=clinical_trial_infos,
                fields_to_enrich=fields_to_enrich,
            )

        for field in fields_to_enrich:
            value = llm_suggestion.get(field)
            if not self._is_missing_value(value):
                parsed[field] = self._normalize_design_field(field, value)

        if self._is_missing_value(parsed.get("study_design")) and not self._is_missing_value(
            parsed.get("trial_objective")
        ):
            inferred_design = self._study_design_from_trial_objective(
                parsed.get("trial_objective")
            )
            if inferred_design:
                parsed["study_design"] = inferred_design

        rationale = llm_suggestion.get("rationale")
        if rationale:
            existing_rationale = parsed.get("rationale") or ""
            parsed["rationale"] = (
                f"{existing_rationale} CT.gov enrichment: {rationale}".strip()
                if existing_rationale
                else f"CT.gov enrichment: {rationale}"
            )

        parsed["_ct_enriched_fields"] = [
            field for field in fields_to_enrich if not self._is_missing_value(parsed.get(field))
        ]
        logger.info("CT.gov enriched fields: %s", parsed["_ct_enriched_fields"])
        return parsed

    @staticmethod
    def _study_design_from_trial_objective(trial_objective: Any) -> Optional[str]:
        """Map trial objective terms to calculator-supported study design values."""
        if not isinstance(trial_objective, str):
            return None

        objective = trial_objective.lower().replace("-", "_").replace(" ", "_")
        if "non" in objective and "infer" in objective:
            return "non_inferiority"
        if "equivalence" in objective or "equivalent" in objective:
            return "equivalence"
        if "superiority" in objective or "superior" in objective:
            return "superiority"
        return None

    def _extract_sample_size_design_type_evidence(
        self,
        user_input: str,
    ) -> Optional[Dict[str, str]]:
        """Extract explicit sample-size design type evidence from user input."""
        text = user_input.lower()
        patterns = [
            (
                "group_sequential",
                [
                    "group sequential",
                    "成组序贯",
                    "中期分析",
                    "interim analysis",
                    "early stopping",
                    "早停",
                    "futility",
                    "疗效早停",
                    "无效性",
                    "alpha spending",
                    "information fraction",
                ],
            ),
            (
                "sample_size_re_estimation",
                [
                    "sample size re-estimation",
                    "sample size reestimation",
                    "样本量重估",
                    "样本量再估计",
                    "ssr",
                    "conditional power",
                    "blinded re-estimation",
                    "unblinded re-estimation",
                    "方差重估",
                    "事件率重估",
                ],
            ),
            (
                "adaptive",
                [
                    "adaptive design",
                    "自适应",
                    "adaptive randomization",
                    "platform trial",
                    "平台试验",
                    "basket trial",
                    "umbrella trial",
                    "seamless",
                    "multi-arm multi-stage",
                    "mams",
                ],
            ),
            (
                "fixed_sample_size",
                [
                    "fixed sample size",
                    "固定样本量",
                    "no interim",
                    "无中期",
                    "不做中期",
                ],
            ),
        ]

        for sample_size_design_type, keywords in patterns:
            for keyword in keywords:
                if keyword in text:
                    return {
                        "sample_size_design_type": sample_size_design_type,
                        "evidence": f"User input contains '{keyword}'.",
                    }
        return None

    def _enrich_sample_size_design_type(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Infer sample-size design type from CT.gov evidence with LLM when possible."""
        if not self._is_missing_value(parsed.get("sample_size_design_type")):
            return parsed

        llm_suggestion = self._llm_select_sample_size_design_type(
            parsed=parsed,
            user_input=user_input,
            clinical_trial_infos=clinical_trial_infos,
        )
        if llm_suggestion:
            design_type = self._normalize_sample_size_design_type(
                llm_suggestion.get("sample_size_design_type")
            )
            if design_type:
                parsed["sample_size_design_type"] = design_type
                parsed["sample_size_design_evidence"] = llm_suggestion.get(
                    "evidence", "Selected by LLM from ClinicalTrials.gov evidence."
                )
                return parsed

        fallback_design = self._fallback_sample_size_design_type(parsed)
        parsed["sample_size_design_type"] = fallback_design
        parsed["sample_size_design_evidence"] = (
            "No explicit user or CT.gov evidence found; defaulted conservatively."
        )
        return parsed

    def _llm_select_sample_size_design_type(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Ask LLM to infer sample-size design type from CT.gov summaries."""
        if self.config.dry_run or not self.reasoner.client or not clinical_trial_infos:
            return {}

        evidence = self._summarize_clinical_trial_infos(clinical_trial_infos)
        prompt = f"""
You are a clinical trial statistician. Decide the sample-size design type for the planned study.
Use the user's request and ClinicalTrials.gov summaries as evidence. If the evidence does not support
an adaptive/group-sequential/re-estimation design, choose fixed_sample_size.

Allowed sample_size_design_type values:
- fixed_sample_size
- group_sequential
- sample_size_re_estimation
- adaptive

Decision heuristics:
- Choose group_sequential when evidence suggests interim analysis, early stopping, futility, alpha spending, or long event-driven phase 3 outcomes.
- Choose sample_size_re_estimation when evidence suggests uncertain variance/event rate, conditional power, or explicit re-estimation.
- Choose adaptive when evidence suggests multi-arm multi-stage, platform/basket/umbrella, adaptive randomization, dose selection, or seamless phase 2/3.
- Otherwise choose fixed_sample_size.

User request:
{user_input}

Parsed fields:
{json.dumps(parsed, ensure_ascii=False, default=str)}

ClinicalTrials.gov evidence summary:
{json.dumps(evidence, ensure_ascii=False, indent=2)}

Return ONLY JSON:
{{
  "sample_size_design_type": "fixed_sample_size | group_sequential | sample_size_re_estimation | adaptive",
  "evidence": "concise evidence statement"
}}
"""
        try:
            response = self.reasoner.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            logger.warning("Sample-size design LLM enrichment failed: %s", exc)
            return {}

    @staticmethod
    def _normalize_sample_size_design_type(value: Any) -> Optional[str]:
        """Normalize sample-size design type values to internal enum-like strings."""
        if not isinstance(value, str):
            return None
        value_norm = value.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "fixed": "fixed_sample_size",
            "fixed_design": "fixed_sample_size",
            "fixed_sample_size_design": "fixed_sample_size",
            "group_sequential_design": "group_sequential",
            "sequential": "group_sequential",
            "sample_size_reestimation": "sample_size_re_estimation",
            "sample_size_re_estimation_design": "sample_size_re_estimation",
            "ssr": "sample_size_re_estimation",
            "adaptive_design": "adaptive",
        }
        value_norm = aliases.get(value_norm, value_norm)
        if value_norm in SAMPLE_SIZE_DESIGN_METHODS:
            return value_norm
        return None

    @staticmethod
    def _fallback_sample_size_design_type(parsed: Dict[str, Any]) -> str:
        """Conservative fallback when neither user evidence nor LLM evidence is available."""
        phase = str(parsed.get("phase") or "").lower()
        endpoint_type = ClinicalTrialAgent._normalize_endpoint_type_value(
            parsed.get("endpoint_type") or ""
        )
        endpoint = str(parsed.get("endpoint") or "").lower()

        if "phase3" in phase.replace(" ", "") and endpoint_type == "time_to_event":
            return "group_sequential"
        if endpoint_type == "time_to_event" and any(
            keyword in endpoint for keyword in ["survival", "pfs", "os", "mace"]
        ):
            return "group_sequential"
        return "fixed_sample_size"

    def _llm_select_design_fields(
        self,
        parsed: Dict[str, Any],
        user_input: str,
        clinical_trial_infos: List[Dict[str, Any]],
        fields_to_enrich: List[str],
    ) -> Dict[str, Any]:
        """Ask the configured LLM to choose missing fields from CT.gov summaries."""
        if self.config.dry_run or not self.reasoner.client:
            return {}

        evidence = self._summarize_clinical_trial_infos(clinical_trial_infos)
        prompt = f"""
You are a clinical trial design expert. The user's original request and initial parsed fields are below.
Some fields are missing. Use ONLY the provided ClinicalTrials.gov summaries as evidence to choose the most appropriate missing values.

Original user request:
{user_input}

Initial parsed fields:
{json.dumps(parsed, ensure_ascii=False, default=str)}

Missing fields to complete:
{fields_to_enrich}

ClinicalTrials.gov evidence summary:
{json.dumps(evidence, ensure_ascii=False, indent=2)}

Return ONLY a JSON object with these keys:
{{
  "phase": "phase value or null",
  "trial_objective": "superiority, non_inferiority, equivalence, safety_feasibility, or null",
  "endpoint": "selected endpoint name or null",
  "endpoint_type": "continuous, binary, time_to_event, or null",
  "study_design": "superiority, non_inferiority, equivalence, or null",
  "rationale": "one concise sentence explaining the evidence"
}}

Rules:
- Do not invent values absent from the evidence.
- Preserve null for fields that cannot be supported by ClinicalTrials.gov evidence.
- If trial_objective is SUPERIORITY, set study_design to superiority when study_design is missing.
- Prefer primary efficacy endpoints over safety endpoints unless the evidence is phase 1/safety-focused.
"""
        try:
            response = self.reasoner.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            logger.warning("CT.gov LLM enrichment failed: %s", exc)
            return {}

    @staticmethod
    def _summarize_clinical_trial_infos(
        clinical_trial_infos: List[Dict[str, Any]],
        max_examples: int = 30,
    ) -> Dict[str, Any]:
        """Compress CT.gov rows so the enrichment prompt stays small and evidence-focused."""
        non_empty = {
            "phase": Counter(),
            "trial_objective": Counter(),
            "endpoint_type": Counter(),
            "study_design": Counter(),
            "endpoint": Counter(),
        }
        for info in clinical_trial_infos:
            for field, counter in non_empty.items():
                value = info.get(field)
                if isinstance(value, str) and value.strip():
                    counter[value.strip()] += 1

        examples = []
        seen = set()
        for info in clinical_trial_infos:
            endpoint = info.get("endpoint")
            if not endpoint or endpoint in seen:
                continue
            seen.add(endpoint)
            examples.append(
                {
                    "phase": info.get("phase"),
                    "trial_objective": info.get("trial_objective"),
                    "endpoint": endpoint,
                    "endpoint_type": info.get("endpoint_type"),
                    "study_design": info.get("study_design"),
                }
            )
            if len(examples) >= max_examples:
                break

        return {
            "total_endpoint_records": len(clinical_trial_infos),
            "top_phases": non_empty["phase"].most_common(10),
            "top_trial_objectives": non_empty["trial_objective"].most_common(10),
            "top_endpoint_types": non_empty["endpoint_type"].most_common(10),
            "top_study_designs": non_empty["study_design"].most_common(10),
            "top_endpoints": non_empty["endpoint"].most_common(20),
            "examples": examples,
        }

    def _normalize_phase_name(self, value: Any) -> Optional[str]:
        """Normalize phase labels to PHASE1/2/3; exclude PHASE4."""
        phase_text = re.sub(r"[^A-Z0-9]", "", str(value or "").upper())
        if phase_text in {"EARLYPHASE1", "PHASE1", "PHASEI"}:
            return "PHASE1"
        if phase_text in {"PHASE2", "PHASEII"}:
            return "PHASE2"
        if phase_text in {"PHASE3", "PHASEIII"}:
            return "PHASE3"
        return None

    def _resolve_target_phases(self, parsed: Dict[str, Any]) -> List[str]:
        """Resolve requested eligibility phases, defaulting to Phase I-III."""
        default_phases = ["PHASE1", "PHASE2", "PHASE3"]
        phase_scope = str(parsed.get("phase_scope") or "").lower()
        if phase_scope in {"all_phases", "unclear"}:
            return default_phases

        raw_target_phases = parsed.get("target_phases") or []
        if isinstance(raw_target_phases, str):
            raw_target_phases = [raw_target_phases]

        target_phases = []
        for phase in raw_target_phases:
            normalized = self._normalize_phase_name(phase)
            if normalized and normalized not in target_phases:
                target_phases.append(normalized)
        if target_phases:
            return target_phases

        normalized_phase = self._normalize_phase_name(parsed.get("phase"))
        if normalized_phase:
            return [normalized_phase]

        return default_phases

    def _should_use_endpoint_filter_for_phase(
        self,
        parsed: Dict[str, Any],
        phase: str,
    ) -> bool:
        """Endpoint filter is phase-specific; Phase I keeps endpoint as context only."""
        if parsed.get("use_endpoint_filter") is not True:
            return False
        endpoint_scope = str(parsed.get("endpoint_scope") or "").lower()
        if endpoint_scope in {"unclear", "all_endpoints"}:
            return False
        if phase == "PHASE1":
            return False
        return phase in {"PHASE2", "PHASE3"} and endpoint_scope in {
            "specific_endpoint",
            "multiple_endpoints",
        }

    def _summarize_eligibility_rules_by_phase(
        self,
        parsed: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fetch and summarize eligibility evidence separately for each target phase."""
        target_phases = self._resolve_target_phases(parsed)
        rules_by_phase = {}

        for phase in target_phases:
            phase_parsed = copy.deepcopy(parsed)
            phase_parsed["phase"] = phase
            phase_parsed["current_phase"] = phase
            phase_parsed["target_phases"] = target_phases

            use_filter = self._should_use_endpoint_filter_for_phase(parsed, phase)
            strength = parsed.get("endpoint_filter_strength", "none") or "none"
            if parsed.get("endpoint_scope") == "multiple_endpoints":
                strength = "loose"
            phase_parsed["use_endpoint_filter"] = use_filter
            phase_parsed["endpoint_filter_strength"] = strength if use_filter else "none"

            eligibility_evidence = self.ct.fetch_eligibility_evidence(
                disease_name=parsed["disease"],
                drug_name=parsed["drug_or_intervention"],
                max_results=50,
                phase=phase,
                include_phase_agnostic=True,
                endpoint_candidates=parsed.get("endpoint_candidates", []),
                use_endpoint_filter=use_filter,
                endpoint_filter_keywords=parsed.get("endpoint_filter_keywords", []),
                endpoint_filter_strength=strength,
            )

            if not eligibility_evidence:
                rules_by_phase[phase] = {
                    "status": "no_evidence",
                    "summary_text": (
                        "No eligible ClinicalTrials.gov eligibility evidence was found "
                        "for this phase after phase and endpoint filtering."
                    ),
                    "current_phase": phase,
                    "n_trials_used": 0,
                    "endpoint_filter_enabled": use_filter,
                    "endpoint_filter_strength": strength if use_filter else "none",
                    "evidence_summary": {
                        "n_trials_used": 0,
                        "source": "ClinicalTrials.gov eligibility and population fields",
                        "notes": "No evidence after phase and endpoint filtering.",
                    },
                }
                continue

            phase_rules = self._summarize_eligibility_rules(
                parsed=phase_parsed,
                eligibility_evidence=eligibility_evidence,
            )
            phase_rules["current_phase"] = phase
            phase_rules["n_trials_used"] = (
                phase_rules.get("evidence_summary", {}).get("n_trials_used")
                or len(eligibility_evidence)
            )
            phase_rules["endpoint_filter_enabled"] = use_filter
            phase_rules["endpoint_filter_strength"] = strength if use_filter else "none"
            rules_by_phase[phase] = phase_rules

        n_trials_used = sum(
            int((rules_by_phase.get(phase) or {}).get("n_trials_used") or 0)
            for phase in target_phases
        )
        statuses = [
            (rules_by_phase.get(phase) or {}).get("status", "no_evidence")
            for phase in target_phases
        ]
        if statuses and all(status == "success" for status in statuses):
            status = "success"
        elif statuses and all(status == "no_evidence" for status in statuses):
            status = "no_evidence"
        else:
            status = "partial_success"

        return {
            "status": status,
            "summary_text": self._format_eligibility_rules_by_phase(
                rules_by_phase=rules_by_phase,
                target_phases=target_phases,
            ),
            "by_phase": rules_by_phase,
            "target_phases": target_phases,
            "n_phases": len(target_phases),
            "n_trials_used": n_trials_used,
        }

    def _format_eligibility_rules_by_phase(
        self,
        rules_by_phase: Dict[str, Dict[str, Any]],
        target_phases: List[str],
    ) -> str:
        """Combine phase-specific eligibility summaries for the existing output slot."""
        phase_labels = {
            "PHASE1": "Phase I",
            "PHASE2": "Phase II",
            "PHASE3": "Phase III",
        }
        sections = []
        for phase in target_phases:
            phase_rules = rules_by_phase.get(phase) or {}
            n_trials = phase_rules.get("n_trials_used")
            if n_trials is None:
                n_trials = (
                    phase_rules.get("evidence_summary", {}).get("n_trials_used", 0)
                )
            endpoint_filter = (
                "enabled" if phase_rules.get("endpoint_filter_enabled") else "disabled"
            )
            summary_text = (
                phase_rules.get("summary_text")
                or phase_rules.get("message")
                or (
                    "No eligible ClinicalTrials.gov eligibility evidence was found "
                    "for this phase after phase and endpoint filtering."
                )
            )
            label = phase_labels.get(phase, phase)
            sections.append(
                "\n".join(
                    [
                        "==============================",
                        f"{label} Patient Enrollment Criteria",
                        "==============================",
                        f"Evidence used: n = {n_trials}",
                        f"Endpoint filtering: {endpoint_filter}",
                        str(summary_text).strip(),
                    ]
                )
            )
        return "\n\n".join(sections)

    def _summarize_eligibility_rules(
        self,
        parsed: Dict[str, Any],
        eligibility_evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Summarize CT.gov eligibility evidence using batch summaries and a final synthesis."""
        if not eligibility_evidence:
            return self._empty_eligibility_rules(
                message="No ClinicalTrials.gov eligibility evidence was found for the parsed disease and intervention.",
                n_trials=0,
            )

        if self.config.dry_run or not self.reasoner.client:
            return self._empty_eligibility_rules(
                message="Eligibility evidence was found, but LLM summarization is unavailable.",
                n_trials=len(eligibility_evidence),
                status="llm_unavailable",
            )

        batch_size = 10
        batches = self._split_eligibility_evidence_batches(
            eligibility_evidence,
            batch_size=batch_size,
        )

        batch_summaries = []
        successful_batch_summaries = []

        for batch_index, batch in enumerate(batches, start=1):
            batch_summary = self._llm_summarize_eligibility_batch(
                parsed=parsed,
                batch_evidence=batch,
                batch_index=batch_index,
                total_batches=len(batches),
            )
            if batch_summary:
                batch_summaries.append(batch_summary)
                if batch_summary.get("status") == "success" and batch_summary.get("summary_text"):
                    successful_batch_summaries.append(batch_summary)
            else:
                batch_summaries.append(
                    {
                        "status": "llm_failed",
                        "batch_index": batch_index,
                        "n_trials": len(batch),
                        "nct_ids": [
                            record.get("nct_id")
                            for record in batch
                            if record.get("nct_id")
                        ],
                        "summary_text": "",
                    }
                )

        if not successful_batch_summaries:
            return self._empty_eligibility_rules(
                message="Eligibility evidence was found, but all batch-level LLM summarization calls failed.",
                n_trials=len(eligibility_evidence),
                status="llm_failed",
            )

        final_summary = self._llm_summarize_eligibility_final(
            parsed=parsed,
            batch_summaries=successful_batch_summaries,
            n_trials_used=len(eligibility_evidence),
            batch_size=batch_size,
        )

        if not final_summary:
            return self._empty_eligibility_rules(
                message="Batch summaries were generated, but final eligibility synthesis failed.",
                n_trials=len(eligibility_evidence),
                status="llm_failed",
            )

        failed_batches = len(batch_summaries) - len(successful_batch_summaries)
        status = "success" if failed_batches == 0 else "partial_success"

        return {
            "status": status,
            "summary_text": final_summary,
            "batch_summaries": batch_summaries,
            "evidence_summary": {
                "n_trials_used": len(eligibility_evidence),
                "n_batches": len(batch_summaries),
                "n_successful_batches": len(successful_batch_summaries),
                "batch_size": batch_size,
                "source": "ClinicalTrials.gov eligibility and population fields",
                "notes": (
                    f"{failed_batches} batch-level summarization call(s) failed."
                    if failed_batches
                    else ""
                ),
            },
        }

    @staticmethod
    def _split_eligibility_evidence_batches(
        eligibility_evidence: List[Dict[str, Any]],
        batch_size: int = 10,
    ) -> List[List[Dict[str, Any]]]:
        """Split eligibility evidence into fixed-size batches."""
        if batch_size <= 0:
            batch_size = 10

        return [
            eligibility_evidence[start : start + batch_size]
            for start in range(0, len(eligibility_evidence), batch_size)
        ]

    def _llm_summarize_eligibility_batch(
        self,
        parsed: Dict[str, Any],
        batch_evidence: List[Dict[str, Any]],
        batch_index: int,
        total_batches: int,
    ) -> Dict[str, Any]:
        """Ask LLM to summarize one batch of eligibility evidence as plain text."""
        eligibility_summary = self._summarize_eligibility_evidence(
            batch_evidence,
            max_examples=len(batch_evidence),
            criteria_char_limit=800,
        )

        trial_context = {
            "disease": parsed.get("disease"),
            "therapeutic_area": parsed.get("therapeutic_area"),
            "drug_or_intervention": parsed.get("drug_or_intervention"),
            "endpoint": parsed.get("endpoint"),
            "endpoint_type": parsed.get("endpoint_type"),
            "phase": parsed.get("phase"),
            "current_phase": parsed.get("current_phase"),
            "phase_scope": parsed.get("phase_scope"),
            "target_phases": parsed.get("target_phases"),
            "endpoint_scope": parsed.get("endpoint_scope"),
            "endpoint_candidates": parsed.get("endpoint_candidates"),
            "use_endpoint_filter": parsed.get("use_endpoint_filter"),
            "endpoint_filter_strength": parsed.get("endpoint_filter_strength"),
            "study_design": parsed.get("study_design"),
            "sample_size_design_type": parsed.get("sample_size_design_type"),
        }

        prompt = ELIGIBILITY_BATCH_SUMMARY_USER_PROMPT_TEMPLATE.format(
            trial_context=json.dumps(
                trial_context,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            batch_index=batch_index,
            total_batches=total_batches,
            n_trials_in_batch=len(batch_evidence),
            eligibility_evidence=json.dumps(
                eligibility_summary,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
        )

        try:
            response = self.reasoner.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": ELIGIBILITY_BATCH_SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
            )
            content = response.choices[0].message.content or ""
            content = content.strip()
            if not content:
                return {}

            return {
                "status": "success",
                "batch_index": batch_index,
                "n_trials": len(batch_evidence),
                "nct_ids": [
                    record.get("nct_id")
                    for record in batch_evidence
                    if record.get("nct_id")
                ],
                "summary_text": content,
            }

        except Exception as exc:
            logger.warning(
                "Eligibility batch LLM summarization failed for batch %s/%s: %s",
                batch_index,
                total_batches,
                exc,
            )
            return {}
    def _llm_summarize_eligibility_final(
        self,
        parsed: Dict[str, Any],
        batch_summaries: List[Dict[str, Any]],
        n_trials_used: int,
        batch_size: int,
    ) -> str:
        """Ask LLM to synthesize batch summaries into the final eligibility report."""
        trial_context = {
            "disease": parsed.get("disease"),
            "therapeutic_area": parsed.get("therapeutic_area"),
            "drug_or_intervention": parsed.get("drug_or_intervention"),
            "endpoint": parsed.get("endpoint"),
            "endpoint_type": parsed.get("endpoint_type"),
            "phase": parsed.get("phase"),
            "current_phase": parsed.get("current_phase"),
            "phase_scope": parsed.get("phase_scope"),
            "target_phases": parsed.get("target_phases"),
            "endpoint_scope": parsed.get("endpoint_scope"),
            "endpoint_candidates": parsed.get("endpoint_candidates"),
            "use_endpoint_filter": parsed.get("use_endpoint_filter"),
            "endpoint_filter_strength": parsed.get("endpoint_filter_strength"),
            "study_design": parsed.get("study_design"),
            "sample_size_design_type": parsed.get("sample_size_design_type"),
        }

        prompt = ELIGIBILITY_FINAL_SUMMARY_USER_PROMPT_TEMPLATE.format(
            trial_context=json.dumps(
                trial_context,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            n_trials_used=n_trials_used,
            batch_summaries=json.dumps(
                batch_summaries,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
        )

        try:
            response = self.reasoner.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": ELIGIBILITY_FINAL_SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
            )
            content = response.choices[0].message.content or ""
            return content.strip()

        except Exception as exc:
            logger.warning(
                "Final eligibility LLM synthesis failed for %s studies with batch_size=%s: %s",
                n_trials_used,
                batch_size,
                exc,
            )
            return ""  
        
    @staticmethod
    def _summarize_eligibility_evidence(
        eligibility_evidence: List[Dict[str, Any]],
        max_examples: int = 10,
        criteria_char_limit: int = 800,
    ) -> Dict[str, Any]:
        """Compress eligibility evidence so the LLM prompt stays evidence-focused."""
        field_counts = {
            "sex": Counter(),
            "minimum_age": Counter(),
            "maximum_age": Counter(),
            "healthy_volunteers": Counter(),
            "std_ages": Counter(),
            "sampling_method": Counter(),
        }

        for record in eligibility_evidence:
            for field in [
                "sex",
                "minimum_age",
                "maximum_age",
                "healthy_volunteers",
                "sampling_method",
            ]:
                value = record.get(field)
                if value is not None and str(value).strip():
                    field_counts[field][str(value).strip()] += 1

            for age_group in record.get("std_ages", []) or []:
                if age_group:
                    field_counts["std_ages"][str(age_group).strip()] += 1

        examples = []
        for record in eligibility_evidence:
            criteria = record.get("eligibility_criteria", "") or ""
            if len(criteria) > criteria_char_limit:
                criteria = criteria[:criteria_char_limit].rstrip() + "..."

            examples.append(
                {
                    "nct_id": record.get("nct_id"),
                    "brief_title": record.get("brief_title"),
                    "conditions": record.get("conditions"),
                    "interventions": record.get("interventions"),
                    "phase": record.get("phase"),
                    "study_design": record.get("study_design"),
                    "enrollment_count": record.get("enrollment_count"),
                    "minimum_age": record.get("minimum_age"),
                    "maximum_age": record.get("maximum_age"),
                    "sex": record.get("sex"),
                    "healthy_volunteers": record.get("healthy_volunteers"),
                    "std_ages": record.get("std_ages"),
                    "study_population": record.get("study_population"),
                    "sampling_method": record.get("sampling_method"),
                    "eligibility_criteria": criteria,
                }
            )
            if len(examples) >= max_examples:
                break

        return {
            "total_trials_with_population_evidence": len(eligibility_evidence),
            "nct_ids": [
                record.get("nct_id")
                for record in eligibility_evidence
                if record.get("nct_id")
            ],
            "field_frequencies": {
                "sex": field_counts["sex"].most_common(10),
                "minimum_age": field_counts["minimum_age"].most_common(10),
                "maximum_age": field_counts["maximum_age"].most_common(10),
                "healthy_volunteers": field_counts["healthy_volunteers"].most_common(10),
                "std_ages": field_counts["std_ages"].most_common(10),
                "sampling_method": field_counts["sampling_method"].most_common(10),
            },
            "examples": examples,
        }

    @staticmethod
    def _empty_eligibility_rules(
        message: str,
        n_trials: int = 0,
        status: str = "no_evidence",
    ) -> Dict[str, Any]:
        """Return a stable empty eligibility rule structure."""
        return {
            "status": status,
            "message": message,
            "target_population_summary": "",
            "inclusion_rules": [],
            "exclusion_rules": [],
            "additional_considerations": [],
            "evidence_summary": {
                "n_trials_used": n_trials,
                "source": "ClinicalTrials.gov eligibility and population fields",
                "notes": message,
            },
        }


    def _fallback_select_design_fields(
        self,
        clinical_trial_infos: List[Dict[str, Any]],
        fields_to_enrich: List[str],
    ) -> Dict[str, Any]:
        """
        Deterministic fallback when no LLM is available.

        This is deliberately conservative: it only fills values that appear directly
        in CT.gov-derived rows and leaves unsupported fields blank.
        """
        suggestion: Dict[str, Any] = {}
        for field in fields_to_enrich:
            values = [
                info.get(field)
                for info in clinical_trial_infos
                if not self._is_missing_value(info.get(field))
            ]
            if values:
                suggestion[field] = Counter(values).most_common(1)[0][0]

        if "study_design" in fields_to_enrich:
            objective = str(suggestion.get("trial_objective") or "").lower()
            if "non" in objective and "infer" in objective:
                suggestion["study_design"] = "non_inferiority"
            elif "equivalence" in objective:
                suggestion["study_design"] = "equivalence"
            elif "superiority" in objective or "superior" in objective:
                suggestion["study_design"] = "superiority"
            else:
                suggestion.pop("study_design", None)

        if suggestion:
            suggestion["rationale"] = "Selected the most frequent non-empty CT.gov-supported values."
        return suggestion

    @staticmethod
    def _normalize_design_field(field: str, value: Any) -> Any:
        """Normalize selected CT.gov/LLM values to calculator-friendly strings."""
        if not isinstance(value, str):
            return value

        value_clean = value.strip()
        value_lower = value_clean.lower().replace("-", "_").replace(" ", "_")

        if field in {"trial_objective", "study_design"}:
            if "non" in value_lower and "infer" in value_lower:
                return "non_inferiority"
            if "equivalence" in value_lower or "equivalent" in value_lower:
                return "equivalence"
            if "superiority" in value_lower or "superior" in value_lower:
                return "superiority"
            if field == "trial_objective" and ("safety" in value_lower or "feasibility" in value_lower):
                return "safety_feasibility"

        if field == "endpoint_type":
            if value_lower in {"time_to_event", "survival", "time_to_event_endpoint"}:
                return "time_to_event"
            if value_lower in {"binary", "dichotomous", "proportion"}:
                return "binary"
            if value_lower in {"continuous", "numeric"}:
                return "continuous"

        return value_clean

    def _calculate_sample_size_with_r(
        self,
        params: SampleSizeParams,
        parsed: Dict[str, Any],
    ) -> RSampleSizeResult:
        """Route sample-size calculation to the configured R package."""
        sample_size_design_type = (
            self._normalize_sample_size_design_type(parsed.get("sample_size_design_type"))
            or "fixed_sample_size"
        )
        method_config = self._select_r_method(
            sample_size_design_type=sample_size_design_type,
            params=params,
        )

        param_errors = self._validate_r_method_params(
            params=params,
            sample_size_design_type=sample_size_design_type,
            method_config=method_config,
        )
        if param_errors:
            return RSampleSizeResult(
                status="error",
                sample_size_design_type=sample_size_design_type,
                r_package=method_config["r_package"],
                r_method=method_config["r_method"],
                error="; ".join(param_errors),
            )

        rscript = shutil.which("Rscript")
        if not rscript:
            return RSampleSizeResult(
                status="error",
                sample_size_design_type=sample_size_design_type,
                r_package=method_config["r_package"],
                r_method=method_config["r_method"],
                error=(
                    "Rscript was not found. Install R and the required package "
                    f"`{method_config['r_package']}` before running sample-size calculation."
                ),
            )

        script = self._build_r_sample_size_script(
            params=params,
            sample_size_design_type=sample_size_design_type,
            method_config=method_config,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "sample_size_calc.R"
            script_path.write_text(script, encoding="utf-8")

            completed = subprocess.run(
                [rscript, str(script_path)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )

        raw_output = (completed.stdout or "").strip()
        if completed.returncode != 0:
            return RSampleSizeResult(
                status="error",
                sample_size_design_type=sample_size_design_type,
                r_package=method_config["r_package"],
                r_method=method_config["r_method"],
                raw_output=raw_output,
                error=(completed.stderr or raw_output or "R calculation failed.").strip(),
            )

        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError:
            return RSampleSizeResult(
                status="error",
                sample_size_design_type=sample_size_design_type,
                r_package=method_config["r_package"],
                r_method=method_config["r_method"],
                raw_output=raw_output,
                error="R calculation did not return valid JSON.",
            )

        return RSampleSizeResult(
            status=payload.get("status", "success"),
            sample_size_design_type=sample_size_design_type,
            r_package=method_config["r_package"],
            r_method=method_config["r_method"],
            n_per_group=payload.get("n_per_group"),
            n_total=payload.get("n_total"),
            events_needed=payload.get("events_needed"),
            raw_output=raw_output,
            error=payload.get("error", ""),
            warnings=payload.get("warnings", []),
        )

    @staticmethod
    def _select_r_method(
        sample_size_design_type: str,
        params: SampleSizeParams,
    ) -> Dict[str, str]:
        """
        Select the R package/method from sample-size design type plus endpoint/objective.

        sample_size_design_type alone is not enough:
        - fixed + continuous/binary + superiority can use pwr
        - fixed + NI/equivalence should use a clinical-trial package
        - group sequential should use gsDesign
        - SSR/adaptive should use rpact
        """
        endpoint_type = params.endpoint_type.value
        objective = params.study_design.value

        if sample_size_design_type == "fixed_sample_size":
            if objective == "superiority" and endpoint_type in {"continuous", "binary"}:
                return R_SAMPLE_SIZE_METHODS["pwr_fixed"]
            return R_SAMPLE_SIZE_METHODS["rpact_fixed"]

        if sample_size_design_type == "group_sequential":
            return R_SAMPLE_SIZE_METHODS["gsdesign_group_sequential"]

        if sample_size_design_type in {"sample_size_re_estimation", "adaptive"}:
            return R_SAMPLE_SIZE_METHODS["rpact_adaptive"]

        return R_SAMPLE_SIZE_METHODS["pwr_fixed"]

    @staticmethod
    def _validate_r_method_params(
        params: SampleSizeParams,
        sample_size_design_type: str,
        method_config: Dict[str, str],
    ) -> List[str]:
        """Validate required inputs for the selected R method before invoking R."""
        errors = []
        endpoint_type = params.endpoint_type
        objective = params.study_design
        r_package = method_config["r_package"]

        if params.alpha is None:
            errors.append("alpha is required")
        if params.power is None:
            errors.append("power is required")

        if endpoint_type == EndpointType.CONTINUOUS:
            if params.effect_size is None and params.delta is None:
                errors.append("continuous endpoint requires effect_size or delta")
            if params.sigma is None:
                errors.append("continuous endpoint requires sigma")
        elif endpoint_type == EndpointType.BINARY:
            if params.p_control is None:
                errors.append("binary endpoint requires p_control")
            if params.p_treatment is None:
                errors.append("binary endpoint requires p_treatment")
        elif endpoint_type == EndpointType.TIME_TO_EVENT:
            if params.hazard_ratio is None:
                errors.append("time_to_event endpoint requires hazard_ratio")

        if objective in {StudyDesign.NON_INFERIORITY, StudyDesign.EQUIVALENCE}:
            if params.margin is None:
                errors.append(f"{objective.value} objective requires margin")

        if r_package == "pwr" and sample_size_design_type != "fixed_sample_size":
            errors.append("pwr is only configured for fixed_sample_size")
        if r_package == "pwr" and endpoint_type == EndpointType.TIME_TO_EVENT:
            errors.append("pwr does not support time_to_event endpoints in this agent")

        return errors

    @staticmethod
    def _r_value(value: Any) -> str:
        """Render a Python value as a safe R literal."""
        if value is None:
            return "NA"
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        return str(value)

    def _build_r_sample_size_script(
        self,
        params: SampleSizeParams,
        sample_size_design_type: str,
        method_config: Dict[str, str],
    ) -> str:
        """Build an R script that calls the configured R package."""
        r_package = method_config["r_package"]
        endpoint_type = params.endpoint_type.value
        sided = params.sided.value
        alternative = "greater" if sided == "one-sided" else "two.sided"
        looks = 3

        values = {
            "r_package": r_package,
            "sample_size_design_type": sample_size_design_type,
            "endpoint_type": endpoint_type,
            "study_design": params.study_design.value,
            "alpha": params.alpha,
            "power": params.power,
            "beta": 1 - params.power,
            "delta": params.delta,
            "sigma": params.sigma,
            "effect_size": params.effect_size,
            "p_control": params.p_control,
            "p_treatment": params.p_treatment,
            "hazard_ratio": params.hazard_ratio,
            "allocation_ratio": params.allocation_ratio,
            "dropout_rate": params.dropout_rate,
            "median_survival_control": params.median_survival_control,
            "accrual_time": params.accrual_time,
            "followup_time": params.followup_time,
            "alternative": alternative,
            "looks": looks,
        }
        rendered = {key: self._r_value(value) for key, value in values.items()}

        return f"""
required_pkg <- {rendered["r_package"]}
if (!requireNamespace(required_pkg, quietly = TRUE)) {{
  stop(paste0("Required R package '", required_pkg, "' is not installed. Install it with install.packages('", required_pkg, "')."))
}}

sample_size_design_type <- {rendered["sample_size_design_type"]}
endpoint_type <- {rendered["endpoint_type"]}
study_design <- {rendered["study_design"]}
alpha <- {rendered["alpha"]}
power <- {rendered["power"]}
beta <- {rendered["beta"]}
delta <- {rendered["delta"]}
sigma <- {rendered["sigma"]}
effect_size <- {rendered["effect_size"]}
p_control <- {rendered["p_control"]}
p_treatment <- {rendered["p_treatment"]}
hazard_ratio <- {rendered["hazard_ratio"]}
allocation_ratio <- {rendered["allocation_ratio"]}
dropout_rate <- {rendered["dropout_rate"]}
median_survival_control <- {rendered["median_survival_control"]}
accrual_time <- {rendered["accrual_time"]}
followup_time <- {rendered["followup_time"]}
alternative <- {rendered["alternative"]}
looks <- {rendered["looks"]}

json_string <- function(status, n_per_group=NA, n_total=NA, events_needed=NA, error="") {{
  as_json_num <- function(x) ifelse(is.na(x), "null", as.character(as.integer(ceiling(x))))
  paste0(
    '{{"status":"', status,
    '","n_per_group":', as_json_num(n_per_group),
    ',"n_total":', as_json_num(n_total),
    ',"events_needed":', as_json_num(events_needed),
    ',"error":', encodeString(error, quote='"'),
    ',"warnings":[]}}'
  )
}}

adjust_dropout <- function(n) {{
  if (is.na(n)) return(NA)
  ceiling(n / (1 - dropout_rate))
}}

result_json <- tryCatch({{
  if (required_pkg == "pwr") {{
    if (endpoint_type == "continuous") {{
      if (!is.na(effect_size)) {{
        d <- abs(effect_size)
      }} else {{
        if (is.na(delta) || is.na(sigma) || sigma == 0) stop("continuous endpoint requires effect_size or delta and sigma")
        d <- abs(delta / sigma)
      }}
      fit <- pwr::pwr.t.test(d=d, sig.level=alpha, power=power, type="two.sample", alternative=alternative)
      n_per_group <- adjust_dropout(fit$n)
      json_string("success", n_per_group=n_per_group, n_total=2*n_per_group)
    }} else if (endpoint_type == "binary") {{
      if (is.na(p_control) || is.na(p_treatment)) stop("binary endpoint requires p_control and p_treatment")
      h <- pwr::ES.h(p_treatment, p_control)
      fit <- pwr::pwr.2p.test(h=h, sig.level=alpha, power=power, alternative=alternative)
      n_per_group <- adjust_dropout(fit$n)
      json_string("success", n_per_group=n_per_group, n_total=2*n_per_group)
    }} else {{
      stop("fixed_sample_size currently supports continuous and binary endpoints through pwr; use group_sequential/rpact for time_to_event")
    }}
  }} else if (required_pkg == "gsDesign") {{
    if (endpoint_type == "time_to_event" && !is.na(hazard_ratio)) {{
      delta_gs <- abs(log(hazard_ratio))
    }} else if (endpoint_type == "continuous" && !is.na(effect_size)) {{
      delta_gs <- abs(effect_size)
    }} else if (endpoint_type == "continuous" && !is.na(delta) && !is.na(sigma) && sigma != 0) {{
      delta_gs <- abs(delta / sigma)
    }} else if (endpoint_type == "binary" && !is.na(p_control) && !is.na(p_treatment)) {{
      delta_gs <- abs(p_treatment - p_control)
    }} else {{
      stop("group sequential design requires hazard_ratio, or delta/sigma, or p_control/p_treatment")
    }}
    fit <- gsDesign::gsDesign(k=looks, test.type=2, alpha=alpha, beta=beta, delta=delta_gs)
    max_info <- max(fit$n.I)
    if (endpoint_type == "time_to_event") {{
      json_string("success", events_needed=max_info)
    }} else {{
      n_per_group <- adjust_dropout(max_info)
      json_string("success", n_per_group=n_per_group, n_total=2*n_per_group)
    }}
  }} else if (required_pkg == "rpact") {{
    if (!requireNamespace("rpact", quietly = TRUE)) stop("Required R package 'rpact' is not installed.")
    k_max <- ifelse(sample_size_design_type == "fixed_sample_size", 1, looks)
    design <- rpact::getDesignGroupSequential(kMax=k_max, alpha=alpha, beta=beta)
    if (endpoint_type == "continuous") {{
      if (!is.na(effect_size)) {{
        fit <- rpact::getSampleSizeMeans(design=design, groups=2, alternative=abs(effect_size), stDev=1)
      }} else {{
        if (is.na(delta) || is.na(sigma)) stop("continuous endpoint requires effect_size or delta and sigma")
        fit <- rpact::getSampleSizeMeans(design=design, groups=2, alternative=abs(delta), stDev=sigma)
      }}
      n_total <- adjust_dropout(max(fit$maxNumberOfSubjects))
      json_string("success", n_per_group=ceiling(n_total/2), n_total=n_total)
    }} else if (endpoint_type == "binary") {{
      if (is.na(p_control) || is.na(p_treatment)) stop("binary endpoint requires p_control and p_treatment")
      fit <- rpact::getSampleSizeRates(design=design, groups=2, pi1=p_treatment, pi2=p_control)
      n_total <- adjust_dropout(max(fit$maxNumberOfSubjects))
      json_string("success", n_per_group=ceiling(n_total/2), n_total=n_total)
    }} else if (endpoint_type == "time_to_event") {{
      if (is.na(hazard_ratio)) stop("time_to_event endpoint requires hazard_ratio")
      fit <- rpact::getSampleSizeSurvival(design=design, hazardRatio=hazard_ratio)
      events_needed <- max(fit$maxNumberOfEvents)
      json_string("success", events_needed=events_needed)
    }} else {{
      stop("unsupported endpoint_type for rpact")
    }}
  }} else {{
    stop(paste0("unsupported R package route: ", required_pkg))
  }}
}}, error=function(e) {{
  json_string("error", error=conditionMessage(e))
}})

cat(result_json)
"""

    def _to_params(self, parsed: Dict[str, Any]) -> SampleSizeParams:
        """Convert parsed dict to SampleSizeParams dataclass."""
        p = parsed.get("parameters", {}) or {}
        logger.debug("Raw parameters dict: %s", p)

        # Study design
        design_map = {
            "superiority": StudyDesign.SUPERIORITY,
            "non_inferiority": StudyDesign.NON_INFERIORITY,
            "non-inferiority": StudyDesign.NON_INFERIORITY,
            "equivalence": StudyDesign.EQUIVALENCE,
        }
        design_str = (parsed.get("study_design") or "superiority").lower()
        study_design = design_map.get(design_str, StudyDesign.SUPERIORITY)
        logger.debug("Resolved study_design: %s → %s", design_str, study_design.value)

        # Endpoint type
        ep_map = {
            "continuous": EndpointType.CONTINUOUS,
            "binary": EndpointType.BINARY,
            "time_to_event": EndpointType.TIME_TO_EVENT,
        }
        ep_str = self._normalize_endpoint_type_value(
            p.get("endpoint_type") or parsed.get("endpoint_type") or "continuous"
        )
        endpoint_type = ep_map.get(ep_str, EndpointType.CONTINUOUS)
        logger.debug("Resolved endpoint_type: %s → %s", ep_str, endpoint_type.value)

        # Sided
        sided_str = (p.get("sided") or "two-sided").lower()
        sided = Sided.ONE if "one" in sided_str else Sided.TWO
        logger.debug("Resolved sided: %s → %s", sided_str, sided.value)

        kwargs = {
            "study_design": study_design,
            "endpoint_type": endpoint_type,
            "sided": sided,
        }
        optional_param_keys = [
            "alpha",
            "power",
            "delta",
            "sigma",
            "effect_size",
            "p_control",
            "p_treatment",
            "hazard_ratio",
            "margin",
            "median_survival_control",
            "accrual_time",
            "followup_time",
            "allocation_ratio",
            "dropout_rate",
        ]
        for key in optional_param_keys:
            if p.get(key) is not None:
                kwargs[key] = p[key]

        return SampleSizeParams(**kwargs)

    @staticmethod
    def _normalize_endpoint_type_value(value: Any) -> str:
        """Normalize LLM/CT.gov endpoint type aliases before enum mapping."""
        if value is None:
            return "continuous"

        value_norm = str(value).strip().lower()
        value_norm = value_norm.replace("-", "_").replace(" ", "_")
        value_norm = value_norm.replace("__", "_")

        aliases = {
            "time_to_event_endpoint": "time_to_event",
            "time_to_event_outcome": "time_to_event",
            "time_to_endpoint": "time_to_event",
            "survival": "time_to_event",
            "survival_endpoint": "time_to_event",
            "overall_survival": "time_to_event",
            "progression_free_survival": "time_to_event",
            "event_free_survival": "time_to_event",
            "binary_endpoint": "binary",
            "dichotomous": "binary",
            "proportion": "binary",
            "rate": "binary",
            "continuous_endpoint": "continuous",
            "numeric": "continuous",
        }
        return aliases.get(value_norm, value_norm)

    def _validate(
        self, params: SampleSizeParams, parsed: Dict[str, Any]
    ) -> List[str]:
        """Validate parameters and return warnings."""
        warnings = []

        # Check alpha
        if not 0.001 <= params.alpha <= 0.20:
            warnings.append(
                f"α = {params.alpha} is outside typical range (0.01-0.10). Verify this is intentional."
            )

        # Check power
        if params.power < 0.70:
            warnings.append(
                f"Power = {params.power} is below the typical minimum of 80%."
            )
        if params.power > 0.99:
            warnings.append(
                f"Power = {params.power} is very high; sample size will be large."
            )

        # Check dropout
        if params.dropout_rate > 0.30:
            warnings.append(
                f"Dropout rate of {params.dropout_rate*100:.0f}% is high. "
                "Consider strategies to reduce attrition."
            )

        # Check continuous params
        if params.endpoint_type == EndpointType.CONTINUOUS:
            if params.effect_size is None and params.delta is None:
                warnings.append(
                    "No effect size or delta provided. Provide Cohen's d/effect_size "
                    "or a clinically meaningful difference (delta)."
                )
            if params.sigma is None:
                warnings.append(
                    "No standard deviation (sigma) provided. Sigma is required for "
                    "continuous endpoint sample size planning."
                )

        # Check binary params
        if params.endpoint_type == EndpointType.BINARY:
            if params.p_control is not None and params.p_treatment is not None:
                if params.p_control == params.p_treatment:
                    warnings.append(
                        "Control and treatment proportions are equal — "
                        "effect size is zero. For non-inferiority/equivalence this is "
                        "the standard assumption; for superiority, sample size is undefined."
                    )

        # Check time-to-event params
        if params.endpoint_type == EndpointType.TIME_TO_EVENT:
            if params.hazard_ratio is None:
                warnings.append(
                    "No hazard ratio provided. Cannot compute sample size."
                )
            elif params.hazard_ratio >= 1.0:
                warnings.append(
                    f"HR = {params.hazard_ratio} ≥ 1.0 means no treatment benefit. "
                    "Verify this is intentional."
                )
            if not params.median_survival_control:
                warnings.append(
                    "No median survival time provided — only number of events "
                    "(not subjects) can be computed."
                )

        return warnings
