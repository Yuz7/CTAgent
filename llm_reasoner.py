"""
LLM Reasoner for Clinical Trial Design Parameter Extraction.

Uses an LLM (OpenAI-compatible API) to parse casual user descriptions
into structured trial design parameters.
"""

import json
import re
from typing import Any, Dict

from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


# ──────────────────────────────────────────────
# LLM-based reasoning
# ──────────────────────────────────────────────

class LLMReasoner:
    """Parse user input into structured trial design parameters using LLM.

    Parameters
    ----------
    config : AgentConfig
        Configuration instance with LLM settings and defaults.
    """

    def __init__(self, config):
        self.config = config
        self.client = None
        try:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=config.llm_api_key,
                # temporature=config.llm_temperature,
                base_url=config.llm_base_url,
            )
            
            print(f"LLMReasoner initialized with model {config.llm_model}")
        except ImportError:
            print(
                "Warning: openai package not installed. "
                "LLM parsing will be unavailable. Install with: pip install openai"
            )
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI client: {e}")

    def parse(self, user_input: str) -> Dict[str, Any]:
        """
        Main entry point: parse user input into structured parameters.

        Returns an empty structured result when LLM parsing is unavailable.
        """
        if not self.client or self.config.dry_run:
            return self._empty_parse_result("llm_unavailable")

        try:
            result = self._llm_parse(user_input)
            result["_method"] = "llm"
            return result
        except Exception as e:
            print(f"LLM parsing failed ({e}); returning empty parse result.")
            return self._empty_parse_result("llm_failed")

    def _llm_parse(self, user_input: str) -> Dict[str, Any]:
        """Use LLM to extract structured parameters."""
        response = self.client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        SYSTEM_PROMPT
                        + "\n\nReturn ONLY the final JSON object. Do not include reasoning, explanations, markdown, or code fences."
                    ),
                },
                {
                    "role": "user",
                    "content": "/no_think\n"
                    + USER_PROMPT_TEMPLATE.format(user_input=user_input),
                },
            ],
            temperature=self.config.llm_temperature,
            max_tokens=max(self.config.llm_max_tokens or 4096, 4096),
            response_format={"type": "json_object"},
        )

        choice = response.choices[0]
        message = choice.message
        content = message.content or ""

        if not content.strip():
            reasoning = getattr(message, "reasoning", "") or ""
            if not reasoning:
                extra = getattr(message, "model_extra", None) or {}
                reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError(
                    "LLM returned empty content because reasoning consumed tokens; try /no_think or larger max_tokens."
                )
            if reasoning:
                raise ValueError("LLM returned empty content with reasoning but no final JSON.")

        return self._extract_json_from_text(content)

    @staticmethod
    def _extract_json_from_text(text: str) -> Dict[str, Any]:
        """Extract and parse one JSON object from LLM text."""
        if not text:
            raise ValueError("Empty LLM content")

        json_text = text.strip()
        code_fence = re.fullmatch(
            r"```(?:json)?\s*([\s\S]*?)\s*```",
            json_text,
            flags=re.IGNORECASE,
        )
        if code_fence:
            json_text = code_fence.group(1).strip()

        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            pass

        start = json_text.find("{")
        if start < 0:
            raise ValueError("No JSON object found in LLM content")

        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(json_text)):
            char = json_text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(json_text[start : index + 1])

        raise ValueError("No complete JSON object found in LLM content")

    @staticmethod
    def _empty_parse_result(method: str) -> Dict[str, Any]:
        """Return the expected parse shape without heuristic inference."""
        return {
            "disease": None,
            "therapeutic_area": None,
            "drug_or_intervention": None,
            "trial_objective": None,
            "endpoint": None,
            "endpoint_type": None,
            "endpoint_scope": "unclear",
            "endpoint_candidates": [],
            "use_endpoint_filter": False,
            "endpoint_filter_keywords": [],
            "endpoint_filter_strength": "none",
            "study_design": None,
            "sample_size_design_type": None,
            "phase": None,
            "phase_scope": "all_phases",
            "target_phases": ["PHASE1", "PHASE2", "PHASE3"],
            "phase_confidence": "low",
            "phase_reason": "LLM parsing unavailable or phase not specified; default to Phase I, Phase II, and Phase III.",
            "rationale": "",
            "parameters": {
                "alpha": None,
                "power": None,
                "delta": None,
                "sigma": None,
                "p_control": None,
                "p_treatment": None,
                "hazard_ratio": None,
                "margin": None,
                "median_survival_control": None,
                "accrual_time": None,
                "followup_time": None,
                "dropout_rate": None,
                "allocation_ratio": None,
                "sided": None,
                "effect_size": None,
            },
            "assumptions": {
                "effect_size_source": "not inferred",
                "variability_source": "not inferred",
                "confidence": "low",
            },
            "missing_info": [],
            "_method": method,
        }


# ──────────────────────────────────────────────
# LLMReasoner instances should be created by the
# ClinicalTrialAgent, which passes its config in.
# ──────────────────────────────────────────────
