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
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(user_input=user_input),
                },
            ],
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        if json_match:
            content = json_match.group(1)
        return json.loads(content)

    @staticmethod
    def _empty_parse_result(method: str) -> Dict[str, Any]:
        """Return the expected parse shape without heuristic inference."""
        return {
            "disease": None,
            "therapeutic_area": None,
            "drug_or_intervention": None,
            "endpoint": None,
            "endpoint_type": None,
            "study_design": None,
            "sample_size_design_type": None,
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
