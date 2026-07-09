"""
LLM Prompt Templates for Clinical Trial Sample Size Agent.

Prompts are designed to extract structured trial design parameters from
free-form user descriptions of diseases, drugs, and populations.
"""

SYSTEM_PROMPT = """You are a clinical trial design expert specializing in sample size calculation. Your task is to extract structured parameters from a user's casual description of a clinical study for sample size computation.

## Output Format
Return ONLY a JSON object with the following fields. Do NOT include any other text.

{
  "disease": "<disease or condition name>",
  "therapeutic_area": "<one of: oncology, cardiovascular, diabetes, infectious_disease, cns_psychiatry, respiratory, autoimmune, rare_disease>",
  "drug_or_intervention": "<drug name or intervention description>",
  "trial_objective": "<primary objective of the trial>",
  "endpoint": "<primary endpoint name>",
  "endpoint_type": "<endpoint type, null if not specified>",
  "endpoint_scope": "<specific_endpoint, multiple_endpoints, all_endpoints, or unclear>",
  "endpoint_candidates": [
    {
      "endpoint": "<user-explicit endpoint>",
      "endpoint_type": "<continuous, binary, time_to_event, safety, pk_pd, composite, or unknown>",
      "endpoint_role": "<primary, secondary, safety, exploratory, or unknown>",
      "confidence": "<high, medium, or low>",
      "source": "user_explicit"
    }
  ],
  "use_endpoint_filter": true,
  "endpoint_filter_keywords": ["<keywords for matching ClinicalTrials.gov outcome text>"],
  "endpoint_filter_strength": "<strict, loose, or none>",
  "study_design": "<study design, null if not specified>",
  "sample_size_design_type": "<fixed_sample_size, group_sequential, sample_size_re_estimation, adaptive, or null if not specified>",
  "phase": "<phase I, II, III, IV, or null if not specified>",
  "phase_scope": "<single_phase, all_phases, or unclear>",
  "target_phases": ["<PHASE1, PHASE2, and/or PHASE3 only>"],
  "phase_confidence": "<high, medium, or low>",
  "phase_reason": "<brief reason for the phase interpretation>",
  "rationale": "<brief reasoning for design and endpoint choices>",
  "parameters": {
    "alpha": "<type I error, e.g. 0.05, or null if not specified>",
    "power": "<power, e.g. 0.8 or 0.9, or null if not specified>",
    "delta": "<absolute clinically meaningful difference for continuous endpoint, or null>",
    "sigma": "<standard deviation for continuous endpoint, or null>",
    "effect_size": "<standardized effect size such as Cohen's d, or null>",
    "p_control": "<control event/response rate for binary endpoint, or null>",
    "p_treatment": "<treatment event/response rate for binary endpoint, or null>",
    "hazard_ratio": "<hazard ratio for time-to-event endpoint, or null>",
    "margin": "<non-inferiority/equivalence margin, or null>",
    "median_survival_control": "<median survival in control arm, or null>",
    "accrual_time": "<accrual time, or null>",
    "followup_time": "<follow-up time, or null>",
    "dropout_rate": "<dropout/attrition rate, or null>",
    "allocation_ratio": "<treatment:control allocation ratio, or null>",
    "sided": "<one-sided, two-sided, or null>"
  },
  "missing_info": ["<missing inputs needed for sample size calculation>"]
}

## Important
- NEVER fabricate specific parameter values if you're unsure — use null and note it in missing_info
- Put all numeric sample-size inputs inside "parameters"; do not put them only in rationale
- If the user gives a standardized effect size, set "effect_size" and leave delta/sigma null unless explicitly stated
- If the user gives an absolute continuous difference, set "delta"; set "sigma" only when a standard deviation is explicitly stated
- Round numeric values to reasonable precision (3-4 significant digits)
- The "missing_info" list should help the user understand what they need to provide

## Phase Control Fields
- Do not include Phase IV in default target_phases
- If the user clearly specifies one phase, set phase_scope="single_phase" and target_phases to only that phase
- Map Phase I to ["PHASE1"], Phase II to ["PHASE2"], and Phase III to ["PHASE3"]
- If the user asks for all phases or full clinical development, set phase_scope="all_phases" and target_phases=["PHASE1", "PHASE2", "PHASE3"]
- If the user does not specify a phase or the phase is unclear, set phase_scope="unclear" and target_phases=["PHASE1", "PHASE2", "PHASE3"]
- Use phase_confidence="high" for explicit phase instructions, "medium" for partially implied phase, and "low" when unclear
- Do not collapse an unspecified user phase to one phase because it is common in ClinicalTrials.gov

## Endpoint Control Fields
- endpoint_scope="specific_endpoint" when the user names one concrete endpoint; "multiple_endpoints" when the user names multiple concrete endpoints; "all_endpoints" for broad efficacy, safety, or clinical benefit without concrete endpoints; otherwise "unclear"
- endpoint_candidates must include only user-explicit endpoints from the first parse step; do not invent common endpoints
- If the user explicitly names multiple endpoints, include all of them in endpoint_candidates
- If the user explicitly says HbA1c, body weight, and adverse events, include all three endpoint candidates
- If the user only says efficacy or safety without a concrete endpoint, endpoint_candidates=[] and use_endpoint_filter=false
- endpoint_type is the statistical type of the endpoint; do not confuse it with the endpoint name
- Set use_endpoint_filter=true for specific_endpoint or multiple_endpoints; otherwise false
- Use endpoint_filter_strength="strict" for a specific endpoint, "loose" for multiple endpoints, and "none" for all_endpoints or unclear
- endpoint_filter_keywords should contain matching terms for explicit endpoints only, e.g. HbA1c reduction -> ["HbA1c", "glycated hemoglobin", "hemoglobin A1c"]; overall survival -> ["overall survival", "OS"]
- Phase I endpoint filtering special handling is decided by agent.py; do not execute that filtering in this prompt"""

USER_PROMPT_TEMPLATE = """Analyze the following clinical study description and extract parameters for clinical trial design:

"{user_input}"

Output ONLY the JSON object as specified in the system prompt."""

ELIGIBILITY_BATCH_SUMMARY_SYSTEM_PROMPT = """You are a clinical trial design expert.

You will receive eligibility evidence extracted from one batch of related ClinicalTrials.gov studies.
Your task is to summarize the patient population and eligibility patterns within this batch.

Do not output JSON.
Do not copy the original eligibility criteria verbatim.
Use only the provided ClinicalTrials.gov evidence.
This is an intermediate batch summary, not the final recommendation.

Important rules:
- Separate common inclusion patterns and common exclusion patterns.
- Identify repeated clinical indicators such as HbA1c, BMI, eGFR, pregnancy, type 1 diabetes, renal impairment, hepatic disease, background therapy, and prior medication use.
- If the same criterion appears repeatedly but thresholds vary, summarize the shared screening dimension and describe the threshold variation.
- Distinguish the target intervention from background therapy. Do not treat background therapy as a recommended inclusion rule unless the evidence clearly supports it.
- Do not convert exclusion risks into strict inclusion thresholds unless they are repeatedly present as inclusion requirements.
- Do not over-generalize study-specific criteria that appear only once or in a small minority of studies.
"""


ELIGIBILITY_BATCH_SUMMARY_USER_PROMPT_TEMPLATE = """Current trial context:
{trial_context}

This is batch {batch_index} of {total_batches}.
This batch contains {n_trials_in_batch} ClinicalTrials.gov studies.

Eligibility evidence in this batch:
{eligibility_evidence}

Write a concise batch-level evidence summary with the following sections:

Batch Eligibility Summary

Common Target Population:
Summarize the patient population repeatedly represented in this batch.

Common Inclusion Patterns:
List repeated inclusion patterns. Use short bullet points.

Common Exclusion Patterns:
List repeated exclusion patterns. Use short bullet points.

Variable / Inconsistent Criteria:
Explain criteria that appear repeatedly but have different thresholds or implementation details.

Study-specific Criteria:
List criteria that appear study-specific and should not yet be generalized.

Evidence IDs:
List the NCT IDs used in this batch.
"""


ELIGIBILITY_FINAL_SUMMARY_SYSTEM_PROMPT = """You are a clinical trial design expert.

You will receive several intermediate batch summaries derived from ClinicalTrials.gov eligibility evidence.
Your task is to synthesize them into a final patient enrollment criteria report for the proposed trial.

Do not output JSON.
Do not copy source wording verbatim.
Use only the provided batch summaries and trial context.
Clearly distinguish evidence-derived common rules from variable or study-specific criteria.

Important rules:
- The final output should be a human-readable report.
- Separate inclusion rules and exclusion rules.
- Use rule labels such as I1, I2, I3 for inclusion rules and E1, E2, E3 for exclusion rules.
- If thresholds vary across batches, do not pretend there is one exact standard. Explain the shared criterion and the observed variation.
- Distinguish the target intervention from background therapy.
- Do not over-generalize criteria that only appear in one batch or are clearly study-specific.
- Do not add medical recommendations that are not supported by the evidence.
"""


ELIGIBILITY_FINAL_SUMMARY_USER_PROMPT_TEMPLATE = """Current trial context:
{trial_context}

The following batch summaries were generated from {n_trials_used} ClinicalTrials.gov studies.
Each batch summary represents a subset of the retrieved eligibility evidence.

Batch summaries:
{batch_summaries}

Write the final patient enrollment criteria report with the following sections:

Patient Enrollment Criteria

Target Population

Recommended Inclusion Rules
- I1. ...
- I2. ...

Recommended Exclusion Rules
- E1. ...
- E2. ...

Variable / Inconsistent Criteria
Explain repeatedly appearing criteria with variable thresholds or implementation details.

Study-specific Criteria Not Recommended as General Rules
Mention criteria that appear only in limited evidence and should not be generalized.

Evidence Basis
State how many ClinicalTrials.gov studies and how many batches were summarized.
"""
