"""
ClinicalTrials.gov 临床试验信息抓取客户端
========================================
给定药物 + 疾病，从 ClinicalTrials.gov API v2 抓取临床试验数据，并提取：
phase, trial_objective, endpoint, endpoint_type, study_design。

依赖: pip install requests
"""

import re
import statistics
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote, urlencode

import requests


@dataclass
class Endpoint:
    """一个 ClinicalTrials.gov outcome endpoint 的结构化表示。"""

    title: str
    measure: str
    type: str
    time_frame: str = ""
    description: str = ""
    source: str = "ClinicalTrials.gov"
    nct_id: str = ""
    phase: str = ""
    drug_name: str = ""
    trial_objective: str = ""
    study_design: str = ""
    endpoint_type: str = ""

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "measure": self.measure,
            "type": self.type,
            "time_frame": self.time_frame,
            "description": self.description,
            "source": self.source,
            "nct_id": self.nct_id,
            "phase": self.phase,
            "drug_name": self.drug_name,
            "trial_objective": self.trial_objective,
            "study_design": self.study_design,
            "endpoint_type": self.endpoint_type,
        }


@dataclass
class ClinicalTrialInfo:
    """对外返回的单条试验 endpoint 摘要。"""

    phase: str
    trial_objective: str
    endpoint: str
    endpoint_type: str
    study_design: str

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "trial_objective": self.trial_objective,
            "endpoint": self.endpoint,
            "endpoint_type": self.endpoint_type,
            "study_design": self.study_design,
        }


class ClinicalTrialsClient:
    """
    ClinicalTrials.gov API v2 客户端。

    对外只暴露 fetch_trial_info 一个接口：
      - 输入 drug_name + disease_name
      - 抓取 ClinicalTrials.gov studies
      - 返回 phase, trial_objective, endpoint, endpoint_type, study_design
    """

    _BASE_URL = "https://clinicaltrials.gov/api/v2/studies"

    def fetch_trial_info(
        self,
        drug_name: str,
        disease_name: str,
        max_results: int = 100,
        phase: Optional[str] = None,
    ) -> list[dict]:
        """
        根据药物和疾病抓取 ClinicalTrials.gov 数据并提取关键信息。

        Args:
            drug_name:     药物名称, e.g. "trastuzumab"
            disease_name:  疾病名称, e.g. "breast cancer"
            max_results:   最大试验数
            phase:         可选试验阶段筛选, e.g. "PHASE3"

        Returns:
            list[dict], 每条包含：
              - phase
              - trial_objective
              - endpoint
              - endpoint_type
              - study_design
        """
        studies = self._search_studies(
            disease_name=disease_name,
            drug_name=drug_name,
            max_results=max_results,
            phase=phase,
        )

        trial_infos = []
        for study in studies:
            trial_infos.extend(self._extract_trial_infos(study))

        return [info.to_dict() for info in trial_infos]

    def fetch_sample_size_evidence(
        self,
        drug_name: str,
        disease_name: str,
        max_results: int = 100,
        phase: Optional[str] = None,
    ) -> dict:
        """
        从 ClinicalTrials.gov 历史试验中提取样本量参数相关证据。

        注意：这些值大多是历史试验实际结果或规则推断，不等同于新试验方案假设。
        返回结构中每个字段包含 value/confidence/source/evidence，调用方应谨慎使用。
        """
        studies = self._search_studies(
            disease_name=disease_name,
            drug_name=drug_name,
            max_results=max_results,
            phase=phase,
        )
        return self._extract_sample_size_evidence_from_studies(studies)

    def fetch_eligibility_evidence(       #抓取对象信息
        self,
        drug_name: str,
        disease_name: str,
        max_results: int = 100,
        phase: Optional[str] = None,
        endpoint_candidates: Optional[list[dict]] = None,
        use_endpoint_filter: bool = False,
        endpoint_filter_keywords: Optional[list[str]] = None,
        endpoint_filter_strength: str = "none",
        include_phase_agnostic: bool = False,
    ) -> list[dict]:
        """
        从 ClinicalTrials.gov 历史试验中提取实验对象和入组/排除标准相关证据。

        这些字段来自历史试验的 protocolSection，不等同于新试验的最终入组标准。
        调用方应将其视为 eligibility evidence，再交给 LLM 归纳总结为 patient selection rules。
        """
        studies = self._search_studies(
            disease_name=disease_name,
            drug_name=drug_name,
            max_results=max_results,
            phase=phase,
        )
        if include_phase_agnostic and phase:
            common_studies = self._search_studies(
                disease_name=disease_name,
                drug_name=drug_name,
                max_results=max_results,
                phase=None,
            )
            common_studies = [
                study
                for study in common_studies
                if self._study_applies_to_phase(study, phase)
            ]
            studies = self._deduplicate_studies_by_nct_id(studies + common_studies)
            studies = [
                study
                for study in studies
                if self._study_applies_to_phase(study, phase)
            ]

        if use_endpoint_filter:
            studies = self._filter_studies_by_endpoint(
                studies=studies,
                endpoint_candidates=endpoint_candidates,
                endpoint_filter_keywords=endpoint_filter_keywords,
                endpoint_filter_strength=endpoint_filter_strength,
            )

        eligibility_evidence = []
        for study in studies:
            evidence = self._extract_eligibility_evidence_from_study(study)
            if not evidence or not str(
                evidence.get("eligibility_criteria") or ""
            ).strip():
                continue

            endpoint_metadata = study.get("_endpoint_filter_metadata")
            if endpoint_metadata:
                evidence["endpoint_relevance_score"] = endpoint_metadata.get("score", 0)
                evidence["matched_endpoints"] = endpoint_metadata.get(
                    "matched_endpoints", []
                )
                evidence["matched_keywords"] = endpoint_metadata.get(
                    "matched_keywords", []
                )

            if evidence:
                eligibility_evidence.append(evidence)
            if len(eligibility_evidence) >= max_results:
                break

        return eligibility_evidence

    def _normalize_study_phases(self, study: dict) -> set[str]:
        """Return CT.gov phases as PHASE1/2/3/4, or UNKNOWN when absent."""
        protocol = study.get("protocolSection", {}) or {}
        design_module = protocol.get("designModule", {}) or {}
        raw_phases = design_module.get("phases", []) or []
        if isinstance(raw_phases, str):
            raw_phases = [raw_phases]
        if not raw_phases:
            extracted_phase = self._extract_phase(protocol)
            raw_phases = [extracted_phase] if extracted_phase else []

        normalized = set()
        unknown_markers = {
            "",
            "NA",
            "N/A",
            "N_A",
            "NOT_APPLICABLE",
            "NOT APPLICABLE",
            "NOTAPPLICABLE",
            "UNKNOWN",
        }

        for raw_phase in raw_phases:
            phase_text = str(raw_phase or "").strip()
            phase_upper = phase_text.upper().replace("-", "_")
            phase_marker = re.sub(r"[\s/]+", "_", phase_upper)
            if phase_marker in unknown_markers:
                continue

            searchable = re.sub(r"[^A-Z0-9]+", " ", phase_upper)
            if "EARLY PHASE1" in searchable or "EARLY PHASE 1" in searchable:
                normalized.add("PHASE1")
            for phase_number in range(1, 5):
                if re.search(rf"\bPHASE\s*{phase_number}\b", searchable):
                    normalized.add(f"PHASE{phase_number}")

        return normalized or {"UNKNOWN"}

    def _study_applies_to_phase(self, study: dict, target_phase: str) -> bool:
        """Return whether a study can provide evidence for the target phase."""
        target = self._normalize_target_phase(target_phase)
        if not target:
            return False

        study_phases = self._normalize_study_phases(study)
        if "UNKNOWN" in study_phases:
            return True
        return target in study_phases

    def _is_phase_agnostic_study(self, study: dict) -> bool:
        """Return True for phase-missing, Not Applicable, or unknown studies."""
        return self._normalize_study_phases(study) == {"UNKNOWN"}

    def _deduplicate_studies_by_nct_id(self, studies: list[dict]) -> list[dict]:
        """Deduplicate studies by NCT ID while preserving order."""
        deduplicated = []
        seen_nct_ids = set()
        for study in studies:
            nct_id = (
                study.get("protocolSection", {})
                .get("identificationModule", {})
                .get("nctId", "")
            )
            if nct_id:
                if nct_id in seen_nct_ids:
                    continue
                seen_nct_ids.add(nct_id)
            deduplicated.append(study)
        return deduplicated

    def _collect_study_outcome_text(self, study: dict) -> str:
        """Collect protocol outcome text for endpoint matching."""
        text_parts = []
        for endpoint in self._extract_endpoints(study):
            text_parts.extend(
                [
                    endpoint.measure,
                    endpoint.description,
                    endpoint.time_frame,
                ]
            )
        return " ".join(part for part in text_parts if part).lower()

    def _score_study_endpoint_relevance(
        self,
        study: dict,
        endpoint_candidates: Optional[list[dict]],
        endpoint_filter_keywords: Optional[list[str]],
    ) -> dict:
        """Score whether study outcomes mention requested endpoints."""
        outcome_text = self._collect_study_outcome_text(study)
        normalized_outcome_text = self._normalize_text(outcome_text)
        matched_endpoints = []
        matched_keywords = []
        score = 0

        for candidate in endpoint_candidates or []:
            endpoint = str(candidate.get("endpoint", "") or "").strip()
            if not endpoint:
                continue
            endpoint_lower = endpoint.lower()
            endpoint_normalized = self._normalize_text(endpoint)
            if endpoint_lower in outcome_text or (
                endpoint_normalized and endpoint_normalized in normalized_outcome_text
            ):
                score += 2
                matched_endpoints.append(endpoint)

        for keyword in endpoint_filter_keywords or []:
            keyword_text = str(keyword or "").strip()
            if not keyword_text:
                continue
            keyword_lower = keyword_text.lower()
            keyword_normalized = self._normalize_text(keyword_text)
            if keyword_lower in outcome_text or (
                keyword_normalized and keyword_normalized in normalized_outcome_text
            ):
                score += 1
                matched_keywords.append(keyword_text)

        return {
            "score": score,
            "matched_endpoints": list(dict.fromkeys(matched_endpoints)),
            "matched_keywords": list(dict.fromkeys(matched_keywords)),
        }

    def _filter_studies_by_endpoint(
        self,
        studies: list[dict],
        endpoint_candidates: Optional[list[dict]],
        endpoint_filter_keywords: Optional[list[str]],
        endpoint_filter_strength: str,
    ) -> list[dict]:
        """Filter studies by simple outcome-text endpoint matches."""
        strength = (endpoint_filter_strength or "none").lower()
        if strength == "none":
            return studies
        if not endpoint_candidates and not endpoint_filter_keywords:
            return studies
        if strength not in {"strict", "loose"}:
            return studies

        filtered_studies = []
        for study in studies:
            relevance = self._score_study_endpoint_relevance(
                study=study,
                endpoint_candidates=endpoint_candidates,
                endpoint_filter_keywords=endpoint_filter_keywords,
            )
            if relevance["score"] > 0:
                study["_endpoint_filter_metadata"] = relevance
                filtered_studies.append(study)
        return filtered_studies

    @staticmethod
    def _normalize_target_phase(phase: str) -> str:
        """Normalize user/agent phase labels to CT.gov-style PHASE1/2/3/4."""
        phase_text = str(phase or "").upper()
        phase_text = phase_text.replace("-", " ").replace("_", " ")
        phase_text = re.sub(r"\s+", " ", phase_text).strip()
        phase_compact = phase_text.replace(" ", "")

        if phase_compact in {"EARLYPHASE1", "PHASE1", "PHASEI"}:
            return "PHASE1"
        if phase_compact in {"PHASE2", "PHASEII"}:
            return "PHASE2"
        if phase_compact in {"PHASE3", "PHASEIII"}:
            return "PHASE3"
        if phase_compact in {"PHASE4", "PHASEIV"}:
            return "PHASE4"
        return ""
    
    def _search_studies(
        self,
        disease_name: str,
        drug_name: str,
        max_results: int = 100,
        phase: Optional[str] = None,
    ) -> list[dict]:
        params = {
            "query.cond": disease_name,
            "query.intr": drug_name,
            "pageSize": min(max_results, 1000),
            "format": "json",
        }
        if phase:
            params["filter.advanced"] = f"AREA[Phase]{phase}"

        all_studies = []
        page_token = None

        while len(all_studies) < max_results:
            if page_token:
                params["pageToken"] = page_token

            url = f"{self._BASE_URL}?{urlencode(params, quote_via=quote)}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            studies = data.get("studies", [])
            all_studies.extend(studies)

            page_token = data.get("nextPageToken")
            if not page_token or not studies:
                break

            time.sleep(0.1)

        return all_studies[:max_results]

    def _extract_trial_infos(self, study: dict) -> list[ClinicalTrialInfo]:
        protocol = study.get("protocolSection", {})
        phase = self._extract_phase(protocol)
        trial_objective = self._extract_trial_objective(study)
        study_design = self._extract_study_design(protocol)
        endpoints = self._extract_endpoints(study)

        return [
            ClinicalTrialInfo(
                phase=phase,
                trial_objective=trial_objective,
                endpoint=endpoint.measure,
                endpoint_type=endpoint.endpoint_type,
                study_design=study_design,
            )
            for endpoint in endpoints
        ]
    def _extract_eligibility_evidence_from_study(self, study: dict) -> Optional[dict]:  #extract_eligibility_evidence_from_study&extract_intervention_names
        """Extract patient population and eligibility evidence from one CT.gov study."""
        protocol = study.get("protocolSection", {})

        identification = protocol.get("identificationModule", {}) or {}
        status_module = protocol.get("statusModule", {}) or {}
        conditions_module = protocol.get("conditionsModule", {}) or {}
        design_module = protocol.get("designModule", {}) or {}
        enrollment_info = design_module.get("enrollmentInfo", {}) or {}
        eligibility_module = protocol.get("eligibilityModule", {}) or {}

        nct_id = identification.get("nctId", "") or ""
        eligibility_criteria = eligibility_module.get("eligibilityCriteria", "") or ""
        study_population = eligibility_module.get("studyPopulation", "") or ""
        sampling_method = eligibility_module.get("samplingMethod", "") or ""

        minimum_age = eligibility_module.get("minimumAge", "") or ""
        maximum_age = eligibility_module.get("maximumAge", "") or ""
        sex = eligibility_module.get("sex", "") or ""
        gender_based = eligibility_module.get("genderBased")
        gender_description = eligibility_module.get("genderDescription", "") or ""
        healthy_volunteers = eligibility_module.get("healthyVolunteers")
        std_ages = eligibility_module.get("stdAges", []) or []

        has_population_evidence = any(
            [
                eligibility_criteria,
                study_population,
                sampling_method,
                minimum_age,
                maximum_age,
                sex,
                healthy_volunteers is not None,
                std_ages,
            ]
        )
        if not has_population_evidence:
            return None

        return {
            "nct_id": nct_id,
            "brief_title": identification.get("briefTitle", "") or "",
            "official_title": identification.get("officialTitle", "") or "",
            "overall_status": status_module.get("overallStatus", "") or "",
            "conditions": conditions_module.get("conditions", []) or [],
            "interventions": self._extract_intervention_names(protocol),
            "phase": self._extract_phase(protocol),
            "study_design": self._extract_study_design(protocol),
            "enrollment_count": enrollment_info.get("count"),
            "enrollment_type": enrollment_info.get("type", "") or "",
            "eligibility_criteria": eligibility_criteria,
            "minimum_age": minimum_age,
            "maximum_age": maximum_age,
            "sex": sex,
            "gender_based": gender_based,
            "gender_description": gender_description,
            "healthy_volunteers": healthy_volunteers,
            "std_ages": std_ages,
            "study_population": study_population,
            "sampling_method": sampling_method,
            "source": "ClinicalTrials.gov",
        }

    @staticmethod
    def _extract_intervention_names(protocol: dict) -> list[str]:
        """Extract intervention names from CT.gov protocolSection."""
        arms_interventions = protocol.get("armsInterventionsModule", {}) or {}
        interventions = arms_interventions.get("interventions", []) or []

        names = []
        for intervention in interventions:
            name = intervention.get("name", "")
            if name:
                names.append(name)

        return list(dict.fromkeys(names))
    
    def _extract_sample_size_evidence_from_studies(self, studies: list[dict]) -> dict:
        study_evidence = [
            self._extract_sample_size_evidence_from_study(study)
            for study in studies
        ]

        return {
            "alpha": self._aggregate_first_evidence(study_evidence, "alpha"),
            "sidedness": self._aggregate_first_evidence(study_evidence, "sidedness"),
            "power": self._aggregate_first_evidence(study_evidence, "power"),
            "allocation_ratio": self._aggregate_numeric_evidence(
                study_evidence, "allocation_ratio"
            ),
            "effect_size": self._aggregate_first_evidence(study_evidence, "effect_size"),
            "dropout_rate": self._aggregate_numeric_evidence(
                study_evidence, "dropout_rate"
            ),
            "source": "ClinicalTrials.gov",
            "n_studies": len(studies),
        }

    def _extract_sample_size_evidence_from_study(self, study: dict) -> dict:
        protocol = study.get("protocolSection", {})
        results = study.get("resultsSection", {})
        full_text = self._collect_text(study)

        alpha = self._extract_alpha_evidence(results)
        sidedness = self._infer_sidedness_evidence(study)
        power = self._extract_power_evidence(full_text)
        allocation_ratio = self._extract_allocation_ratio_evidence(study)
        effect_size = self._extract_effect_size_evidence(results)
        dropout_rate = self._extract_dropout_rate_evidence(results)

        nct_id = protocol.get("identificationModule", {}).get("nctId", "")
        for evidence in [
            alpha,
            sidedness,
            power,
            allocation_ratio,
            effect_size,
            dropout_rate,
        ]:
            if evidence:
                evidence["nct_id"] = nct_id

        return {
            "alpha": alpha,
            "sidedness": sidedness,
            "power": power,
            "allocation_ratio": allocation_ratio,
            "effect_size": effect_size,
            "dropout_rate": dropout_rate,
        }

    @staticmethod
    def _aggregate_first_evidence(study_evidence: list[dict], field: str) -> Optional[dict]:
        for evidence in study_evidence:
            if evidence.get(field):
                return evidence[field]
        return None

    @staticmethod
    def _aggregate_numeric_evidence(study_evidence: list[dict], field: str) -> Optional[dict]:
        values = []
        examples = []
        for evidence in study_evidence:
            item = evidence.get(field)
            if item and isinstance(item.get("value"), (int, float)):
                values.append(float(item["value"]))
                examples.append(item)

        if not values:
            return None

        median_value = statistics.median(values)
        return {
            "value": median_value,
            "confidence": "medium",
            "source": f"ctgov_historical_{field}",
            "evidence": f"Median of {len(values)} historical CT.gov estimates.",
            "examples": examples[:5],
        }

    @staticmethod
    def _collect_text(obj) -> str:
        texts = []
        if isinstance(obj, dict):
            for value in obj.values():
                texts.append(ClinicalTrialsClient._collect_text(value))
        elif isinstance(obj, list):
            for value in obj:
                texts.append(ClinicalTrialsClient._collect_text(value))
        elif isinstance(obj, str):
            texts.append(obj)
        return " ".join(text for text in texts if text)

    @staticmethod
    def _iter_dicts(obj):
        if isinstance(obj, dict):
            yield obj
            for value in obj.values():
                yield from ClinicalTrialsClient._iter_dicts(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from ClinicalTrialsClient._iter_dicts(value)

    @staticmethod
    def _extract_alpha_evidence(results: dict) -> Optional[dict]:
        for item in ClinicalTrialsClient._iter_dicts(results):
            for key, value in item.items():
                key_lower = key.lower()
                if "pvaluethreshold" in key_lower and value not in ("", None):
                    try:
                        return {
                            "value": float(value),
                            "confidence": "low-medium",
                            "source": "ctgov_results_p_value_threshold",
                            "evidence": f"Found {key}={value}; may not equal protocol alpha.",
                        }
                    except (TypeError, ValueError):
                        continue

                if key_lower in {"cipctvalue", "confidencelevel"} and value not in ("", None):
                    try:
                        ci_level = float(value)
                        if ci_level > 1:
                            ci_level = ci_level / 100
                        return {
                            "value": round(1 - ci_level, 4),
                            "confidence": "low",
                            "source": "ctgov_results_confidence_interval",
                            "evidence": f"Inferred from {key}={value}; CI may be adjusted.",
                        }
                    except (TypeError, ValueError):
                        continue
        return None

    @staticmethod
    def _infer_sidedness_evidence(study: dict) -> Optional[dict]:
        objective = ClinicalTrialsClient._extract_trial_objective(study).lower()
        if "non" in objective and "infer" in objective:
            return {
                "value": "one-sided",
                "confidence": "low",
                "source": "rule_based_from_trial_objective",
                "evidence": "Non-inferiority objectives are commonly powered with one-sided tests.",
            }
        if "equivalence" in objective:
            return {
                "value": "two-sided",
                "confidence": "low",
                "source": "rule_based_from_trial_objective",
                "evidence": "Equivalence usually uses two one-sided tests; represented as two-sided here.",
            }
        if "superiority" in objective or "superior" in objective:
            return {
                "value": "two-sided",
                "confidence": "low",
                "source": "rule_based_from_trial_objective",
                "evidence": "Superiority trials commonly use two-sided tests.",
            }
        return None

    @staticmethod
    def _extract_power_evidence(text: str) -> Optional[dict]:
        match = re.search(
            r"(\d{2,3})\s*%\s+(?:power|powered)|power\s+(?:of\s+)?(\d{2,3})\s*%",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None

        value = match.group(1) or match.group(2)
        try:
            power = float(value) / 100
        except (TypeError, ValueError):
            return None

        return {
            "value": power,
            "confidence": "low",
            "source": "ctgov_free_text_power",
            "evidence": "Power was found in free text; CT.gov does not consistently structure this field.",
        }

    @staticmethod
    def _extract_allocation_ratio_evidence(study: dict) -> Optional[dict]:
        results = study.get("resultsSection", {})
        group_counts = ClinicalTrialsClient._extract_group_counts(results, started=True)
        if len(group_counts) < 2:
            return None

        counts = sorted(group_counts.values(), reverse=True)
        if counts[-1] <= 0:
            return None
        ratio = counts[0] / counts[-1]
        return {
            "value": round(ratio, 3),
            "confidence": "medium",
            "source": "ctgov_actual_arm_counts",
            "evidence": f"Inferred from actual results arm counts: {group_counts}.",
        }

    @staticmethod
    def _extract_dropout_rate_evidence(results: dict) -> Optional[dict]:
        started_counts = ClinicalTrialsClient._extract_group_counts(results, started=True)
        completed_counts = ClinicalTrialsClient._extract_group_counts(results, completed=True)
        if not started_counts or not completed_counts:
            return None

        total_started = sum(started_counts.values())
        total_completed = sum(
            completed_counts.get(group_id, 0) for group_id in started_counts
        )
        if total_started <= 0 or total_completed > total_started:
            return None

        return {
            "value": round((total_started - total_completed) / total_started, 4),
            "confidence": "medium",
            "source": "ctgov_participant_flow",
            "evidence": f"Inferred from started={total_started}, completed={total_completed}.",
        }

    @staticmethod
    def _extract_group_counts(
        obj,
        started: bool = False,
        completed: bool = False,
    ) -> dict[str, int]:
        counts = {}
        target_patterns = []
        if started:
            target_patterns = ["started", "enrolled", "randomized", "assigned"]
        if completed:
            target_patterns = ["completed"]

        for item in ClinicalTrialsClient._iter_dicts(obj):
            item_text = " ".join(
                str(value).lower()
                for key, value in item.items()
                if isinstance(value, (str, int, float)) and key.lower() != "groups"
            )
            if not any(pattern in item_text for pattern in target_patterns):
                continue

            achievements = item.get("achievements") or item.get("participants") or []
            if not isinstance(achievements, list):
                continue

            for achievement in achievements:
                if not isinstance(achievement, dict):
                    continue
                group_id = (
                    achievement.get("groupId")
                    or achievement.get("armGroupId")
                    or achievement.get("id")
                    or achievement.get("title")
                )
                count = (
                    achievement.get("numSubjects")
                    or achievement.get("numParticipants")
                    or achievement.get("count")
                )
                try:
                    count_int = int(count)
                except (TypeError, ValueError):
                    continue
                if group_id:
                    counts[str(group_id)] = count_int

            if len(counts) >= 2:
                return counts

        return counts

    @staticmethod
    def _extract_effect_size_evidence(results: dict) -> Optional[dict]:
        effect_key_map = {
            "hazardratio": "hazard_ratio",
            "hazard_ratio": "hazard_ratio",
            "oddsratio": "odds_ratio",
            "odds_ratio": "odds_ratio",
            "riskratio": "risk_ratio",
            "risk_ratio": "risk_ratio",
            "riskdifference": "risk_difference",
            "risk_difference": "risk_difference",
            "meandifference": "mean_difference",
            "mean_difference": "mean_difference",
        }

        for item in ClinicalTrialsClient._iter_dicts(results):
            normalized_keys = {
                re.sub(r"[^a-z]", "", key.lower()): key for key in item.keys()
            }
            for normalized_key, original_key in normalized_keys.items():
                if normalized_key in effect_key_map:
                    value = item.get(original_key)
                    try:
                        value_float = float(value)
                    except (TypeError, ValueError):
                        continue
                    return {
                        "value": value_float,
                        "type": effect_key_map[normalized_key],
                        "confidence": "medium",
                        "source": "ctgov_observed_effect",
                        "evidence": f"Found observed {original_key}={value}.",
                    }

            text = " ".join(str(value).lower() for value in item.values() if isinstance(value, str))
            estimate = (
                item.get("estimate")
                or item.get("paramValue")
                or item.get("value")
                or item.get("estimateValue")
            )
            if estimate is None:
                continue
            try:
                estimate_float = float(estimate)
            except (TypeError, ValueError):
                continue

            if "hazard" in text and "ratio" in text:
                effect_type = "hazard_ratio"
            elif "odds" in text and "ratio" in text:
                effect_type = "odds_ratio"
            elif "risk" in text and "difference" in text:
                effect_type = "risk_difference"
            elif "mean" in text and "difference" in text:
                effect_type = "mean_difference"
            else:
                continue

            return {
                "value": estimate_float,
                "type": effect_type,
                "confidence": "medium",
                "source": "ctgov_observed_effect",
                "evidence": f"Found observed {effect_type}={estimate_float}.",
            }

        return None

    def _extract_endpoints(self, study: dict) -> list[Endpoint]:
        protocol = study.get("protocolSection", {})
        nct_id = protocol.get("identificationModule", {}).get("nctId", "")
        phase = self._extract_phase(protocol)
        trial_objective = self._extract_trial_objective(study)
        study_design = self._extract_study_design(protocol)
        outcomes_module = protocol.get("outcomesModule", {})

        endpoint_specs = [
            ("primaryOutcomes", "PRIMARY"),
            ("secondaryOutcomes", "SECONDARY"),
            ("otherOutcomes", "OTHER"),
        ]

        endpoints = []
        for outcome_key, endpoint_type in endpoint_specs:
            for outcome in outcomes_module.get(outcome_key, []) or []:
                measure = outcome.get("measure", "")
                endpoints.append(
                    Endpoint(
                        title=measure,
                        measure=measure,
                        type=endpoint_type,
                        time_frame=outcome.get("timeFrame", ""),
                        description=outcome.get("description", ""),
                        nct_id=nct_id,
                        phase=phase,
                        trial_objective=trial_objective,
                        study_design=study_design,
                        endpoint_type=self._extract_endpoint_type(study, outcome),
                    )
                )

        return endpoints

    def _extract_endpoint_type(self, study: dict, outcome: dict) -> str:
        """
        提取 continuous/binary/time_to_event 等统计类型。

        ClinicalTrials.gov protocolSection 的 primary/secondary/other 只表示终点角色，
        不表示统计类型。已发布结果的试验可能在 resultsSection 的 paramType 和
        unitOfMeasure 中提供线索；未发布结果的试验只能基于 endpoint 文本推断。
        无法判断时返回空字符串。
        """
        text_type = self._infer_endpoint_type_from_text(
            " ".join(
                [
                    outcome.get("measure", ""),
                    outcome.get("description", ""),
                    outcome.get("timeFrame", ""),
                ]
            )
        )
        if text_type:
            return text_type

        result_measure = self._find_result_outcome_measure(
            study=study,
            protocol_measure=outcome.get("measure", ""),
        )
        if result_measure:
            return self._infer_endpoint_type_from_result_measure(result_measure)

        return ""

    @staticmethod
    def _find_result_outcome_measure(
        study: dict,
        protocol_measure: str,
    ) -> Optional[dict]:
        if not protocol_measure:
            return None

        protocol_measure_norm = ClinicalTrialsClient._normalize_text(protocol_measure)
        result_measures = (
            study.get("resultsSection", {})
            .get("outcomeMeasuresModule", {})
            .get("outcomeMeasures", [])
            or []
        )

        for result_measure in result_measures:
            title = result_measure.get("title", "")
            if ClinicalTrialsClient._normalize_text(title) == protocol_measure_norm:
                return result_measure

        for result_measure in result_measures:
            title_norm = ClinicalTrialsClient._normalize_text(result_measure.get("title", ""))
            if protocol_measure_norm and (
                protocol_measure_norm in title_norm or title_norm in protocol_measure_norm
            ):
                return result_measure

        return None

    @staticmethod
    def _infer_endpoint_type_from_result_measure(result_measure: dict) -> str:
        param_type = result_measure.get("paramType", "").upper()
        unit = result_measure.get("unitOfMeasure", "").lower()
        title = result_measure.get("title", "")
        description = result_measure.get("description", "")

        text_type = ClinicalTrialsClient._infer_endpoint_type_from_text(
            f"{title} {description} {unit}"
        )
        if text_type:
            return text_type

        if param_type in {"MEAN", "LEAST_SQUARES_MEAN", "GEOMETRIC_MEAN"}:
            return "continuous"
        if param_type == "MEDIAN":
            if any(time_unit in unit for time_unit in ["day", "week", "month", "year"]):
                return "time_to_event"
            return "continuous"
        if param_type in {"PERCENTAGE", "PROPORTION"}:
            return "binary"
        if param_type in {"NUMBER", "COUNT"}:
            result_text = f"{title} {description}".lower()
            if any(
                hint in result_text
                for hint in ["participants with", "patients with", "subjects with", "responders"]
            ):
                return "binary"

        return ""

    @staticmethod
    def _infer_endpoint_type_from_text(text: str) -> str:
        text_lower = text.lower()

        time_to_event_patterns = [
            r"\btime\s+to\b",
            r"\boverall\s+survival\b|\bos\b",
            r"\bprogression[-\s]*free\s+survival\b|\bpfs\b",
            r"\bdisease[-\s]*free\s+survival\b|\bdfs\b",
            r"\bevent[-\s]*free\s+survival\b|\befs\b",
            r"\brecurrence[-\s]*free\s+survival\b|\brfs\b",
            r"\bduration\s+of\s+(response|remission|survival)\b",
            r"\btime\s+from\b",
            r"\bmedian\s+(survival|duration|time)\b",
        ]
        binary_patterns = [
            r"\bobjective\s+response\s+rate\b|\borr\b",
            r"\bcomplete\s+response\s+rate\b|\bcr\s+rate\b",
            r"\bclinical\s+benefit\s+rate\b|\bcbr\b",
            r"\bresponse\s+rate\b",
            r"\bremission\s+rate\b",
            r"\bproportion\b|\bpercentage\b|\bincidence\b|\bprevalence\b",
            r"\bparticipants\s+with\b|\bpatients\s+with\b|\bsubjects\s+with\b",
        ]
        generic_binary_patterns = [r"\brate\b"]
        continuous_patterns = [
            r"\bchange\s+from\s+baseline\b|\bchange\s+in\b",
            r"\bmean\b|\baverage\b",
            r"\bscore\b|\bscale\b|\blevel\b|\bconcentration\b",
            r"\bvolume\b|\bsize\b|\bweight\b|\bindex\b",
            r"\bblood\s+pressure\b|\bheart\s+rate\b|\btemperature\b",
        ]
        composite_patterns = [
            r"\bcomposite\b",
            r"\bmajor\s+adverse\s+cardiac\s+events?\b|\bmace\b",
        ]

        for pattern in time_to_event_patterns:
            if re.search(pattern, text_lower):
                return "time_to_event"
        for pattern in binary_patterns:
            if re.search(pattern, text_lower):
                return "binary"
        for pattern in continuous_patterns:
            if re.search(pattern, text_lower):
                return "continuous"
        for pattern in generic_binary_patterns:
            if re.search(pattern, text_lower):
                return "binary"
        for pattern in composite_patterns:
            if re.search(pattern, text_lower):
                return "composite"

        return ""

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()

    @staticmethod
    def _extract_phase(protocol: dict) -> str:
        phases = protocol.get("designModule", {}).get("phases", []) or []
        return ", ".join(phases)

    @staticmethod
    def _extract_study_design(protocol: dict) -> str:
        design_module = protocol.get("designModule", {})
        design_info = design_module.get("designInfo", {})

        design_parts = [
            design_module.get("studyType", ""),
            design_info.get("allocation", ""),
            design_info.get("interventionModel", ""),
            design_info.get("maskingInfo", {}).get("masking", ""),
            design_info.get("primaryPurpose", ""),
            design_info.get("observationalModel", ""),
            design_info.get("timePerspective", ""),
        ]
        return " | ".join(part for part in design_parts if part)

    @staticmethod
    def _extract_trial_objective(study: dict) -> str:
        results_section = study.get("resultsSection", {})
        objectives = []

        outcome_measures_module = results_section.get("outcomeMeasuresModule", {})
        for measure in outcome_measures_module.get("outcomeMeasures", []) or []:
            objective = measure.get("nonInferiorityType", "")
            if objective:
                objectives.append(objective)

        outcome_analysis_module = results_section.get("outcomeAnalysisModule", {})
        for analysis in outcome_analysis_module.get("outcomeAnalyses", []) or []:
            objective = analysis.get("nonInferiorityType", "")
            if objective:
                objectives.append(objective)

        if objectives:
            return ", ".join(dict.fromkeys(objectives))

        return ClinicalTrialsClient._infer_trial_objective_from_protocol(study)

    @staticmethod
    def _infer_trial_objective_from_protocol(study: dict) -> str:
        protocol = study.get("protocolSection", {})
        text_parts = []

        description_module = protocol.get("descriptionModule", {})
        text_parts.extend(
            [
                description_module.get("briefSummary", ""),
                description_module.get("detailedDescription", ""),
            ]
        )

        design_module = protocol.get("designModule", {})
        design_info = design_module.get("designInfo", {})
        text_parts.extend(
            [
                design_info.get("allocation", ""),
                design_info.get("interventionModel", ""),
                design_info.get("primaryPurpose", ""),
            ]
        )

        text = " ".join(part for part in text_parts if part).lower()
        if "non-inferiority" in text or "noninferiority" in text:
            return "NON_INFERIORITY"
        if "equivalence" in text or "equivalent" in text:
            return "EQUIVALENCE"
        if "superiority" in text or "superior" in text:
            return "SUPERIORITY"
        return ""


def demo():
    client = ClinicalTrialsClient()
    records = client.fetch_trial_info(
        drug_name="trastuzumab",
        disease_name="breast cancer",
        max_results=5,
    )
    for record in records[:10]:
        print(record)


if __name__ == "__main__":
    demo()
