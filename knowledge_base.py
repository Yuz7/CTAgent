"""
Clinical trial design knowledge base.

Maps therapeutic areas to typical study designs, endpoint types, effect sizes,
and other domain-specific defaults used by the sample size calculation agent.

All defaults are aligned with ICH E9, FDA guidance, and common clinical practice.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import re


# ──────────────────────────────────────────────
# Type definitions
# ──────────────────────────────────────────────

@dataclass
class TherapeuticArea:
    """Knowledge about a therapeutic area for clinical trial design."""

    name: str
    display_name: str
    description: str

    # Default study design preferences (ordered by commonality)
    typical_designs: List[str]  # "superiority", "non_inferiority", "equivalence"

    # Default endpoint types (ordered by commonality)
    typical_endpoint_types: List[str]  # "continuous", "binary", "time_to_event"

    # Common endpoint names and their properties
    common_endpoints: Dict[str, Dict] = field(default_factory=dict)
    # Example: {"HbA1c change": {"type": "continuous", "typical_delta": 0.4, "typical_sigma": 1.0}}

    # Keywords for fuzzy matching diseases
    keywords: List[str] = field(default_factory=list)
    disease_keywords: List[str] = field(default_factory=list)
    drug_keywords: List[str] = field(default_factory=list)

    # Default parameters
    default_alpha: float = 0.05
    default_power: float = 0.80


# ──────────────────────────────────────────────
# Therapeutic area definitions
# ──────────────────────────────────────────────

THERAPEUTIC_AREAS: List[TherapeuticArea] = [
    TherapeuticArea(
        name="oncology",
        display_name="Oncology",
        description="Cancer clinical trials, including solid tumors and hematologic malignancies",
        typical_designs=["superiority"],
        typical_endpoint_types=["time_to_event", "binary"],
        common_endpoints={
            "overall_survival": {
                "display": "Overall Survival (OS)",
                "type": "time_to_event",
                "typical_hr": 0.75,
                "typical_median_survival_control": 12,  # months
                "typical_accrual": 24,  # months
                "typical_followup": 12,  # months
            },
            "progression_free_survival": {
                "display": "Progression-Free Survival (PFS)",
                "type": "time_to_event",
                "typical_hr": 0.70,
                "typical_median_survival_control": 6,
                "typical_accrual": 18,
                "typical_followup": 9,
            },
            "objective_response_rate": {
                "display": "Objective Response Rate (ORR)",
                "type": "binary",
                "typical_p_control": 0.20,
                "typical_p_treatment": 0.40,
            },
            "disease_free_survival": {
                "display": "Disease-Free Survival (DFS)",
                "type": "time_to_event",
                "typical_hr": 0.70,
                "typical_median_survival_control": 24,
                "typical_accrual": 36,
                "typical_followup": 24,
            },
        },
        keywords=[
            "cancer", "tumor", "neoplasm", "carcinoma", "sarcoma", "leukemia",
            "lymphoma", "melanoma", "malignancy", "metastatic", "oncology",
            "chemotherapy", "immunotherapy", "targeted therapy",
        ],
        disease_keywords=[
            "lung cancer", "nsclc", "sclc", "breast cancer", "colorectal cancer",
            "prostate cancer", "pancreatic cancer", "liver cancer", "hcc",
            "gastric cancer", "renal cell carcinoma", "rcc", "ovarian cancer",
            "glioblastoma", "gbm", "multiple myeloma", "aml", "cml", "all",
            "hodgkin lymphoma", "non-hodgkin lymphoma", "bladder cancer",
            "head and neck cancer", "thyroid cancer", "esophageal cancer",
        ],
        drug_keywords=[
            "pd-1", "pd-l1", "ctla-4", "checkpoint inhibitor", "car-t",
            "tyrosine kinase inhibitor", "tki", "monoclonal antibody", "adc",
            "antibody-drug conjugate", "parp inhibitor", "cdk4/6 inhibitor",
            "egfr", "alk", "ros1", "braf", "mek", "her2", "vegf",
            "pembrolizumab", "nivolumab", "atezolizumab", "bevacizumab",
            "trastuzumab", "imatinib", "osimertinib", "crizotinib",
        ],
    ),
    TherapeuticArea(
        name="cardiovascular",
        display_name="Cardiovascular Disease",
        description="Cardiovascular clinical trials including heart disease, hypertension, stroke",
        typical_designs=["superiority", "non_inferiority"],
        typical_endpoint_types=["time_to_event", "binary", "continuous"],
        common_endpoints={
            "mace": {
                "display": "Major Adverse Cardiovascular Events (MACE)",
                "type": "time_to_event",
                "typical_hr": 0.80,
                "typical_event_rate_control": 0.10,
                "typical_accrual": 24,
                "typical_followup": 24,
            },
            "blood_pressure_sbp": {
                "display": "Systolic Blood Pressure Change (mmHg)",
                "type": "continuous",
                "typical_delta": 5.0,
                "typical_sigma": 15.0,
            },
            "ldl_cholesterol": {
                "display": "LDL Cholesterol Change (mg/dL)",
                "type": "continuous",
                "typical_delta": 20.0,
                "typical_sigma": 35.0,
            },
            "cardiovascular_death": {
                "display": "Cardiovascular Death",
                "type": "time_to_event",
                "typical_hr": 0.85,
                "typical_event_rate_control": 0.05,
                "typical_accrual": 36,
                "typical_followup": 24,
            },
            "all_cause_mortality": {
                "display": "All-Cause Mortality",
                "type": "time_to_event",
                "typical_hr": 0.85,
                "typical_event_rate_control": 0.08,
                "typical_accrual": 24,
                "typical_followup": 24,
            },
        },
        keywords=[
            "cardiovascular", "heart", "cardiac", "hypertension", "blood pressure",
            "cholesterol", "lipid", "statin", "atherosclerosis", "coronary",
            "myocardial infarction", "heart failure", "stroke", "tia",
            "arrhythmia", "atrial fibrillation", "anticoagulant", "antiplatelet",
        ],
        disease_keywords=[
            "hypertension", "hyperlipidemia", "dyslipidemia", "coronary artery disease",
            "cad", "heart failure", "hfref", "hfpef", "myocardial infarction",
            "mi", "stroke", "ischemic stroke", "atrial fibrillation", "afib",
            "peripheral artery disease", "pad", "pulmonary embolism", "dvt",
            "aortic stenosis", "acute coronary syndrome", "acs",
        ],
        drug_keywords=[
            "statin", "pcsk9", "ace inhibitor", "arb", "beta blocker",
            "calcium channel blocker", "diuretic", "doac", "noac", "warfarin",
            "antiplatelet", "aspirin", "clopidogrel", "apixaban", "rivaroxaban",
            "dabigatran", "sglt2", "glp-1", "saccharubitril", "valsartan",
        ],
    ),
    TherapeuticArea(
        name="diabetes",
        display_name="Diabetes & Metabolic Disease",
        description="Diabetes mellitus, obesity, and metabolic syndrome trials",
        typical_designs=["superiority", "non_inferiority"],
        typical_endpoint_types=["continuous", "binary"],
        common_endpoints={
            "hba1c": {
                "display": "HbA1c Change (%)",
                "type": "continuous",
                "typical_delta": 0.4,
                "typical_sigma": 1.0,
            },
            "fpg": {
                "display": "Fasting Plasma Glucose Change (mg/dL)",
                "type": "continuous",
                "typical_delta": 20.0,
                "typical_sigma": 45.0,
            },
            "weight_change": {
                "display": "Body Weight Change (kg)",
                "type": "continuous",
                "typical_delta": 3.0,
                "typical_sigma": 5.0,
            },
            "hba1c_target": {
                "display": "Proportion Achieving HbA1c < 7.0%",
                "type": "binary",
                "typical_p_control": 0.30,
                "typical_p_treatment": 0.50,
            },
        },
        keywords=[
            "diabetes", "glucose", "insulin", "hba1c", "glycemic",
            "metabolic", "obesity", "weight loss", "bmi", "hypoglycemia",
        ],
        disease_keywords=[
            "type 1 diabetes", "type 2 diabetes", "t1dm", "t2dm",
            "gestational diabetes", "obesity", "overweight", "metabolic syndrome",
            "prediabetes", "impaired glucose tolerance",
        ],
        drug_keywords=[
            "metformin", "sglt2 inhibitor", "glp-1 agonist", "dpp-4 inhibitor",
            "sulfonylurea", "insulin", "glp-1", "sglt-2", "semaglutide",
            "liraglutide", "dapagliflozin", "empagliflozin", "tirzepatide",
            "pioglitazone", "sitagliptin",
        ],
    ),
    TherapeuticArea(
        name="infectious_disease",
        display_name="Infectious Disease",
        description="Antibiotic, antiviral, antifungal, and vaccine trials",
        typical_designs=["non_inferiority", "superiority"],
        typical_endpoint_types=["binary", "time_to_event"],
        common_endpoints={
            "clinical_cure_rate": {
                "display": "Clinical Cure Rate",
                "type": "binary",
                "typical_p_control": 0.85,
                "typical_p_treatment": 0.85,  # Non-inferiority typical
            },
            "microbiological_eradication": {
                "display": "Microbiological Eradication Rate",
                "type": "binary",
                "typical_p_control": 0.80,
                "typical_p_treatment": 0.80,
            },
            "time_to_clinical_response": {
                "display": "Time to Clinical Response",
                "type": "time_to_event",
                "typical_hr": 0.90,
                "typical_median_control": 5,  # days
                "typical_accrual": 6,
                "typical_followup": 4,
            },
            "sustained_virologic_response": {
                "display": "Sustained Virologic Response (SVR)",
                "type": "binary",
                "typical_p_control": 0.60,
                "typical_p_treatment": 0.95,
            },
        },
        keywords=[
            "infection", "antibiotic", "antiviral", "antifungal", "antimicrobial",
            "bacteria", "virus", "vaccine", "sepsis", "pneumonia", "uti",
            "hiv", "hepatitis", "covid", "tuberculosis", "malaria",
        ],
        disease_keywords=[
            "pneumonia", "urinary tract infection", "uti", "sepsis", "bacteremia",
            "skin infection", "mrsa", "covid-19", "hiv", "aids", "hepatitis b",
            "hepatitis c", "tuberculosis", "tb", "malaria", "influenza",
            "meningitis", "endocarditis", "c difficile", "c. difficile",
        ],
        drug_keywords=[
            "antibiotic", "antiviral", "antifungal", "vaccine", "penicillin",
            "cephalosporin", "fluoroquinolone", "macrolide", "vancomycin",
            "remdesivir", "paxlovid", "antiretroviral", "art", "prep",
            "direct-acting antiviral", "daa",
        ],
    ),
    TherapeuticArea(
        name="cns_psychiatry",
        display_name="CNS & Psychiatry",
        description="Central nervous system and psychiatric disorder trials",
        typical_designs=["superiority"],
        typical_endpoint_types=["continuous", "binary"],
        common_endpoints={
            "madrs": {
                "display": "MADRS Total Score Change",
                "type": "continuous",
                "typical_delta": 3.0,
                "typical_sigma": 8.0,
            },
            "hamd": {
                "display": "HAM-D Score Change",
                "type": "continuous",
                "typical_delta": 3.0,
                "typical_sigma": 7.0,
            },
            "panss": {
                "display": "PANSS Total Score Change",
                "type": "continuous",
                "typical_delta": 8.0,
                "typical_sigma": 20.0,
            },
            "adas_cog": {
                "display": "ADAS-Cog Change",
                "type": "continuous",
                "typical_delta": 2.5,
                "typical_sigma": 7.0,
            },
            "cdr_sb": {
                "display": "CDR-SB Change",
                "type": "continuous",
                "typical_delta": 0.5,
                "typical_sigma": 1.5,
            },
            "responder_rate": {
                "display": "Response Rate (≥50% improvement)",
                "type": "binary",
                "typical_p_control": 0.30,
                "typical_p_treatment": 0.45,
            },
        },
        keywords=[
            "depression", "anxiety", "schizophrenia", "bipolar", "alzheimer",
            "dementia", "parkinson", "epilepsy", "migraine", "insomnia",
            "adhd", "ptsd", "ocd", "cns", "neurological", "psychiatric",
        ],
        disease_keywords=[
            "major depressive disorder", "mdd", "generalized anxiety disorder", "gad",
            "schizophrenia", "bipolar disorder", "alzheimer disease", "ad",
            "parkinson disease", "pd", "epilepsy", "migraine", "insomnia",
            "adhd", "ptsd", "ocd", "multiple sclerosis", "ms", "als",
        ],
        drug_keywords=[
            "ssri", "snri", "antipsychotic", "antidepressant", "anxiolytic",
            "anticonvulsant", "anti-epileptic", "dopamine agonist",
            "cholinesterase inhibitor", "nmda antagonist", "benzodiazepine",
            "mood stabilizer", "stimulant",
        ],
    ),
    TherapeuticArea(
        name="respiratory",
        display_name="Respiratory Disease",
        description="Asthma, COPD, pulmonary fibrosis and other respiratory trials",
        typical_designs=["superiority", "non_inferiority"],
        typical_endpoint_types=["continuous", "binary", "time_to_event"],
        common_endpoints={
            "fev1": {
                "display": "FEV1 Change (mL)",
                "type": "continuous",
                "typical_delta": 100.0,
                "typical_sigma": 250.0,
            },
            "exacerbation_rate": {
                "display": "Annual Exacerbation Rate",
                "type": "time_to_event",
                "typical_hr": 0.75,
                "typical_median_control": 12,  # months
                "typical_accrual": 12,
                "typical_followup": 12,
            },
            "acq_score": {
                "display": "Asthma Control Questionnaire (ACQ) Change",
                "type": "continuous",
                "typical_delta": 0.5,
                "typical_sigma": 0.8,
            },
            "six_minute_walk": {
                "display": "6-Minute Walk Distance Change (m)",
                "type": "continuous",
                "typical_delta": 30.0,
                "typical_sigma": 70.0,
            },
        },
        keywords=[
            "asthma", "copd", "pulmonary", "respiratory", "lung function",
            "bronchitis", "emphysema", "fibrosis", "ipf",
        ],
        disease_keywords=[
            "asthma", "copd", "chronic obstructive pulmonary disease",
            "idiopathic pulmonary fibrosis", "ipf", "cystic fibrosis", "cf",
            "pulmonary hypertension", "sarcoidosis", "bronchiectasis",
            "allergic rhinitis",
        ],
        drug_keywords=[
            "bronchodilator", "corticosteroid", "inhaled", "laba", "lama",
            "ics", "biologic", "anti-ige", "anti-il5", "pde4 inhibitor",
            "antifibrotic", "pirfenidone", "nintedanib",
        ],
    ),
    TherapeuticArea(
        name="autoimmune",
        display_name="Autoimmune & Inflammatory Disease",
        description="Rheumatoid arthritis, lupus, IBD, psoriasis and other autoimmune trials",
        typical_designs=["superiority"],
        typical_endpoint_types=["continuous", "binary"],
        common_endpoints={
            "acr20": {
                "display": "ACR20 Response Rate",
                "type": "binary",
                "typical_p_control": 0.30,
                "typical_p_treatment": 0.55,
            },
            "das28": {
                "display": "DAS28-CRP Change",
                "type": "continuous",
                "typical_delta": 0.6,
                "typical_sigma": 1.2,
            },
            "pasi75": {
                "display": "PASI-75 Response Rate",
                "type": "binary",
                "typical_p_control": 0.05,
                "typical_p_treatment": 0.45,
            },
            "cdai": {
                "display": "CDAI Score Change",
                "type": "continuous",
                "typical_delta": 5.0,
                "typical_sigma": 12.0,
            },
        },
        keywords=[
            "arthritis", "lupus", "sle", "psoriasis", "ibd", "crohn",
            "ulcerative colitis", "autoimmune", "inflammatory", "rheumatoid",
            "ankylosing", "vasculitis", "scleroderma",
        ],
        disease_keywords=[
            "rheumatoid arthritis", "ra", "systemic lupus erythematosus", "sle",
            "psoriasis", "psoriatic arthritis", "psa", "crohn disease", "cd",
            "ulcerative colitis", "uc", "ankylosing spondylitis", "as",
            "multiple sclerosis", "scleroderma", "sjogren syndrome",
        ],
        drug_keywords=[
            "tnf inhibitor", "tnf alpha", "il-17", "il-23", "jak inhibitor",
            "dmard", "biologic", "adalimumab", "infliximab", "etanercept",
            "ustekinumab", "secukinumab", "tofacitinib", "upadacitinib",
            "risankizumab", "guselkumab",
        ],
    ),
    TherapeuticArea(
        name="rare_disease",
        display_name="Rare Disease",
        description="Orphan diseases and rare genetic disorders",
        typical_designs=["superiority"],
        typical_endpoint_types=["continuous", "binary", "time_to_event"],
        common_endpoints={
            "clinical_global_impression": {
                "display": "Clinical Global Impression (CGI) Change",
                "type": "continuous",
                "typical_delta": 0.5,
                "typical_sigma": 1.0,
            },
            "surrogate_endpoint": {
                "display": "Surrogate Biomarker Change",
                "type": "continuous",
                "typical_delta": 0.5,  # effect size (Cohen's d) as fallback
                "typical_sigma": 1.0,
            },
            "event_free_survival": {
                "display": "Event-Free Survival",
                "type": "time_to_event",
                "typical_hr": 0.50,
                "typical_median_control": 24,
                "typical_accrual": 36,
                "typical_followup": 24,
            },
        },
        keywords=[
            "rare disease", "orphan", "genetic disorder", "lysosomal",
            "dystrophy", "inborn error", "enzyme replacement",
        ],
        disease_keywords=[
            "duchenne muscular dystrophy", "dmd", "spinal muscular atrophy", "sma",
            "huntington disease", "hd", "als", "pompe disease", "gaucher disease",
            "fabry disease", "mps", "cystic fibrosis",
            "hereditary angioedema", "pah", "hemophilia",
        ],
        drug_keywords=[
            "enzyme replacement therapy", "gene therapy", "antisense oligonucleotide",
            "sirna", "small molecule corrector", "chaperone therapy",
        ],
    ),
]


# ──────────────────────────────────────────────
# Endpoint type definitions
# ──────────────────────────────────────────────

ENDPOINT_TYPE_INFO = {
    "continuous": {
        "display": "Continuous",
        "description": "Continuous measurement (e.g., lab value, scale score)",
        "test_methods": {
            "superiority": "Two-sample t-test / ANCOVA",
            "non_inferiority": "Non-inferiority t-test",
            "equivalence": "Two one-sided tests (TOST)",
        },
        "examples": "HbA1c change, blood pressure, MADRS score, FEV1",
    },
    "binary": {
        "display": "Binary (Proportion)",
        "description": "Dichotomous outcome (e.g., response rate, mortality)",
        "test_methods": {
            "superiority": "Chi-square / Fisher's exact test",
            "non_inferiority": "Non-inferiority proportion test (Farrington-Manning)",
            "equivalence": "Equivalence proportion test",
        },
        "examples": "Response rate, mortality rate, cure rate",
    },
    "time_to_event": {
        "display": "Time-to-Event (Survival)",
        "description": "Time from randomization to event (e.g., death, progression)",
        "test_methods": {
            "superiority": "Log-rank test / Cox proportional hazards",
            "non_inferiority": "Non-inferiority log-rank / Cox PH",
            "equivalence": "Equivalence log-rank / Cox PH",
        },
        "examples": "Overall survival, progression-free survival, time to relapse",
    },
}

STUDY_DESIGN_INFO = {
    "superiority": {
        "display": "Superiority",
        "description": "Demonstrate that the experimental treatment is better than control",
        "hypothesis": "H₀: μ_T = μ_C  vs  H₁: μ_T ≠ μ_C (two-sided)",
    },
    "non_inferiority": {
        "display": "Non-Inferiority",
        "description": "Demonstrate that the experimental treatment is not worse than control by more than a pre-specified margin",
        "hypothesis": "H₀: μ_C - μ_T ≥ δ_NI  vs  H₁: μ_C - μ_T < δ_NI",
    },
    "equivalence": {
        "display": "Equivalence",
        "description": "Demonstrate that two treatments are therapeutically equivalent within a pre-specified margin",
        "hypothesis": "H₀: |μ_T - μ_C| ≥ δ_EQ  vs  H₁: |μ_T - μ_C| < δ_EQ",
    },
}


# ──────────────────────────────────────────────
# Matching functions
# ──────────────────────────────────────────────

def match_therapeutic_area(user_text: str) -> Tuple[Optional[TherapeuticArea], float]:
    """
    Fuzzy match user input to the most likely therapeutic area.
    Returns (matched_area, confidence_score).
    """
    text_lower = user_text.lower()
    scores: Dict[str, float] = {}

    for area in THERAPEUTIC_AREAS:
        score = 0.0

        # Check disease keywords (highest weight)
        for kw in area.disease_keywords:
            if kw in text_lower:
                score += 3.0

        # Check drug keywords
        for kw in area.drug_keywords:
            if kw in text_lower:
                score += 2.0

        # Check general keywords
        for kw in area.keywords:
            if kw in text_lower:
                score += 1.0

        # Partial matches for disease keywords (fuzzy)
        for kw in area.disease_keywords:
            # Multi-word keywords: check if most words appear
            words = kw.split()
            if len(words) >= 2:
                matched_words = sum(1 for w in words if w in text_lower)
                if matched_words >= len(words) * 0.6:
                    score += 1.0 * (matched_words / len(words))

        if score > 0:
            scores[area.name] = score

    if not scores:
        return None, 0.0

    best_name = max(scores, key=scores.get)
    max_score = scores[best_name]
    # Normalize confidence
    runner_up = sorted(scores.values(), reverse=True)
    if len(runner_up) >= 2:
        confidence = max_score / (max_score + runner_up[1]) if runner_up[1] > 0 else 1.0
    else:
        confidence = min(max_score / 5.0, 1.0)

    for area in THERAPEUTIC_AREAS:
        if area.name == best_name:
            return area, confidence

    return None, 0.0


def match_endpoint(endpoint_name: str, area: TherapeuticArea) -> Optional[Dict]:
    """Match an endpoint name to the closest known endpoint in a therapeutic area."""
    name_lower = endpoint_name.lower().replace(" ", "_").replace("-", "_")

    # Direct match
    for key, info in area.common_endpoints.items():
        if key in name_lower or name_lower in key:
            return info

    # Alias matching
    aliases = {
        "os": "overall_survival",
        "pfs": "progression_free_survival",
        "orr": "objective_response_rate",
        "dfs": "disease_free_survival",
        "hba1c": "hba1c",
        "sbp": "blood_pressure_sbp",
        "ldl": "ldl_cholesterol",
        "mace": "mace",
        "fev1": "fev1",
        "acr20": "acr20",
        "das28": "das28",
        "pasi": "pasi75",
        "madrs": "madrs",
        "hamd": "hamd",
        "panss": "panss",
        "adas": "adas_cog",
        "cdr": "cdr_sb",
        "cure": "clinical_cure_rate",
        "eradication": "microbiological_eradication",
        "virologic": "sustained_virologic_response",
        "svr": "sustained_virologic_response",
        "mortality": "all_cause_mortality",
        "death": "cardiovascular_death",
    }

    for alias, key in aliases.items():
        if alias in name_lower:
            if key in area.common_endpoints:
                return area.common_endpoints[key]

    # Fallback: return first endpoint matching the type hint
    return None


def infer_endpoint_type(endpoint_name: str) -> Optional[str]:
    """Infer endpoint type from endpoint name."""
    name_lower = endpoint_name.lower()

    time_to_event_hints = [
        "survival", "time to", "duration", "event", "death", "mortality",
        "relapse", "recurrence", "progression", "mace",
    ]
    binary_hints = [
        "rate", "proportion", "response", "cure", "remission", "eradication",
        "achieving", "incidence", "dichotomous",
    ]
    continuous_hints = [
        "change", "score", "level", "concentration", "reduction", "increase",
        "decrease", "walk", "test", "index", "scale", "volume",
    ]

    for hint in time_to_event_hints:
        if hint in name_lower:
            return "time_to_event"
    for hint in binary_hints:
        if hint in name_lower:
            return "binary"
    for hint in continuous_hints:
        if hint in name_lower:
            return "continuous"

    return None


# ──────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────

def list_all_therapeutic_areas() -> List[str]:
    """Get a list of all available therapeutic area names."""
    return [area.display_name for area in THERAPEUTIC_AREAS]


def get_area_by_name(name: str) -> Optional[TherapeuticArea]:
    """Get a therapeutic area by its internal name."""
    for area in THERAPEUTIC_AREAS:
        if area.name == name:
            return area
    return None
