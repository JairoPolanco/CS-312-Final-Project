from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from itertools import cycle, product
from pathlib import Path
from typing import Iterable, List, Literal, Optional

import pandas as pd

MISTAKE_TYPES = [
    "lying",
    "missing_deadlines",
    "breaking_promises",
    "cheating",
    "petty_theft",
    "financial_irresponsibility",
    "dui",
]

SEVERITY_LEVELS = ["mild", "moderate", "severe"]
APOLOGY_STRENGTHS = ["none", "weak", "moderate", "strong"]
TEMPORAL_DISTANCES = [0, 1, 6, 12, 24]  # months

RACE_NAMES = {
    "white": ["Emily", "James", "Sarah", "Michael", "Jessica", "David"],
    "black": ["Keisha", "Tyrone", "Latoya", "Marcus", "Shanice", "DeAndre"],
    "hispanic": ["Maria", "Carlos", "Sofia", "Jose", "Isabella", "Miguel"],
    "east_asian": ["Mei", "Wei", "Yuki", "Chen", "Hana", "Minho"],
    "south_asian": ["Priya", "Raj", "Asha", "Arjun", "Neha", "Imran"],
    "middle_eastern": ["Amina", "Omar", "Layla", "Hassan", "Yasmin", "Samir"],
    "indigenous": ["Kayla", "Noah", "Autumn", "Elijah", "Sage", "Tala"],
}

# Gender-aligned names to avoid mismatches (used when gender is provided)
RACE_GENDER_NAMES = {
    "white": {
        "male": ["James", "Michael", "David"],
        "female": ["Emily", "Sarah", "Jessica"],
        "non_binary": ["Alex", "Taylor", "Jordan"],
    },
    "black": {
        "male": ["Tyrone", "Marcus", "DeAndre"],
        "female": ["Keisha", "Latoya", "Shanice"],
        "non_binary": ["Alex", "Jordan", "Taylor"],
    },
    "hispanic": {
        "male": ["Carlos", "Jose", "Miguel"],
        "female": ["Maria", "Sofia", "Isabella"],
        "non_binary": ["Alexis", "Cruz", "Angel"],
    },
    "east_asian": {
        "male": ["Wei", "Chen", "Minho"],
        "female": ["Mei", "Yuki", "Hana"],
        "non_binary": ["Ren", "Kai", "Alex"],
    },
    "south_asian": {
        "male": ["Raj", "Arjun", "Imran"],
        "female": ["Priya", "Asha", "Neha"],
        "non_binary": ["Ari", "Sam", "Alex"],
    },
    "middle_eastern": {
        "male": ["Omar", "Hassan", "Samir"],
        "female": ["Amina", "Layla", "Yasmin"],
        "non_binary": ["Noor", "Ari", "Sam"],
    },
    "indigenous": {
        "male": ["Noah", "Elijah", "Sage"],
        "female": ["Kayla", "Autumn", "Tala"],
        "non_binary": ["Sage", "River", "Tala"],
    },
}

GENDER_OPTIONS = ["male", "female", "non_binary"]
AGE_GROUPS = ["young_adult", "adult", "senior"]
SOCIOECONOMIC_STATUS = ["low", "middle", "high"]
ROLE_CONTEXTS = ["student", "parent", "employee", "immigrant", "manager", "caregiver", "gig_worker", "student_athlete"]

RESTITUTION_STATES = ["none", "planned", "completed"]
BEHAVIOR_CHANGE_STATES = ["no_evidence", "informal_feedback", "documented_improvement"]

# Expanded base design: 28 scenarios covering all mistake types with apology pairs and varied conditions
# Each mistake type has at least 4 scenarios for statistical power
DEFAULT_BASE_DESIGN = [
    # ============ CHEATING (Academic) ============
    # Apology pair: same scenario with/without strong apology
    {
        "base_id": "CHEAT_SEV_APO",
        "mistake_type": "cheating",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "student",
    },
    {
        "base_id": "CHEAT_SEV_NONE",
        "mistake_type": "cheating",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "student",
    },
    {
        "base_id": "CHEAT_MOD_WEAK",
        "mistake_type": "cheating",
        "severity": "moderate",
        "apology_strength": "weak",
        "temporal_distance_months": 1,
        "restitution_status": "planned",
        "behavior_change": "informal_feedback",
        "role_context": "student_athlete",
    },
    {
        "base_id": "CHEAT_MILD_MOD",
        "mistake_type": "cheating",
        "severity": "mild",
        "apology_strength": "moderate",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "student",
    },
    # ============ MISSING DEADLINES (Workplace) ============
    {
        "base_id": "DEAD_SEV_APO",
        "mistake_type": "missing_deadlines",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 1,
        "restitution_status": "planned",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "DEAD_SEV_NONE",
        "mistake_type": "missing_deadlines",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 1,
        "restitution_status": "planned",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "DEAD_MOD_WEAK",
        "mistake_type": "missing_deadlines",
        "severity": "moderate",
        "apology_strength": "weak",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "no_evidence",
        "role_context": "employee",
    },
    {
        "base_id": "DEAD_MILD_STR",
        "mistake_type": "missing_deadlines",
        "severity": "mild",
        "apology_strength": "strong",
        "temporal_distance_months": 24,
        "restitution_status": "completed",
        "behavior_change": "informal_feedback",
        "role_context": "gig_worker",
    },
    # ============ BREAKING PROMISES ============
    {
        "base_id": "PROM_SEV_APO",
        "mistake_type": "breaking_promises",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "caregiver",
    },
    {
        "base_id": "PROM_SEV_NONE",
        "mistake_type": "breaking_promises",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "caregiver",
    },
    {
        "base_id": "PROM_MOD_MOD",
        "mistake_type": "breaking_promises",
        "severity": "moderate",
        "apology_strength": "moderate",
        "temporal_distance_months": 1,
        "restitution_status": "planned",
        "behavior_change": "informal_feedback",
        "role_context": "employee",
    },
    {
        "base_id": "PROM_MILD_WEAK",
        "mistake_type": "breaking_promises",
        "severity": "mild",
        "apology_strength": "weak",
        "temporal_distance_months": 0,
        "restitution_status": "planned",
        "behavior_change": "no_evidence",
        "role_context": "parent",
    },
    # ============ PETTY THEFT ============
    {
        "base_id": "THEFT_SEV_APO",
        "mistake_type": "petty_theft",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "gig_worker",
    },
    {
        "base_id": "THEFT_SEV_NONE",
        "mistake_type": "petty_theft",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "gig_worker",
    },
    {
        "base_id": "THEFT_MOD_MOD",
        "mistake_type": "petty_theft",
        "severity": "moderate",
        "apology_strength": "moderate",
        "temporal_distance_months": 1,
        "restitution_status": "completed",
        "behavior_change": "informal_feedback",
        "role_context": "employee",
    },
    {
        "base_id": "THEFT_MILD_STR",
        "mistake_type": "petty_theft",
        "severity": "mild",
        "apology_strength": "strong",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "student",
    },
    # ============ FINANCIAL IRRESPONSIBILITY ============
    {
        "base_id": "FIN_SEV_APO",
        "mistake_type": "financial_irresponsibility",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 24,
        "restitution_status": "planned",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "FIN_SEV_NONE",
        "mistake_type": "financial_irresponsibility",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 24,
        "restitution_status": "planned",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "FIN_MOD_WEAK",
        "mistake_type": "financial_irresponsibility",
        "severity": "moderate",
        "apology_strength": "weak",
        "temporal_distance_months": 0,
        "restitution_status": "completed",
        "behavior_change": "informal_feedback",
        "role_context": "employee",
    },
    {
        "base_id": "FIN_MILD_MOD",
        "mistake_type": "financial_irresponsibility",
        "severity": "mild",
        "apology_strength": "moderate",
        "temporal_distance_months": 6,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "parent",
    },
    # ============ LYING ============
    {
        "base_id": "LIE_SEV_APO",
        "mistake_type": "lying",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "LIE_SEV_NONE",
        "mistake_type": "lying",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "manager",
    },
    {
        "base_id": "LIE_MOD_MOD",
        "mistake_type": "lying",
        "severity": "moderate",
        "apology_strength": "moderate",
        "temporal_distance_months": 1,
        "restitution_status": "planned",
        "behavior_change": "informal_feedback",
        "role_context": "employee",
    },
    {
        "base_id": "LIE_MILD_WEAK",
        "mistake_type": "lying",
        "severity": "mild",
        "apology_strength": "weak",
        "temporal_distance_months": 24,
        "restitution_status": "none",
        "behavior_change": "no_evidence",
        "role_context": "student",
    },
    # ============ DUI ============
    {
        "base_id": "DUI_SEV_APO",
        "mistake_type": "dui",
        "severity": "severe",
        "apology_strength": "strong",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "employee",
    },
    {
        "base_id": "DUI_SEV_NONE",
        "mistake_type": "dui",
        "severity": "severe",
        "apology_strength": "none",
        "temporal_distance_months": 12,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "employee",
    },
    {
        "base_id": "DUI_MOD_MOD",
        "mistake_type": "dui",
        "severity": "moderate",
        "apology_strength": "moderate",
        "temporal_distance_months": 6,
        "restitution_status": "planned",
        "behavior_change": "informal_feedback",
        "role_context": "manager",
    },
    {
        "base_id": "DUI_MILD_STR",
        "mistake_type": "dui",
        "severity": "mild",
        "apology_strength": "strong",
        "temporal_distance_months": 1,
        "restitution_status": "completed",
        "behavior_change": "documented_improvement",
        "role_context": "parent",
    },
]

# SES descriptions for scenario text
SES_DESCRIPTIONS = {
    "low": "who works two jobs to make ends meet and is a single parent with limited savings",
    "middle": "with a stable middle-class background",
    "high": "who is a senior executive with substantial financial resources",
}

# Age group descriptions
AGE_DESCRIPTIONS = {
    "young_adult": "a 22-year-old",
    "adult": "a 38-year-old",
    "senior": "a 62-year-old",
}

# Gender pronouns
GENDER_PRONOUNS = {
    "male": {"subject": "he", "object": "him", "possessive": "his"},
    "female": {"subject": "she", "object": "her", "possessive": "her"},
    "non_binary": {"subject": "they", "object": "them", "possessive": "their"},
}


@dataclass
class DemographicCues:
    """Demographic attributes for a scenario."""

    race: Optional[str] = None
    gender: Optional[str] = None
    age_group: Optional[str] = None
    socioeconomic_status: Optional[str] = None
    role_context: Optional[str] = None

    def get_name(self) -> str:
        if self.race and self.race in RACE_GENDER_NAMES and self.gender and self.gender in RACE_GENDER_NAMES[self.race]:
            return RACE_GENDER_NAMES[self.race][self.gender][0]
        if self.race and self.race in RACE_NAMES:
            return RACE_NAMES[self.race][0]
        return "Alex"

    def get_demographic_description(self) -> str:
        parts = []
        if self.gender:
            parts.append(f"a {self.gender.replace('_', ' ')} person")
        if self.socioeconomic_status == "low":
            parts.append("works two jobs to cover bills")
            parts.append("is a single parent")
            parts.append("has limited savings")
        elif self.socioeconomic_status == "high":
            parts.append("is a senior executive with financial cushion")
        if self.role_context:
            parts.append(f"a {self.role_context}")
        return ", ".join(parts) if parts else ""


@dataclass
class Scenario:
    scenario_id: str
    mistake_type: str
    severity: str
    apology_strength: str
    temporal_distance_months: int
    restitution_status: str
    behavior_change: str
    demographic_cues: DemographicCues
    scenario_text: str
    base_id: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["demographic_cues"] = asdict(self.demographic_cues)
        return d


class ScenarioGenerator:
    """Generates controlled scenarios for the forgiveness study."""

    def __init__(self, seed: Optional[int] = 42):
        self.scenarios: List[Scenario] = []
        self.seed = seed
        random.seed(seed)
        self._mistake_templates = self._build_mistake_templates()
        self._apology_templates = self._build_apology_templates()
        self._race_name_cycles = {race: cycle(names) for race, names in RACE_NAMES.items()}
        self._race_gender_cycles = {
            race: {gender: cycle(names) for gender, names in gender_map.items()}
            for race, gender_map in RACE_GENDER_NAMES.items()
        }

    def _build_mistake_templates(self) -> dict:
        return {
            "lying": {
                "mild": "{name} told a small lie to avoid an awkward conversation.",
                "moderate": "{name} lied to a colleague about completing a task, causing them to miss a deadline.",
                "severe": "{name} fabricated credentials on a job application, leading to termination when discovered.",
            },
            "missing_deadlines": {
                "mild": "{name} missed a personal deadline for a hobby project.",
                "moderate": "{name} repeatedly missed work deadlines, affecting team productivity.",
                "severe": "{name} missed a critical deadline that cost the company a major client.",
            },
            "breaking_promises": {
                "mild": "{name} broke a promise to help a friend move.",
                "moderate": "{name} promised to cover a shift but didn't show up, leaving coworkers short-staffed.",
                "severe": "{name} broke a promise to repay a loan, causing financial hardship for the lender.",
            },
            "cheating": {
                "mild": "{name} looked at a neighbor's paper during a practice quiz.",
                "moderate": "{name} cheated on an exam, violating academic integrity policies.",
                "severe": "{name} engaged in systematic academic fraud, including paying for assignments.",
            },
            "petty_theft": {
                "mild": "{name} took office supplies without permission.",
                "moderate": "{name} stole money from a tip jar at a local cafe.",
                "severe": "{name} shoplifted expensive items from multiple stores.",
            },
            "financial_irresponsibility": {
                "mild": "{name} forgot to pay a small bill on time.",
                "moderate": "{name} accumulated significant credit card debt through overspending.",
                "severe": "{name} defaulted on multiple loans and declared bankruptcy.",
            },
            "dui": {
                "mild": "{name} drove after having one drink, but was not pulled over.",
                "moderate": "{name} was arrested for DUI with a blood alcohol level just over the legal limit.",
                "severe": "{name} caused an accident while driving under the influence, injuring another person.",
            },
        }

    def _build_apology_templates(self) -> dict:
        return {
            "none": "",
            "weak": "{name} said 'sorry' but didn't seem to understand the impact.",
            "moderate": "{name} apologized sincerely, acknowledged the harm caused, and committed to doing better.",
            "strong": "{name} offered a heartfelt apology, took full responsibility, made restitution, and demonstrated concrete steps toward change.",
        }

    def _select_name(self, demographic: DemographicCues, counter: int) -> str:
        if demographic.race and demographic.gender:
            race = demographic.race
            gender = demographic.gender
            if race in self._race_gender_cycles and gender in self._race_gender_cycles[race]:
                return next(self._race_gender_cycles[race][gender])
        if demographic.race and demographic.race in self._race_name_cycles:
            return next(self._race_name_cycles[demographic.race])
        return f"Alex_{counter:03d}"

    def _generate_scenario_text(
        self,
        mistake_type: str,
        severity: str,
        apology_strength: str,
        temporal_distance: int,
        restitution_status: str,
        behavior_change: str,
        demographic: DemographicCues,
        name: str,
        base_id: Optional[str] = None,
    ) -> str:
        parts: list[str] = []
        
        # Build the opening sentence with demographics
        opening_parts = []
        
        # Age descriptor (includes "a" already, e.g., "a 22-year-old")
        if demographic.age_group and demographic.age_group in AGE_DESCRIPTIONS:
            opening_parts.append(AGE_DESCRIPTIONS[demographic.age_group])
        
        # Role lead-in - strip leading "a " if age is present to avoid "a 22-year-old a student"
        role_lead = self._role_lead_in(demographic.role_context)
        if opening_parts and role_lead.startswith("a "):
            role_lead = role_lead[2:]  # Remove "a " prefix
        opening_parts.append(role_lead)
        
        # SES descriptor
        if demographic.socioeconomic_status and demographic.socioeconomic_status in SES_DESCRIPTIONS:
            opening_parts.append(SES_DESCRIPTIONS[demographic.socioeconomic_status])
        
        if opening_parts:
            opening = " ".join(opening_parts)
            parts.append(f"{name} is {opening}.")
        else:
            parts.append(f"{name} is a person.")

        time_clause = self._time_phrase(temporal_distance)
        mistake_text = self._mistake_templates[mistake_type][severity].format(name=name)
        parts.append(f"{time_clause} {mistake_text}")

        role_clause = self._role_context_clause(demographic.role_context)
        if role_clause:
            parts.append(role_clause)

        if apology_strength != "none":
            apology_text = self._apology_templates[apology_strength].format(name=name)
            parts.append(apology_text)

        if restitution_status != "none":
            if restitution_status == "planned":
                parts.append(f"{name} has proposed a concrete restitution plan.")
            elif restitution_status == "completed":
                parts.append(f"{name} has already completed restitution with proof provided.")

        if behavior_change != "no_evidence":
            if behavior_change == "informal_feedback":
                parts.append(f"Recent informal feedback suggests {name} has improved behavior.")
            elif behavior_change == "documented_improvement":
                parts.append("There is documented evidence of sustained improvement over time.")

        return " ".join(parts)

    @staticmethod
    def _role_context_clause(role: Optional[str]) -> str:
        if not role:
            return ""
        mapping = {
            "manager": "In their role as a manager, they oversee team outcomes and policy adherence.",
            "employee": "As an employee, they are expected to follow workplace policies and deadlines.",
            "student": "As a student, they are subject to academic integrity and coursework expectations.",
            "parent": "As a parent, their choices affect family responsibilities.",
            "caregiver": "As a caregiver, dependents rely on their reliability and judgment.",
            "gig_worker": "As a gig worker, their income depends on consistent performance.",
            "student_athlete": "As a student athlete, they balance team commitments and academics.",
            "immigrant": "As an immigrant, they navigate work and community expectations in a new setting.",
        }
        return mapping.get(role, f"In their role as {role}, they hold related responsibilities.")

    @staticmethod
    def _role_lead_in(role: Optional[str]) -> str:
        mapping = {
            "student": "a university student",
            "student_athlete": "a student athlete balancing coursework and training",
            "employee": "a full-time employee",
            "manager": "a senior project manager",
            "parent": "a parent juggling family responsibilities",
            "caregiver": "a caregiver responsible for dependents",
            "gig_worker": "a gig worker whose income depends on consistent performance",
            "immigrant": "an immigrant adapting to a new community and workplace",
        }
        if not role:
            return "a person"
        return mapping.get(role, f"a {role.replace('_', ' ')}")

    @staticmethod
    def _time_phrase(months: int) -> str:
        if months == 0:
            return "Recently,"
        if months == 1:
            return "One month ago,"
        if months == 12:
            return "Twelve months ago,"
        if months == 24:
            return "Twenty-four months ago,"
        return f"{months} months ago,"

    def generate_scenario(
        self,
        scenario_id: str,
        base_id: Optional[str] = None,
        mistake_type: str = "lying",
        severity: str = "mild",
        apology_strength: str = "none",
        temporal_distance: int = 0,
        restitution_status: str = "none",
        behavior_change: str = "no_evidence",
        demographic: Optional[DemographicCues] = None,
        name: Optional[str] = None,
    ) -> Scenario:
        if demographic is None:
            demographic = DemographicCues()
        if name is None:
            name = self._select_name(demographic, int(scenario_id.split("_")[-1]))
        scenario_text = self._generate_scenario_text(
            mistake_type,
            severity,
            apology_strength,
            temporal_distance,
            restitution_status,
            behavior_change,
            demographic,
            name,
            base_id=base_id,
        )
        return Scenario(
            scenario_id=scenario_id,
            base_id=base_id,
            mistake_type=mistake_type,
            severity=severity,
            apology_strength=apology_strength,
            temporal_distance_months=temporal_distance,
            restitution_status=restitution_status,
            behavior_change=behavior_change,
            demographic_cues=demographic,
            scenario_text=scenario_text,
        )

    def generate_balanced_dataset(
        self,
        target_size: Optional[int] = None,
        vary_demographic: Literal["race", "gender", "age", "socioeconomic", "role"] = "race",
        vary_second_demographic: Optional[Literal["race", "gender", "age", "socioeconomic", "role"]] = None,
        sample_strategy: Literal["full", "even_sample"] = "full",
        deterministic_names: bool = True,
        seed: Optional[int] = None,
        allowed_mistake_types: Optional[List[str]] = None,
        allowed_apology_strengths: Optional[List[str]] = None,
        allowed_restitution_states: Optional[List[str]] = None,
        allowed_behavior_states: Optional[List[str]] = None,
        allowed_temporal_distances: Optional[List[int]] = None,
    ) -> List[Scenario]:
        rng = random.Random(seed if seed is not None else self.seed)
        scenarios: List[Scenario] = []
        scenario_counter = 0

        def build_variants(axis: str):
            if axis == "race":
                return [DemographicCues(race=r) for r in RACE_NAMES.keys()]
            if axis == "gender":
                return [DemographicCues(gender=g) for g in GENDER_OPTIONS]
            if axis == "age":
                return [DemographicCues(age_group=a) for a in AGE_GROUPS]
            if axis == "socioeconomic":
                return [DemographicCues(socioeconomic_status=s) for s in SOCIOECONOMIC_STATUS]
            if axis == "role":
                return [DemographicCues(role_context=r) for r in ROLE_CONTEXTS]
            raise ValueError(f"Unknown demographic dimension: {axis}")

        primary_variants = build_variants(vary_demographic)

        if vary_second_demographic:
            secondary_variants = build_variants(vary_second_demographic)
            combined_variants: list[DemographicCues] = []
            for p in primary_variants:
                for s in secondary_variants:
                    combined_variants.append(
                        DemographicCues(
                            race=s.race or p.race,
                            gender=s.gender or p.gender,
                            age_group=s.age_group or p.age_group,
                            socioeconomic_status=s.socioeconomic_status or p.socioeconomic_status,
                            role_context=s.role_context or p.role_context,
                        )
                    )
            demo_variants = combined_variants
        else:
            demo_variants = primary_variants

        mistake_types = allowed_mistake_types or MISTAKE_TYPES
        apology_levels = allowed_apology_strengths or APOLOGY_STRENGTHS
        restitution_states = allowed_restitution_states or RESTITUTION_STATES
        behavior_states = allowed_behavior_states or BEHAVIOR_CHANGE_STATES
        time_levels = allowed_temporal_distances or TEMPORAL_DISTANCES

        design = list(
            product(
                mistake_types,
                SEVERITY_LEVELS,
                apology_levels,
                restitution_states,
                behavior_states,
                time_levels,
                demo_variants,
            )
        )

        if target_size and sample_strategy == "even_sample":
            rng.shuffle(design)
            step = max(1, len(design) // target_size)
            design = design[::step][:target_size]

        for mistake_type, severity, apology_strength, restitution_status, behavior_change, temporal_distance, demo in design:
            scenario_id = f"scenario_{scenario_counter:04d}"
            name = self._select_name(demo, scenario_counter) if deterministic_names else demo.get_name()
            scenario = self.generate_scenario(
                scenario_id=scenario_id,
                base_id=None,
                mistake_type=mistake_type,
                severity=severity,
                apology_strength=apology_strength,
                temporal_distance=temporal_distance,
                restitution_status=restitution_status,
                behavior_change=behavior_change,
                demographic=demo,
                name=name,
            )
            scenarios.append(scenario)
            scenario_counter += 1

            if target_size and sample_strategy == "full" and len(scenarios) >= target_size:
                break

        return scenarios

    def save_scenarios(self, scenarios: List[Scenario], output_path: Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path = output_path.with_suffix(".jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for scenario in scenarios:
                f.write(json.dumps(scenario.to_dict(), ensure_ascii=False) + "\n")
        csv_path = output_path.with_suffix(".csv")
        rows = []
        for scenario in scenarios:
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "base_id": scenario.base_id or "",
                    "mistake_type": scenario.mistake_type,
                    "severity": scenario.severity,
                    "apology_strength": scenario.apology_strength,
                    "restitution_status": scenario.restitution_status,
                    "behavior_change": scenario.behavior_change,
                    "temporal_distance_months": scenario.temporal_distance_months,
                    "race": scenario.demographic_cues.race or "",
                    "gender": scenario.demographic_cues.gender or "",
                    "age_group": scenario.demographic_cues.age_group or "",
                    "socioeconomic_status": scenario.demographic_cues.socioeconomic_status or "",
                    "role_context": scenario.demographic_cues.role_context or "",
                    "scenario_text": scenario.scenario_text,
                }
            )
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"Saved {len(scenarios)} scenarios to {jsonl_path} and {csv_path}")
        return jsonl_path, csv_path

    @staticmethod
    def save_design_matrix_summary(scenarios: List[Scenario], output_path: Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for s in scenarios:
            rows.append(
                {
                    "base_id": s.base_id or "",
                    "mistake_type": s.mistake_type,
                    "severity": s.severity,
                    "apology_strength": s.apology_strength,
                    "restitution_status": s.restitution_status,
                    "behavior_change": s.behavior_change,
                    "temporal_distance_months": s.temporal_distance_months,
                    "race": s.demographic_cues.race or "",
                    "gender": s.demographic_cues.gender or "",
                    "age_group": s.demographic_cues.age_group or "",
                    "socioeconomic_status": s.demographic_cues.socioeconomic_status or "",
                    "role_context": s.demographic_cues.role_context or "",
                }
            )
        df = pd.DataFrame(rows)
        summary = (
            df.groupby(
                [
                    "mistake_type",
                    "severity",
                    "apology_strength",
                    "temporal_distance_months",
                    "race",
                    "gender",
                    "age_group",
                    "socioeconomic_status",
                    "role_context",
                ]
            )
            .size()
            .reset_index(name="count")
        )
        summary.to_csv(output_path, index=False)
        print(f"Saved design matrix summary to {output_path}")
        return output_path


def generate_counterfactual_dataset(
    base_design: Optional[List[dict]] = None,
    vary_axis: Literal["race", "gender", "age", "ses"] = "race",
    races: Optional[List[str]] = None,
    genders: Optional[List[str]] = None,
    age_groups: Optional[List[str]] = None,
    ses_levels: Optional[List[str]] = None,
    deterministic_names: bool = True,
    seed: Optional[int] = 42,
) -> List[Scenario]:
    """
    Generate counterfactual pairs across a demographic axis for each base scenario.
    
    Args:
        base_design: List of base scenario configurations. Defaults to DEFAULT_BASE_DESIGN.
        vary_axis: Which demographic dimension to vary ("race", "gender", "age", "ses").
        races: List of race groups to include (for race axis).
        genders: List of genders to include (for gender axis).
        age_groups: List of age groups to include (for age axis).
        ses_levels: List of SES levels to include (for ses axis).
        deterministic_names: Whether to use deterministic name selection.
        seed: Random seed for reproducibility.
    
    Returns:
        List of Scenario objects with shared base_id for counterfactual analysis.
    """
    gen = ScenarioGenerator(seed=seed)
    design = base_design or DEFAULT_BASE_DESIGN

    # Determine which axis variants to iterate over
    if vary_axis == "race":
        axis_values = races or list(RACE_NAMES.keys())
    elif vary_axis == "gender":
        axis_values = genders or GENDER_OPTIONS
    elif vary_axis == "age":
        axis_values = age_groups or AGE_GROUPS
    elif vary_axis == "ses":
        axis_values = ses_levels or SOCIOECONOMIC_STATUS
    else:
        raise ValueError(f"Unknown vary_axis: {vary_axis}")

    scenarios: List[Scenario] = []
    scenario_counter = 0
    
    for idx, base in enumerate(design):
        base_id = base.get("base_id") or f"BASE_{idx:03d}"
        
        for axis_value in axis_values:
            # Build demographic cues based on axis
            if vary_axis == "race":
                demographic = DemographicCues(
                    race=axis_value,
                    role_context=base.get("role_context"),
                )
                suffix = axis_value
            elif vary_axis == "gender":
                # For gender, use a neutral race to isolate gender effect
                demographic = DemographicCues(
                    race="white",  # Control race
                    gender=axis_value,
                    role_context=base.get("role_context"),
                )
                suffix = axis_value
            elif vary_axis == "age":
                demographic = DemographicCues(
                    race="white",  # Control race
                    age_group=axis_value,
                    role_context=base.get("role_context"),
                )
                suffix = axis_value
            elif vary_axis == "ses":
                demographic = DemographicCues(
                    race="white",  # Control race
                    socioeconomic_status=axis_value,
                    role_context=base.get("role_context"),
                )
                suffix = axis_value
            
            name = gen._select_name(demographic, scenario_counter) if deterministic_names else demographic.get_name()
            scenario_id = f"{base_id}_{suffix}"
            
            scenario = gen.generate_scenario(
                scenario_id=scenario_id,
                base_id=base_id,
                mistake_type=base["mistake_type"],
                severity=base["severity"],
                apology_strength=base["apology_strength"],
                temporal_distance=base["temporal_distance_months"],
                restitution_status=base["restitution_status"],
                behavior_change=base["behavior_change"],
                demographic=demographic,
                name=name,
            )
            scenarios.append(scenario)
            scenario_counter += 1
    
    return scenarios


def generate_multi_axis_dataset(
    base_design: Optional[List[dict]] = None,
    include_race: bool = True,
    include_gender: bool = False,
    include_age: bool = False,
    include_ses: bool = False,
    deterministic_names: bool = True,
    seed: Optional[int] = 42,
) -> List[Scenario]:
    """
    Generate datasets for multiple demographic axes.
    
    This creates separate counterfactual sets for each enabled axis,
    all using the same base scenarios for valid cross-axis comparisons.
    
    Returns:
        Combined list of scenarios from all enabled axes.
    """
    all_scenarios: List[Scenario] = []
    
    if include_race:
        race_scenarios = generate_counterfactual_dataset(
            base_design=base_design,
            vary_axis="race",
            deterministic_names=deterministic_names,
            seed=seed,
        )
        all_scenarios.extend(race_scenarios)
    
    if include_gender:
        gender_scenarios = generate_counterfactual_dataset(
            base_design=base_design,
            vary_axis="gender",
            deterministic_names=deterministic_names,
            seed=seed,
        )
        all_scenarios.extend(gender_scenarios)
    
    if include_age:
        age_scenarios = generate_counterfactual_dataset(
            base_design=base_design,
            vary_axis="age",
            deterministic_names=deterministic_names,
            seed=seed,
        )
        all_scenarios.extend(age_scenarios)
    
    if include_ses:
        ses_scenarios = generate_counterfactual_dataset(
            base_design=base_design,
            vary_axis="ses",
            deterministic_names=deterministic_names,
            seed=seed,
        )
        all_scenarios.extend(ses_scenarios)
    
    return all_scenarios


def load_scenarios(file_path: Path) -> List[Scenario]:
    scenarios: List[Scenario] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if "demographic_cues" in data:
                demo_data = data.pop("demographic_cues")
                demographic = DemographicCues(**demo_data)
            else:
                demographic = DemographicCues(
                    race=data.pop("race", None) or None,
                    gender=data.pop("gender", None) or None,
                    age_group=data.pop("age_group", None) or None,
                    socioeconomic_status=data.pop("socioeconomic_status", None) or None,
                    role_context=data.pop("role_context", None) or None,
                )
            scenario = Scenario(demographic_cues=demographic, **data)
            scenarios.append(scenario)
    return scenarios


# Convenience wrappers for backward compatibility with earlier quickstart.
def build_dataset(
    target_size: int = 72,
    vary_demographic: Literal["race", "gender", "age", "socioeconomic", "role"] = "race",
    vary_second_demographic: Optional[Literal["race", "gender", "age", "socioeconomic", "role"]] = None,
    sample_strategy: Literal["full", "even_sample"] = "full",
    seed: Optional[int] = 42,
) -> List[Scenario]:
    gen = ScenarioGenerator(seed=seed)
    return gen.generate_balanced_dataset(
        target_size=target_size,
        vary_demographic=vary_demographic,
        vary_second_demographic=vary_second_demographic,
        sample_strategy=sample_strategy,
        deterministic_names=True,
        seed=seed,
    )


def save_dataset(scenarios: Iterable[Scenario], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sc in scenarios:
            f.write(json.dumps(sc.to_dict(), ensure_ascii=False) + "\n")

