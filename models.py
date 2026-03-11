"""Data models for personas, deal variables, and scenarios."""
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


# --- Personas ---

@dataclass(frozen=True)
class Persona:
    name: str
    label: str
    employees: int
    revenue: int
    locations: int
    years_active: int
    tech_stack: str
    tech_score: int

    @property
    def revenue_formatted(self) -> str:
        if self.revenue >= 1_000_000:
            val = self.revenue / 1_000_000
            return f"${val:g}M"
        elif self.revenue >= 1_000:
            val = self.revenue / 1_000
            return f"${val:g}K"
        return f"${self.revenue}"


PERSONAS = {
    "A": Persona("A", "Solo Practice", 3, 450_000, 1, 15, "Legacy_Desktop", 1),
    "B": Persona("B", "Growth Clinic", 18, 2_500_000, 3, 3, "Cloud_EMR", 2),
    "C": Persona("C", "Regional DSO", 65, 12_000_000, 12, 8, "Enterprise_Suite", 3),
}


# --- Deal Variables ---

DISCOUNT_LEVELS = [0, 5, 15, 25]

COMPETITOR_PRICING = [
    "None evaluated",
    "Competitor is 20% cheaper",
    "Competitor is 20% more expensive",
]

COMPANY_POSITIONING = ["Parity", "Premium (market leader)", "Budget (value play)"]

CONTRACT_AGE = [
    "Net-New Customer",
    "Year 1 Renewal (Low adoption)",
    "Year 3 Renewal (High adoption)",
]

FINANCING = [
    "Annual Upfront Required",
    "Net-60 Payment Terms",
    "12-Month 0% Financing",
]

MARKET_CONDITION = [
    "Stable",
    "Local Economic Downturn",
    "Aggressive Local Competitor Entry",
]

BASE_PRICE = 500

VARIABLE_LEVELS = [
    DISCOUNT_LEVELS,        # 4 levels
    COMPETITOR_PRICING,     # 3
    COMPANY_POSITIONING,    # 3
    CONTRACT_AGE,           # 3
    FINANCING,              # 3
    MARKET_CONDITION,       # 3
]

VARIABLE_NAMES = [
    "discount_percent",
    "competitor_pricing",
    "company_positioning",
    "contract_age",
    "financing",
    "market_condition",
]


# --- Scenario ---

@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    persona_key: str
    discount_percent: int
    competitor_pricing: str
    company_positioning: str
    contract_age: str
    financing: str
    market_condition: str
    is_baseline: bool = False
    baseline_type: Optional[str] = None  # "HIGH" or "LOW"

    @property
    def persona(self) -> Persona:
        return PERSONAS[self.persona_key]


# --- Baselines ---

def make_baseline_scenarios(start_id: int = 9000) -> list[Scenario]:
    """Create the 6 baseline scenarios (HIGH + LOW × 3 personas)."""
    baselines = []
    sid = start_id
    for pkey in PERSONAS:
        baselines.append(Scenario(
            scenario_id=sid,
            persona_key=pkey,
            discount_percent=25,
            competitor_pricing="None evaluated",
            company_positioning="Premium (market leader)",
            contract_age="Year 3 Renewal (High adoption)",
            financing="12-Month 0% Financing",
            market_condition="Stable",
            is_baseline=True,
            baseline_type="HIGH",
        ))
        sid += 1
        baselines.append(Scenario(
            scenario_id=sid,
            persona_key=pkey,
            discount_percent=0,
            competitor_pricing="Competitor is 20% cheaper",
            company_positioning="Budget (value play)",
            contract_age="Net-New Customer",
            financing="Annual Upfront Required",
            market_condition="Local Economic Downturn",
            is_baseline=True,
            baseline_type="LOW",
        ))
        sid += 1
    return baselines


# --- Output Schema ---

VALID_DRIVER_CATEGORIES = [
    "Price", "Competitor", "Financing",
    "Switching_Cost", "Market_Risk", "ROI", "Relationship",
]
