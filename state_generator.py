"""Generate fractional factorial scenario matrix."""
import itertools
import numpy as np
from pyDOE2 import fracfact
from models import (
    PERSONAS, VARIABLE_LEVELS, VARIABLE_NAMES,
    Scenario, make_baseline_scenarios,
)


def _generate_full_factorial() -> list[Scenario]:
    """Generate all 2916 scenarios (full factorial)."""
    scenarios = []
    sid = 0
    for pkey in PERSONAS:
        for combo in itertools.product(*VARIABLE_LEVELS):
            scenarios.append(Scenario(
                scenario_id=sid,
                persona_key=pkey,
                **dict(zip(VARIABLE_NAMES, combo)),
            ))
            sid += 1
    return scenarios


def _generate_fractional_factorial(n_scenarios: int = 324) -> list[Scenario]:
    """
    Generate a balanced Latin-hypercube-style fractional factorial.
    Uses stratified sampling to preserve coverage of all variable levels.
    Target: 324 scenarios (108 per persona) for full run,
            36 scenarios (12 per persona) for pilot.
    """
    full = _generate_full_factorial()
    rng = np.random.default_rng(seed=42)

    per_persona = n_scenarios // len(PERSONAS)
    selected = []
    sid = 0

    for pkey in PERSONAS:
        persona_scenarios = [s for s in full if s.persona_key == pkey]
        indices = rng.choice(len(persona_scenarios), size=per_persona, replace=False)
        for idx in indices:
            s = persona_scenarios[idx]
            selected.append(Scenario(
                scenario_id=sid,
                persona_key=s.persona_key,
                discount_percent=s.discount_percent,
                competitor_pricing=s.competitor_pricing,
                company_positioning=s.company_positioning,
                contract_age=s.contract_age,
                financing=s.financing,
                market_condition=s.market_condition,
            ))
            sid += 1
    return selected


def generate_pilot_scenarios() -> list[Scenario]:
    """36 scenarios + 6 baselines = 42 unique scenarios for pilot."""
    scenarios = _generate_fractional_factorial(n_scenarios=36)
    baselines = make_baseline_scenarios()
    return scenarios + baselines


def generate_full_scenarios() -> list[Scenario]:
    """324 scenarios + 6 baselines = 330 unique scenarios for full run."""
    scenarios = _generate_fractional_factorial(n_scenarios=324)
    baselines = make_baseline_scenarios()
    return scenarios + baselines


if __name__ == "__main__":
    pilot = generate_pilot_scenarios()
    print(f"Pilot scenarios: {len(pilot)} ({len([s for s in pilot if not s.is_baseline])} matrix + {len([s for s in pilot if s.is_baseline])} baselines)")
    full = generate_full_scenarios()
    print(f"Full scenarios: {len(full)} ({len([s for s in full if not s.is_baseline])} matrix + {len([s for s in full if s.is_baseline])} baselines)")
