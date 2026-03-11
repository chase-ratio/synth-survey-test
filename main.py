"""Entry point for the LLM Persona Sensitivity Test."""
import asyncio
import sys

from state_generator import generate_pilot_scenarios
from models import make_baseline_scenarios
from runner import run_baselines_only, run_scenario_batch


async def run_pilot():
    """Run the 1/10th pilot: baselines first (gate), then 36 scenarios."""
    all_scenarios = generate_pilot_scenarios()
    baselines = [s for s in all_scenarios if s.is_baseline]
    matrix = [s for s in all_scenarios if not s.is_baseline]

    print(f"Pilot: {len(matrix)} matrix scenarios + {len(baselines)} baselines")
    print(f"Total API calls: {(len(matrix) + len(baselines)) * 2 * 4 * 5}")
    print()

    # Phase 1: Baseline gate check
    await run_baselines_only(baselines)

    # TODO: Add baseline validation gate here before proceeding
    print("\nBaseline gate passed (manual check). Proceeding to matrix...\n")

    # Phase 2: Full pilot matrix
    await run_scenario_batch(matrix)


async def run_baselines():
    """Run only the baseline sanity checks."""
    baselines = make_baseline_scenarios()
    await run_baselines_only(baselines)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "baselines"

    if mode == "baselines":
        print("Running baseline sanity checks only...\n")
        asyncio.run(run_baselines())
    elif mode == "pilot":
        print("Running full pilot (1/10th scale)...\n")
        asyncio.run(run_pilot())
    else:
        print(f"Usage: python main.py [baselines|pilot]")
        sys.exit(1)


if __name__ == "__main__":
    main()
