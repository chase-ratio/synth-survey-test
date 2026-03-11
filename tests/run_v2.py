"""Run pilot with V2 prompts only."""
import asyncio
from state_generator import generate_pilot_scenarios
from runner import run_scenario_batch
from db import init_db


async def main():
    all_scenarios = generate_pilot_scenarios()

    print("Running V2 prompt pilot (A2 + B2)...\n")
    await run_scenario_batch(
        scenarios=all_scenarios,
        prompt_versions=["A2", "B2"],
        replications=5,
    )


if __name__ == "__main__":
    asyncio.run(main())
