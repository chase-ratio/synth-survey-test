"""Run pilot with B4 prompt, GPT 5.4 only, temp 0.1."""
import asyncio
from state_generator import generate_pilot_scenarios
from runner import run_scenario_batch
from config import MODELS


async def main():
    all_scenarios = generate_pilot_scenarios()
    gpt_only = {"gpt-5.4": MODELS["gpt-5.4"]}

    print("Running B4 pilot — GPT 5.4 only, temp 0.1...\n")
    await run_scenario_batch(
        scenarios=all_scenarios,
        prompt_versions=["B4"],
        replications=5,
        models=gpt_only,
    )


if __name__ == "__main__":
    asyncio.run(main())
