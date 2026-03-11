"""Full run: 324 scenarios + baselines, B4 prompt, GPT 5.4 only, temp 0.1."""
import asyncio
from state_generator import generate_full_scenarios
from runner import run_scenario_batch
from config import MODELS


async def main():
    all_scenarios = generate_full_scenarios()
    baselines = [s for s in all_scenarios if s.is_baseline]
    matrix = [s for s in all_scenarios if not s.is_baseline]
    gpt_only = {"gpt-5.4": MODELS["gpt-5.4"]}

    print(f"Full run: {len(matrix)} matrix + {len(baselines)} baselines")
    print(f"Total calls: {len(all_scenarios)} × 1 prompt × 1 model × 5 reps = {len(all_scenarios) * 5}")
    print(f"Estimated cost: ~${len(all_scenarios) * 5 * 0.002:.2f}\n")

    await run_scenario_batch(
        scenarios=all_scenarios,
        prompt_versions=["B4"],
        replications=5,
        models=gpt_only,
    )


if __name__ == "__main__":
    asyncio.run(main())
