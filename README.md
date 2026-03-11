# LLM Synthetic Data for Pricing Models

**Can LLMs generate reliable synthetic training data for a B2B discount recommendation engine?**

This experiment tests whether large language models, given structured deal scenarios (buyer firmographics + deal terms), can produce acceptance probabilities that exhibit realistic price elasticity — where higher discounts reliably increase acceptance, and different buyer profiles respond differently based on their economic context.

## The Experiment

We built an automated pipeline that:

1. **Generates 324 deal scenarios** from a fractional factorial design — 3 buyer personas × 6 deal variables (discount %, competitor pricing, market positioning, contract type, payment terms, market conditions)
2. **Queries LLMs** with each scenario, asking for an acceptance probability (0–100) and a primary decision driver
3. **Evaluates outputs** against statistical benchmarks: monotonicity (Spearman ρ), intra-model variance, persona sensitivity, and baseline sanity checks

### Models Tested
- GPT 5.4 (OpenAI)
- Gemini 2.5 Flash (Google)
- Claude Sonnet 4.6 (Anthropic)
- Grok 4 (xAI)

### Prompt Iterations
We iterated through 4 prompt versions, progressively adding:
- Calibration anchoring (use the full 0–100 range)
- Derived economic metrics (cost-as-%-of-revenue, per-location cost)
- Hard monotonicity constraints (higher discount = higher probability, no exceptions)
- Firm-size framing (small practice price sensitivity vs. large DSO)

## Key Findings

**GPT 5.4 with prompt B4** was the only combination that passed the core benchmarks:

| Metric | Target | Result | Status |
|---|---|---|---|
| Monotonicity (Spearman ρ) | ≥ 0.85 | **1.00** | PASS |
| Intra-Model Variance (median SD) | ≤ 5.0 | **4.4** | PASS |
| Persona Sensitivity (MAD) | ≥ 8.0 | 5.0 | FAIL |
| Baseline Sanity | HIGH ≥ 80, LOW ≤ 20 | 90 / 12 | PASS |

**What works:** LLMs can generate perfectly monotonic discount-acceptance curves with reasonable stability when given carefully calibrated prompts with derived metrics and hard behavioral constraints.

**What doesn't:** Persona sensitivity remains below target. Despite 4 iterations of increasingly explicit firm-size framing, models produce ~20-point spread across buyer profiles (vs. the 8+ MAD target per deal-term set). This appears to be an inherent limitation of current LLMs.

**Bottom line:** The synthetic data is usable for initial ML model training, but should be supplemented with real transaction data for stronger persona differentiation.

See [FINAL_REPORT.md](FINAL_REPORT.md) for the full methodology, model elimination rationale, prompt evolution, and detailed results.

## Project Structure

```
├── README.md                  # This file
├── FINAL_REPORT.md            # Detailed report for stakeholders
├── dashboard_final.png        # Executive dashboard visualization
├── build_plan.md              # Build checklist (all phases complete)
├── config.py                  # API keys, model config, parameters
├── models.py                  # Persona definitions, deal variables, scenario dataclass
├── state_generator.py         # Fractional factorial scenario generation
├── prompt_compiler.py         # All prompt versions (V1, V2, B3, B4)
├── api_router.py              # OpenRouter API client, retry logic, circuit breaker
├── runner.py                  # Async orchestration engine
├── db.py                      # SQLite schema and logging
├── main.py                    # CLI entry point
│
├── requirements.txt           # Python dependencies
├── local.env.example          # API key template
│
└── tests/                     # Iteration artifacts
    ├── run_v2.py ... run_full.py
    ├── dashboard.py, dashboard_pilot.py, dashboard_v1_v2.py
    └── dashboard_baselines.png, dashboard_pilot.png, dashboard_v1_v2.png
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up API key
cp local.env.example local.env
# Edit local.env with your OpenRouter API key

# Run baseline sanity checks (~$0.10)
python main.py baselines

# Run full pilot (~$3)
python main.py pilot
```

## Cost

The entire experiment — 5,370 API calls across 4 models and 4 prompt iterations — cost ~$12 via OpenRouter.

| Run | Calls | Cost |
|---|---|---|
| V1 Pilot (4 models) | 1,680 | ~$3 |
| V2 Pilot (4 models) | 1,680 | ~$3 |
| B3 Pilot (GPT only) | 210 | ~$0.65 |
| B4 Pilot (GPT only) | 210 | ~$0.65 |
| Full Run (GPT B4) | 1,650 | ~$3.30 |
| **Total** | **5,430** | **~$12** |

## License

MIT
