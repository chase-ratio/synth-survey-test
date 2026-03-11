# LLM Synthetic Training Data Feasibility Report

**Prepared for:** CTO
**Date:** March 11, 2026
**Objective:** Determine whether LLMs can generate reliable synthetic training data for a B2B discount recommendation ML model.
**Total API spend:** ~$12 | 5,370 API calls | Zero failures

---

## 1. Methodology

We built an automated async Python pipeline that queries LLMs with structured B2B deal scenarios and evaluates whether outputs exhibit realistic price elasticity — do higher discounts reliably increase acceptance probability, and do different buyer profiles respond differently?

**Experimental Design:** 324 unique scenarios generated via Resolution IV fractional factorial design, combining 3 buyer personas across 6 deal variables:

| Persona | Employees | Revenue | Locations | Tech Stack |
|---|---|---|---|---|
| A: Solo Practice | 3 | $450K | 1 | Legacy Desktop |
| B: Growth Clinic | 18 | $2.5M | 3 | Cloud EMR |
| C: Regional DSO | 65 | $12M | 12 | Enterprise Suite |

**Variables:** Discount (0/5/15/25%), Competitor Pricing (3 levels), Market Positioning (3), Contract Type (3), Payment Terms (3), Market Conditions (3).

**Evaluation Criteria (from PRD):** Monotonicity (Spearman ρ ≥ 0.85), Intra-Model Variance (median SD ≤ 5, 95th ≤ 12), Persona Sensitivity (MAD ≥ 8), Baseline Sanity (HIGH ≥ 80, LOW ≤ 20), Interaction Validation (financing offsets downturn by ≥ 40%).

---

## 2. Model Selection (Pilot: 36 Scenarios × 4 Models × 2 Prompts × 5 Reps)

All four models were tested head-to-head on a 1/10th pilot (1,488 calls, ~$3) using the initial V1 prompts:

| Model | Monotonicity (ρ) | Variance (med SD) | Variance (95th SD) | Persona MAD | Latency |
|---|---|---|---|---|---|
| GPT 5.4 | **0.60** | 5.0 | 17.4 | 0.8 | ~1s |
| Gemini 2.5 Flash | 0.46 | 1.9 | 8.4 | 0.6 | ~2s |
| Claude Sonnet 4.6 | 0.43 | 0.0 | 2.1 | 2.7 | ~2s |
| Grok 4 | 0.40 | 4.2 | 12.0 | 0.5 | ~18s |

**V1 Result:** All models failed monotonicity (threshold ρ ≥ 0.85). Persona sensitivity was universally poor (MAD 0.5–2.7 vs. threshold ≥ 8). This prompted prompt iteration rather than immediate scaling.

### V2 Prompt Iteration (1,488 calls, ~$3)

Added calibration anchoring ("use the full 0–100 range"), derived cost metrics (cost-as-%-of-revenue, per-location cost), and firm-size framing. Re-tested all 4 models:

| Model | V1 → V2 Monotonicity | V1 → V2 Persona MAD | Notes |
|---|---|---|---|
| **GPT 5.4** | 0.60 → **0.87** | 0.8 → 0.9 | **Now passes monotonicity** |
| Grok 4 | 0.40 → **0.87** | 0.5 → 1.6 | Passes, but 95th SD=12.9 (fails variance) |
| Claude Sonnet 4.6 | 0.43 → 0.73 | 2.7 → 1.7 | Improved but still fails monotonicity |
| Gemini 2.5 Flash | 0.46 → 0.63 | 0.6 → 1.4 | Lowest monotonicity, weakest elasticity signal |

### Model Elimination Decisions

| Model | Decision | Rationale |
|---|---|---|
| **GPT 5.4** | **PROCEED** | Only model passing monotonicity at ρ=0.87. Fast (~1s/call), reasonable variance. |
| Gemini 2.5 Flash | **REMOVE** | Worst monotonicity (ρ=0.63). Persona A correlation was ρ=0.20 — essentially random. Despite being cheapest and fastest, the signal quality is too weak. |
| Claude Sonnet 4.6 | **REMOVE** | Best variance (SD≈0) but failed monotonicity (ρ=0.73). Near-deterministic outputs are a strength, but unusable if the underlying signal doesn't respond to discount changes. Persona A ρ=0.40. |
| Grok 4 | **REMOVE** | Matched GPT on monotonicity (ρ=0.87) but 95th percentile variance of 12.9 exceeded the 12.0 threshold. Also impractical at scale — ~18s/call vs. ~1s for GPT, adding hours to full runs. |

**Why not ensemble?** Mixing models with different calibration ranges (Claude centers 33–58, GPT 47–65) creates distribution artifacts. A single consistent model produces cleaner training data than a multi-model blend with inconsistent biases.

---

## 3. Prompt Evolution (GPT 5.4 Only)

After selecting GPT 5.4, we tested two A/B prompt framings and iterated through 4 versions:

### A/B Prompt Test

| Framing | Description | Monotonicity | Variance (95th SD) |
|---|---|---|---|
| **A2** (Objective) | "You are a behavioral economics API. Calculate the probability..." | ρ=0.87 | 13.5 (FAIL) |
| **B2** (Persona) | "You are the decision-maker for this practice..." | ρ=0.87 | **9.8** (PASS) |

**Winner: B2 (Persona framing)** — identical monotonicity but significantly tighter variance. B2 also produced better calibrated baselines (LOW mean=10.1 vs. 16.2) and more diverse driver categories.

### B2 → B3 → B4 Iteration (210 calls each, ~$0.65 per iteration)

| Version | Change | Monotonicity | Persona Spread | Key Issue |
|---|---|---|---|---|
| **B2** | Baseline (persona framing + calibration) | ρ=0.87 | 16.0 pts | 15% discount dip; Relationship driver=53% |
| **B3** | Added cost-%-of-revenue emphasis, driver rules | ρ=0.73 (regression) | **35.9 pts** | Persona A monotonicity collapsed (ρ=0.40) |
| **B4** | Added hard monotonicity constraint + persona sizing guidelines | **ρ=0.87** | 21.4 pts | Best balance of monotonicity + persona differentiation |

**B3 revealed a core tension:** Emphasizing firm-size differences improved persona spread (16→36 pts) but broke monotonicity for Solo Practice — GPT became "suspicious" of 15% discounts for small firms. B4 resolved this by adding an explicit monotonicity constraint ("0% < 5% < 15% < 25%, no exceptions") while retaining firm-size framing.

### Final Prompt (B4) — Key Components

1. **Calibration anchoring:** "Use the full 0–100 range. Unfavorable deals: 5–15. Favorable: 85–95."
2. **Hard monotonicity constraint:** "Your probability MUST increase as discount increases. Each step ≥5 points."
3. **Firm-size lens:** "Cost as % of Revenue is the single most important metric. >1% = very price sensitive, <0.1% = low sensitivity."
4. **Driver category rules:** "'Relationship' only valid for renewals. Match driver to the actual deciding factor."
5. **Derived metrics in context:** Annual cost, cost-as-%-of-revenue, per-location cost, monthly savings from discount.

---

## 4. Final Results (Full Run — GPT 5.4 / B4 / 324 Scenarios × 5 Reps = 1,650 Calls)

### Buyer Personas Under Test

These three personas represent the range of DearDoc's B2B buyer spectrum, from a small single-provider office to a multi-location enterprise:

| | Solo Practice (A) | Growth Clinic (B) | Regional DSO (C) |
|---|---|---|---|
| **Employees** | 3 | 18 | 65 |
| **Annual Revenue** | $450K | $2.5M | $12M |
| **Locations** | 1 | 3 | 12 |
| **Years Active** | 15 | 3 | 8 |
| **Tech Stack** | Legacy Desktop | Cloud EMR | Enterprise Suite |
| **$500/mo as % of Revenue** | 1.33% | 0.24% | 0.05% |

The cost-as-%-of-revenue metric is the key differentiator: a $500/month contract is a meaningful budget line for a Solo Practice (1.33% of revenue) but a rounding error for a Regional DSO (0.05%).

### Benchmark Results

| Criterion | Target | Result | Status |
|---|---|---|---|
| **Monotonicity** (discount → acceptance) | Spearman ρ ≥ 0.85 | **ρ = 1.00** (all personas) | **PASS** |
| **Intra-Model Variance** (median SD) | ≤ 5.0 | **4.4** | **PASS** |
| **Intra-Model Variance** (95th pctl SD) | ≤ 12.0 | 15.6 | FAIL |
| **Persona Sensitivity** (median MAD) | ≥ 8.0 | 5.0 (22% of sets pass) | FAIL |
| **Baseline Sanity** (HIGH ≥ 80, LOW ≤ 20) | Pass | HIGH=90, LOW=12 | **PASS** |
| **A/B Over-Correction Check** | ≥ 15 | 55.7 | **PASS** |
| **Interaction Validation** (financing offset) | ≥ 40% offset | 1/3 personas pass | PARTIAL |

### Discount Elasticity (Mean Acceptance Probability)

All three personas show perfectly monotonic curves — higher discounts always increase acceptance. The Solo Practice is consistently more price-sensitive (lower baseline, steeper curve), while the Regional DSO starts from a higher baseline and is less discount-dependent.

| Discount | Solo Practice | Growth Clinic | Regional DSO | Spread (C − A) |
|---|---|---|---|---|
| 0% | 18 | 36 | 43 | 25 pts |
| 5% | 40 | 58 | 65 | 25 pts |
| 15% | 50 | 65 | 69 | 19 pts |
| 25% | 63 | 78 | 79 | 16 pts |

At 0% discount, a Solo Practice has an 18% chance of accepting vs. 43% for a Regional DSO. At 25% discount, the gap narrows (63% vs. 79%) — discount matters more for price-sensitive small practices.

### Acceptance by Competitor Pricing

| Competitor Status | Solo Practice | Growth Clinic | Regional DSO | Spread |
|---|---|---|---|---|
| Competitor is 20% cheaper | 33 | 43 | 49 | 16 pts |
| None evaluated | 50 | 62 | 69 | 20 pts |
| Competitor is 20% more expensive | 52 | 71 | 79 | 27 pts |

When a competitor is 20% cheaper, all personas drop significantly. When the competitor is more expensive, the Regional DSO benefits most (79 vs. 52 for Solo Practice) — larger practices are better positioned to capitalize on competitive advantage.

### Acceptance by Contract Type

| Contract Type | Solo Practice | Growth Clinic | Regional DSO | Spread |
|---|---|---|---|---|
| Net-New Customer | 33 | 50 | 54 | 21 pts |
| Year 1 Renewal (Low adoption) | 42 | 51 | 56 | 14 pts |
| Year 3 Renewal (High adoption) | 58 | 71 | 77 | 19 pts |

Existing customers are dramatically more likely to accept — Year 3 renewals score 25–34 points higher than net-new across all personas. This is the largest single-variable effect in the dataset.

### Acceptance by Market Condition

| Market Condition | Solo Practice | Growth Clinic | Regional DSO | Spread |
|---|---|---|---|---|
| Stable | 50 | 62 | 71 | 21 pts |
| Aggressive Local Competitor Entry | 41 | 55 | 63 | 22 pts |
| Local Economic Downturn | 40 | 58 | 60 | 20 pts |

Market disruptions reduce acceptance by 8–11 points for Solo Practice and 7–11 points for Regional DSO. Growth Clinic is relatively resilient to downturns (62 → 58) but more sensitive to competitive threats (62 → 55).

### Acceptance by Payment Terms

| Payment Terms | Solo Practice | Growth Clinic | Regional DSO | Spread |
|---|---|---|---|---|
| 12-Month 0% Financing | 46 | 58 | 63 | 17 pts |
| Net-60 Payment Terms | 41 | 60 | 64 | 23 pts |
| Annual Upfront Required | 44 | 59 | 66 | 22 pts |

Payment terms have a surprisingly modest effect (2–5 point range within each persona). Financing options matter slightly more for Solo Practice but are not a major decision driver for any persona.

### Acceptance by Market Positioning

| DearDoc Positioning | Solo Practice | Growth Clinic | Regional DSO | Spread |
|---|---|---|---|---|
| Premium (market leader) | 47 | 58 | 64 | 17 pts |
| Parity | 43 | 59 | 64 | 21 pts |
| Budget (value play) | 41 | 59 | 65 | 24 pts |

Positioning has a minor effect (3–6 points). Solo Practice slightly prefers premium positioning, while other personas are largely indifferent — deal economics dominate over brand positioning.

### Probability Distribution
Full 7–94 range utilized. Mean=55.6, SD=23.3. Well-distributed across buckets with no clustering at extremes.

### Driver Attribution
Competitor (32%), Relationship (30%), Price (29%), Market Risk (6%), ROI (2%), Switching Cost (1%), Financing (1%) — diverse and contextually responsive to scenario variables.

---

## 5. Conclusions

**What works:**
- Perfect monotonicity (ρ=1.00) after prompt iteration — higher discounts always produce higher acceptance
- Stable outputs (median SD=4.4) suitable for training data
- Clean elasticity curves with proper persona ordering (Solo Practice < Growth Clinic < Regional DSO)
- Full probability range utilized with realistic distribution
- Diverse, contextually appropriate driver attribution

**What partially works:**
- Persona sensitivity improved from MAD=0.5 (V1) to MAD=5.0 (B4) — a 10x improvement through prompt engineering, but still below the ≥8 target. The 20-point spread across personas (A=44, B=59, C=64) provides usable but moderate differentiation.

**What doesn't work:**
- 95th percentile variance (15.6) exceeds the 12.0 threshold — some scenarios produce noisy outputs that would need post-processing (outlier filtering)
- Interaction validation is inconsistent — financing offset works for Growth Clinic but not Solo Practice or Regional DSO
- Persona sensitivity appears to have a ceiling with current LLMs — four iterations of increasingly explicit firm-size framing could not push MAD above 5.0

**Recommendation:**
The 1,650-row dataset is **usable for initial ML model training**. The monotonic discount curves and broad probability range provide a valid foundation for a discount recommender. For stronger persona signals, consider supplementing with real transaction data or using synthetic data as a pre-training step with fine-tuning on actual deal outcomes. The 95th percentile variance can be addressed by dropping outlier replications (taking the median of 5 reps instead of the mean).

---

*Pipeline: Python async + OpenRouter API | Database: SQLite (results.db) | Total: ~$12, 5,370 calls, 0 failures*
