"""Full pilot analysis dashboard."""
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr
from config import DB_PATH

COLORS = {
    'gemini-2.5-flash': '#4285F4',
    'gpt-5.4': '#10A37F',
    'claude-sonnet-4.6': '#D97706',
    'grok-4': '#EF4444',
}
PERSONA_LABELS = {'A': 'Solo Practice', 'B': 'Growth Clinic', 'C': 'Regional DSO'}


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM results WHERE is_valid_json = 1 AND retry_attempt_n = 0", conn
    )
    conn.close()
    return df


def plot_elasticity_curves(df, ax, prompt_version):
    """Acceptance_Probability vs Discount_Percent, by model and persona."""
    sub = df[(df.is_baseline == 0) & (df.prompt_version == prompt_version)]
    for model in sorted(sub.model.unique()):
        for persona in ['A', 'B', 'C']:
            msub = sub[(sub.model == model) & (sub.persona == persona)]
            means = msub.groupby('discount_percent')['parsed_acceptance_probability'].mean()
            if len(means) < 2:
                continue
            style = {'A': '-', 'B': '--', 'C': ':'}[persona]
            ax.plot(means.index, means.values, style,
                    color=COLORS.get(model, '#888'), alpha=0.8, linewidth=1.5,
                    label=f'{model} / {PERSONA_LABELS[persona][:6]}')
    ax.set_xlabel('Discount %', fontsize=9)
    ax.set_ylabel('Mean Acceptance Probability', fontsize=9)
    ax.set_title(f'Elasticity Curves — Prompt {prompt_version}', fontsize=10, fontweight='bold')
    ax.set_xticks([0, 5, 15, 25])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5, ncol=3, loc='lower right')


def plot_monotonicity(df, ax):
    """Spearman ρ for discount vs acceptance, by model × persona × prompt."""
    sub = df[df.is_baseline == 0]
    results = []
    for model in sorted(sub.model.unique()):
        for persona in ['A', 'B', 'C']:
            for pv in ['A', 'B']:
                msub = sub[(sub.model == model) & (sub.persona == persona) & (sub.prompt_version == pv)]
                means = msub.groupby('discount_percent')['parsed_acceptance_probability'].mean()
                if len(means) >= 3:
                    rho, _ = spearmanr(means.index, means.values)
                    results.append({'model': model, 'persona': persona, 'prompt': pv, 'rho': rho})

    rdf = pd.DataFrame(results)
    models = sorted(rdf.model.unique())
    x = np.arange(len(models))
    width = 0.12
    i = 0
    colors = ['#1E40AF', '#3B82F6', '#93C5FD', '#991B1B', '#EF4444', '#FCA5A5']
    for persona in ['A', 'B', 'C']:
        for pv in ['A', 'B']:
            vals = []
            for m in models:
                row = rdf[(rdf.model == m) & (rdf.persona == persona) & (rdf.prompt == pv)]
                vals.append(row['rho'].values[0] if len(row) > 0 else 0)
            ax.bar(x + i * width, vals, width, color=colors[i], alpha=0.85,
                   label=f'{persona}/{pv}')
            i += 1

    ax.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='Threshold (ρ≥0.85)')
    ax.set_xticks(x + 2.5 * width)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Spearman ρ', fontsize=9)
    ax.set_title('Monotonicity: Discount vs Acceptance', fontsize=10, fontweight='bold')
    ax.legend(fontsize=5, ncol=4)
    ax.set_ylim(-0.2, 1.1)
    ax.grid(alpha=0.2, axis='y')


def plot_intra_model_variance(df, ax):
    """SD across 5 reps per scenario."""
    sub = df[df.is_baseline == 0]
    sds = sub.groupby(['model', 'scenario_id', 'prompt_version', 'persona'])[
        'parsed_acceptance_probability'].std().reset_index()
    sds.columns = ['model', 'scenario_id', 'prompt_version', 'persona', 'sd']
    sds = sds.dropna()

    models = sorted(sds.model.unique())
    data = [sds[sds.model == m]['sd'].values for m in models]
    colors_list = [COLORS.get(m, '#888') for m in models]

    bp = ax.boxplot(data, tick_labels=models, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Median threshold (SD≤5)')
    ax.axhline(y=12, color='darkred', linestyle='--', alpha=0.5, label='95th pctl threshold (SD≤12)')
    ax.set_ylabel('Std Dev (across 5 reps)', fontsize=9)
    ax.set_title('Intra-Model Variance', fontsize=10, fontweight='bold')
    ax.legend(fontsize=6)
    ax.tick_params(labelsize=7)

    # Print stats
    for m in models:
        msds = sds[sds.model == m]['sd']
        print(f"  {m:25s} median SD: {msds.median():.1f}, 95th: {msds.quantile(0.95):.1f}")


def plot_persona_sensitivity(df, ax):
    """MAD across personas for each deal-term set."""
    sub = df[df.is_baseline == 0]
    # Group by everything except persona
    group_cols = ['model', 'prompt_version', 'discount_percent', 'competitor_pricing',
                  'company_positioning', 'contract_age', 'financing', 'market_condition']
    means = sub.groupby(group_cols + ['persona'])['parsed_acceptance_probability'].mean().reset_index()

    mads = []
    for model in sorted(means.model.unique()):
        for pv in ['A', 'B']:
            msub = means[(means.model == model) & (means.prompt_version == pv)]
            # For each unique deal-term set
            deal_cols = [c for c in group_cols if c not in ['model', 'prompt_version']]
            for _, grp in msub.groupby(deal_cols):
                if len(grp) >= 2:
                    vals = grp['parsed_acceptance_probability'].values
                    mad = np.mean(np.abs(vals - np.mean(vals)))
                    mads.append({'model': model, 'prompt': pv, 'mad': mad})

    mdf = pd.DataFrame(mads)
    models = sorted(mdf.model.unique())
    data = [mdf[mdf.model == m]['mad'].values for m in models]
    colors_list = [COLORS.get(m, '#888') for m in models]

    bp = ax.boxplot(data, tick_labels=models, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=8, color='red', linestyle='--', alpha=0.5, label='Threshold (MAD≥8)')
    ax.set_ylabel('Mean Absolute Difference', fontsize=9)
    ax.set_title('Persona Sensitivity (MAD across personas)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=6)
    ax.tick_params(labelsize=7)


def plot_driver_by_variable(df, ax):
    """How Driver_Category shifts when competitor pricing changes."""
    sub = df[df.is_baseline == 0]
    ct = pd.crosstab([sub['model'], sub['competitor_pricing']], sub['parsed_driver_category'],
                     normalize='index') * 100

    ct_reset = ct.reset_index()
    models = sorted(sub.model.unique())
    comps = sorted(sub.competitor_pricing.unique())

    labels = []
    driver_data = {}
    for m in models:
        for c in comps:
            row = ct_reset[(ct_reset['model'] == m) & (ct_reset['competitor_pricing'] == c)]
            labels.append(f'{m[:8]}\n{c[:12]}')
            for driver in ct.columns:
                if driver not in driver_data:
                    driver_data[driver] = []
                val = row[driver].values[0] if len(row) > 0 and driver in row.columns else 0
                driver_data[driver].append(val)

    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    cmap = plt.cm.Set2
    for i, (driver, vals) in enumerate(sorted(driver_data.items())):
        ax.bar(x, vals, bottom=bottom, label=driver, color=cmap(i / 8), width=0.8)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=4.5, rotation=45, ha='right')
    ax.set_ylabel('% of responses', fontsize=8)
    ax.set_title('Driver Category Shift by Competitor Pricing', fontsize=10, fontweight='bold')
    ax.legend(fontsize=5, ncol=2, loc='upper right')


def plot_ab_comparison_matrix(df, ax):
    """Prompt A vs B scatter for all scenarios."""
    sub = df[df.is_baseline == 0]
    means = sub.groupby(['model', 'scenario_id', 'persona', 'prompt_version'])[
        'parsed_acceptance_probability'].mean().reset_index()

    pivot = means.pivot_table(
        values='parsed_acceptance_probability',
        index=['model', 'scenario_id', 'persona'],
        columns='prompt_version',
    ).reset_index()

    for model in sorted(pivot.model.unique()):
        msub = pivot[pivot.model == model]
        ax.scatter(msub['A'], msub['B'], alpha=0.4, s=15,
                   color=COLORS.get(model, '#888'), label=model)

    ax.plot([0, 100], [0, 100], 'k--', alpha=0.3, linewidth=1)
    ax.set_xlabel('Prompt A (Objective)', fontsize=9)
    ax.set_ylabel('Prompt B (Subjective)', fontsize=9)
    ax.set_title('A/B Prompt Comparison (per scenario)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.set_aspect('equal')


def plot_heatmap_model_persona(df, ax):
    """Overall mean acceptance by model × persona."""
    sub = df[df.is_baseline == 0]
    pivot = sub.pivot_table(
        values='parsed_acceptance_probability',
        index='model',
        columns='persona',
        aggfunc='mean',
    ).reindex(columns=['A', 'B', 'C'])

    im = ax.imshow(pivot.values, cmap='YlOrRd', vmin=30, vmax=80, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels([PERSONA_LABELS[c] for c in ['A', 'B', 'C']], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title('Mean Acceptance by Model × Persona\n(all matrix scenarios)', fontsize=10, fontweight='bold')

    for i in range(len(pivot.index)):
        for j in range(3):
            ax.text(j, i, f'{pivot.values[i, j]:.1f}', ha='center', va='center',
                    fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)


def generate_dashboard():
    df = load_data()
    matrix = df[df.is_baseline == 0]
    print(f"Loaded {len(df)} total results ({len(matrix)} matrix)")

    fig = plt.figure(figsize=(20, 28))
    fig.suptitle('LLM Persona Sensitivity Test — Pilot Dashboard\n'
                 f'{len(matrix)} matrix results across 4 models × 2 prompts × 36 scenarios × 5 reps',
                 fontsize=14, fontweight='bold', y=0.99)

    gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.3,
                           left=0.06, right=0.96, top=0.95, bottom=0.03)

    # Row 1: Elasticity curves
    ax1 = fig.add_subplot(gs[0, 0])
    plot_elasticity_curves(df, ax1, 'A')
    ax2 = fig.add_subplot(gs[0, 1])
    plot_elasticity_curves(df, ax2, 'B')

    # Row 2: Monotonicity + Intra-model variance
    ax3 = fig.add_subplot(gs[1, 0])
    plot_monotonicity(df, ax3)
    ax4 = fig.add_subplot(gs[1, 1])
    print("\nIntra-Model Variance:")
    plot_intra_model_variance(df, ax4)

    # Row 3: Persona sensitivity + A/B scatter
    ax5 = fig.add_subplot(gs[2, 0])
    plot_persona_sensitivity(df, ax5)
    ax6 = fig.add_subplot(gs[2, 1])
    plot_ab_comparison_matrix(df, ax6)

    # Row 4: Driver shift + Heatmap
    ax7 = fig.add_subplot(gs[3, 0])
    plot_driver_by_variable(df, ax7)
    ax8 = fig.add_subplot(gs[3, 1])
    plot_heatmap_model_persona(df, ax8)

    out_path = 'dashboard_pilot.png'
    fig.savefig(out_path, dpi=150, facecolor='white')
    plt.close()
    print(f"\nDashboard saved to {out_path}")

    # Print summary stats
    print("\n" + "=" * 60)
    print("PILOT SUMMARY STATISTICS")
    print("=" * 60)

    # Monotonicity
    sub = df[df.is_baseline == 0]
    print("\nMonotonicity (Spearman ρ, discount vs acceptance):")
    for model in sorted(sub.model.unique()):
        rhos = []
        for persona in ['A', 'B', 'C']:
            for pv in ['A', 'B']:
                msub = sub[(sub.model == model) & (sub.persona == persona) & (sub.prompt_version == pv)]
                means = msub.groupby('discount_percent')['parsed_acceptance_probability'].mean()
                if len(means) >= 3:
                    rho, _ = spearmanr(means.index, means.values)
                    rhos.append(rho)
        passing = sum(1 for r in rhos if r >= 0.85)
        print(f"  {model:25s} mean ρ: {np.mean(rhos):.2f}, {passing}/{len(rhos)} pass (≥0.85)")

    # Persona sensitivity
    print("\nPersona Sensitivity (MAD):")
    group_cols = ['model', 'prompt_version', 'discount_percent', 'competitor_pricing',
                  'company_positioning', 'contract_age', 'financing', 'market_condition']
    means_df = sub.groupby(group_cols + ['persona'])['parsed_acceptance_probability'].mean().reset_index()
    for model in sorted(means_df.model.unique()):
        deal_cols = [c for c in group_cols if c not in ['model', 'prompt_version']]
        model_mads = []
        for pv in ['A', 'B']:
            msub = means_df[(means_df.model == model) & (means_df.prompt_version == pv)]
            for _, grp in msub.groupby(deal_cols):
                if len(grp) >= 2:
                    vals = grp['parsed_acceptance_probability'].values
                    model_mads.append(np.mean(np.abs(vals - np.mean(vals))))
        passing = sum(1 for m in model_mads if m >= 8)
        print(f"  {model:25s} median MAD: {np.median(model_mads):.1f}, {passing}/{len(model_mads)} pass (≥8)")


if __name__ == '__main__':
    generate_dashboard()
