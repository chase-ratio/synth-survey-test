"""V1 vs V2 comparison dashboard."""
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
V1_PROMPTS = ['A', 'B']
V2_PROMPTS = ['A2', 'B2']


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM results WHERE is_valid_json = 1 AND retry_attempt_n = 0", conn
    )
    conn.close()
    return df


def compute_monotonicity(df, prompt_versions):
    """Compute Spearman ρ for each model × persona × prompt."""
    sub = df[(df.is_baseline == 0) & (df.prompt_version.isin(prompt_versions))]
    results = []
    for model in sorted(sub.model.unique()):
        for persona in ['A', 'B', 'C']:
            for pv in prompt_versions:
                msub = sub[(sub.model == model) & (sub.persona == persona) & (sub.prompt_version == pv)]
                means = msub.groupby('discount_percent')['parsed_acceptance_probability'].mean()
                if len(means) >= 3:
                    rho, _ = spearmanr(means.index, means.values)
                    results.append({'model': model, 'persona': persona, 'prompt': pv, 'rho': rho})
    return pd.DataFrame(results)


def compute_persona_mad(df, prompt_versions):
    """Compute MAD across personas per deal-term set."""
    sub = df[(df.is_baseline == 0) & (df.prompt_version.isin(prompt_versions))]
    group_cols = ['model', 'prompt_version', 'discount_percent', 'competitor_pricing',
                  'company_positioning', 'contract_age', 'financing', 'market_condition']
    means = sub.groupby(group_cols + ['persona'])['parsed_acceptance_probability'].mean().reset_index()

    mads = []
    deal_cols = [c for c in group_cols if c not in ['model', 'prompt_version']]
    for model in sorted(means.model.unique()):
        for pv in prompt_versions:
            msub = means[(means.model == model) & (means.prompt_version == pv)]
            for _, grp in msub.groupby(deal_cols):
                if len(grp) >= 2:
                    vals = grp['parsed_acceptance_probability'].values
                    mad = np.mean(np.abs(vals - np.mean(vals)))
                    mads.append({'model': model, 'prompt': pv, 'mad': mad})
    return pd.DataFrame(mads)


def compute_variance(df, prompt_versions):
    """Compute intra-model SD."""
    sub = df[(df.is_baseline == 0) & (df.prompt_version.isin(prompt_versions))]
    sds = sub.groupby(['model', 'scenario_id', 'prompt_version', 'persona'])[
        'parsed_acceptance_probability'].std().reset_index()
    sds.columns = ['model', 'scenario_id', 'prompt_version', 'persona', 'sd']
    return sds.dropna()


def plot_monotonicity_comparison(df, ax):
    """Side-by-side V1 vs V2 monotonicity."""
    v1 = compute_monotonicity(df, V1_PROMPTS)
    v2 = compute_monotonicity(df, V2_PROMPTS)

    models = sorted(set(v1.model) | set(v2.model))
    x = np.arange(len(models))
    width = 0.35

    v1_means = [v1[v1.model == m]['rho'].mean() for m in models]
    v2_means = [v2[v2.model == m]['rho'].mean() for m in models]

    bars1 = ax.bar(x - width/2, v1_means, width, label='V1 (original)', color='#94A3B8', alpha=0.8)
    bars2 = ax.bar(x + width/2, v2_means, width, label='V2 (improved)', color='#3B82F6', alpha=0.8)

    ax.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='Threshold (ρ≥0.85)')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Mean Spearman ρ', fontsize=9)
    ax.set_title('Monotonicity: V1 vs V2', fontsize=11, fontweight='bold')
    ax.legend(fontsize=7)
    ax.set_ylim(-0.2, 1.1)
    ax.grid(alpha=0.2, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f'{h:.2f}',
                    ha='center', fontsize=7, fontweight='bold')


def plot_persona_sensitivity_comparison(df, ax):
    """Side-by-side V1 vs V2 persona MAD."""
    v1 = compute_persona_mad(df, V1_PROMPTS)
    v2 = compute_persona_mad(df, V2_PROMPTS)

    models = sorted(set(v1.model) | set(v2.model))
    x = np.arange(len(models))
    width = 0.35

    v1_medians = [v1[v1.model == m]['mad'].median() for m in models]
    v2_medians = [v2[v2.model == m]['mad'].median() for m in models]

    bars1 = ax.bar(x - width/2, v1_medians, width, label='V1 (original)', color='#94A3B8', alpha=0.8)
    bars2 = ax.bar(x + width/2, v2_medians, width, label='V2 (improved)', color='#3B82F6', alpha=0.8)

    ax.axhline(y=8, color='red', linestyle='--', alpha=0.5, label='Threshold (MAD≥8)')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Median MAD', fontsize=9)
    ax.set_title('Persona Sensitivity: V1 vs V2', fontsize=11, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.2, f'{h:.1f}',
                    ha='center', fontsize=7, fontweight='bold')


def plot_variance_comparison(df, ax):
    """Side-by-side V1 vs V2 variance."""
    v1 = compute_variance(df, V1_PROMPTS)
    v2 = compute_variance(df, V2_PROMPTS)

    models = sorted(set(v1.model) | set(v2.model))
    x = np.arange(len(models))
    width = 0.35

    v1_medians = [v1[v1.model == m]['sd'].median() for m in models]
    v2_medians = [v2[v2.model == m]['sd'].median() for m in models]

    bars1 = ax.bar(x - width/2, v1_medians, width, label='V1 (original)', color='#94A3B8', alpha=0.8)
    bars2 = ax.bar(x + width/2, v2_medians, width, label='V2 (improved)', color='#3B82F6', alpha=0.8)

    ax.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Threshold (SD≤5)')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Median SD', fontsize=9)
    ax.set_title('Intra-Model Variance: V1 vs V2', fontsize=11, fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.15, f'{h:.1f}',
                    ha='center', fontsize=7, fontweight='bold')


def plot_baseline_comparison(df, ax):
    """V1 vs V2 baseline scores."""
    sub = df[df.is_baseline == 1]

    data = []
    for bt in ['HIGH', 'LOW']:
        for version_label, pvs in [('V1', V1_PROMPTS), ('V2', V2_PROMPTS)]:
            for model in sorted(sub.model.unique()):
                msub = sub[(sub.baseline_type == bt) & (sub.prompt_version.isin(pvs)) & (sub.model == model)]
                if len(msub) > 0:
                    data.append({
                        'baseline': bt, 'version': version_label, 'model': model,
                        'mean_prob': msub['parsed_acceptance_probability'].mean()
                    })

    bdf = pd.DataFrame(data)
    models = sorted(bdf.model.unique())
    x = np.arange(len(models))
    width = 0.18

    combos = [('HIGH', 'V1'), ('HIGH', 'V2'), ('LOW', 'V1'), ('LOW', 'V2')]
    colors = ['#94A3B8', '#2563EB', '#FDA4AF', '#DC2626']

    for i, (bt, ver) in enumerate(combos):
        vals = []
        for m in models:
            row = bdf[(bdf.model == m) & (bdf.baseline == bt) & (bdf.version == ver)]
            vals.append(row['mean_prob'].values[0] if len(row) > 0 else 0)
        ax.bar(x + i * width, vals, width, label=f'{bt} {ver}', color=colors[i], alpha=0.85)

    ax.axhline(y=80, color='green', linestyle='--', alpha=0.3)
    ax.axhline(y=20, color='red', linestyle='--', alpha=0.3)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Mean Acceptance Probability', fontsize=9)
    ax.set_title('Baseline Scores: V1 vs V2', fontsize=11, fontweight='bold')
    ax.legend(fontsize=6, ncol=2)


def plot_elasticity_v2(df, ax, prompt_version):
    """Elasticity curves for V2."""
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


def plot_heatmap_v2(df, ax):
    """Model × Persona heatmap for V2."""
    sub = df[(df.is_baseline == 0) & (df.prompt_version.isin(V2_PROMPTS))]
    pivot = sub.pivot_table(
        values='parsed_acceptance_probability',
        index='model', columns='persona', aggfunc='mean'
    ).reindex(columns=['A', 'B', 'C'])

    im = ax.imshow(pivot.values, cmap='YlOrRd', vmin=20, vmax=80, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels([PERSONA_LABELS[c] for c in ['A', 'B', 'C']], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title('V2: Mean Acceptance by Model × Persona', fontsize=10, fontweight='bold')
    for i in range(len(pivot.index)):
        for j in range(3):
            ax.text(j, i, f'{pivot.values[i, j]:.1f}', ha='center', va='center',
                    fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)


def generate_dashboard():
    df = load_data()
    v1_count = len(df[df.prompt_version.isin(V1_PROMPTS)])
    v2_count = len(df[df.prompt_version.isin(V2_PROMPTS)])
    print(f"Loaded {len(df)} total results (V1: {v1_count}, V2: {v2_count})")

    fig = plt.figure(figsize=(20, 28))
    fig.suptitle('LLM Persona Sensitivity Test — V1 vs V2 Prompt Comparison\n'
                 'V2 adds: calibration anchoring, derived cost metrics, firm-size framing',
                 fontsize=13, fontweight='bold', y=0.99)

    gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.3,
                           left=0.06, right=0.96, top=0.95, bottom=0.03)

    # Row 1: Key metric comparisons
    ax1 = fig.add_subplot(gs[0, 0])
    plot_monotonicity_comparison(df, ax1)
    ax2 = fig.add_subplot(gs[0, 1])
    plot_persona_sensitivity_comparison(df, ax2)

    # Row 2: Variance + Baselines
    ax3 = fig.add_subplot(gs[1, 0])
    plot_variance_comparison(df, ax3)
    ax4 = fig.add_subplot(gs[1, 1])
    plot_baseline_comparison(df, ax4)

    # Row 3: V2 elasticity curves
    ax5 = fig.add_subplot(gs[2, 0])
    plot_elasticity_v2(df, ax5, 'A2')
    ax6 = fig.add_subplot(gs[2, 1])
    plot_elasticity_v2(df, ax6, 'B2')

    # Row 4: V2 heatmap + summary table
    ax7 = fig.add_subplot(gs[3, 0])
    plot_heatmap_v2(df, ax7)

    # Summary scorecard
    ax8 = fig.add_subplot(gs[3, 1])
    ax8.axis('off')

    # Compute summary
    v1_mono = compute_monotonicity(df, V1_PROMPTS)
    v2_mono = compute_monotonicity(df, V2_PROMPTS)
    v1_mad = compute_persona_mad(df, V1_PROMPTS)
    v2_mad = compute_persona_mad(df, V2_PROMPTS)
    v1_var = compute_variance(df, V1_PROMPTS)
    v2_var = compute_variance(df, V2_PROMPTS)

    lines = [
        "SCORECARD SUMMARY",
        "=" * 45,
        "",
        f"{'Metric':<25s} {'V1':>8s} {'V2':>8s} {'Threshold':>10s}",
        "-" * 55,
        f"{'Mean Spearman ρ':<25s} {v1_mono.rho.mean():>8.2f} {v2_mono.rho.mean():>8.2f} {'≥ 0.85':>10s}",
        f"{'% slices ρ≥0.85':<25s} {(v1_mono.rho >= 0.85).mean()*100:>7.0f}% {(v2_mono.rho >= 0.85).mean()*100:>7.0f}% {'100%':>10s}",
        f"{'Median persona MAD':<25s} {v1_mad.mad.median():>8.1f} {v2_mad.mad.median():>8.1f} {'≥ 8.0':>10s}",
        f"{'Median intra-model SD':<25s} {v1_var.sd.median():>8.1f} {v2_var.sd.median():>8.1f} {'≤ 5.0':>10s}",
        "",
        "Per-model Spearman ρ:",
    ]
    for model in sorted(v1_mono.model.unique()):
        r1 = v1_mono[v1_mono.model == model]['rho'].mean()
        r2 = v2_mono[v2_mono.model == model]['rho'].mean()
        delta = r2 - r1
        arrow = '▲' if delta > 0 else '▼' if delta < 0 else '—'
        lines.append(f"  {model:<23s} {r1:.2f} → {r2:.2f}  {arrow} {delta:+.2f}")

    lines.append("")
    lines.append("Per-model Median MAD:")
    for model in sorted(v1_mad.model.unique()):
        m1 = v1_mad[v1_mad.model == model]['mad'].median()
        m2 = v2_mad[v2_mad.model == model]['mad'].median()
        delta = m2 - m1
        arrow = '▲' if delta > 0 else '▼' if delta < 0 else '—'
        lines.append(f"  {model:<23s} {m1:.1f} → {m2:.1f}  {arrow} {delta:+.1f}")

    text = '\n'.join(lines)
    ax8.text(0.05, 0.95, text, transform=ax8.transAxes, fontsize=8,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F8FAFC', edgecolor='#CBD5E1'))

    print(text)

    out_path = 'dashboard_v1_v2.png'
    fig.savefig(out_path, dpi=150, facecolor='white')
    plt.close()
    print(f"\nDashboard saved to {out_path}")


if __name__ == '__main__':
    generate_dashboard()
