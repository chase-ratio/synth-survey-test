"""Generate analysis dashboard from results database."""
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from config import DB_PATH

# Color palette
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
        "SELECT * FROM results WHERE is_valid_json = 1 AND retry_attempt_n = 0",
        conn,
    )
    conn.close()
    return df


def plot_baseline_heatmap(df, ax, baseline_type, prompt_version):
    """Model × Persona heatmap for a baseline + prompt combo."""
    sub = df[(df.baseline_type == baseline_type) & (df.prompt_version == prompt_version)]
    pivot = sub.pivot_table(
        values='parsed_acceptance_probability',
        index='model',
        columns='persona',
        aggfunc='mean',
    )
    pivot = pivot.reindex(columns=['A', 'B', 'C'])

    threshold = 80 if baseline_type == 'HIGH' else 20
    vmin, vmax = (60, 100) if baseline_type == 'HIGH' else (0, 50)

    im = ax.imshow(pivot.values, cmap='RdYlGn' if baseline_type == 'HIGH' else 'RdYlGn_r',
                   vmin=vmin, vmax=vmax, aspect='auto')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([PERSONA_LABELS.get(c, c) for c in pivot.columns], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title(f'Baseline {baseline_type} — Prompt {prompt_version}\n(threshold: {"≥" if baseline_type == "HIGH" else "≤"}{threshold})',
                 fontsize=9, fontweight='bold')

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            passed = (baseline_type == 'HIGH' and val >= 80) or (baseline_type == 'LOW' and val <= 20)
            color = 'white' if (baseline_type == 'HIGH' and val < 75) or (baseline_type == 'LOW' and val > 35) else 'black'
            ax.text(j, i, f'{val:.0f}\n{"PASS" if passed else "FAIL"}',
                    ha='center', va='center', fontsize=8, fontweight='bold', color=color)
    return im


def plot_baseline_variance(df, ax):
    """Box plot of variance across replications for baselines."""
    sub = df[df.is_baseline == 1].copy()
    sub['group'] = sub['model'] + '\n' + sub['baseline_type'] + ' P' + sub['prompt_version']

    groups = sub.groupby(['model', 'baseline_type', 'prompt_version', 'persona'])
    variances = groups['parsed_acceptance_probability'].std().reset_index()
    variances.columns = ['model', 'baseline_type', 'prompt_version', 'persona', 'sd']
    variances = variances.dropna()

    models = sorted(variances.model.unique())
    positions = []
    labels = []
    data = []
    colors_list = []
    pos = 0
    for model in models:
        msub = variances[variances.model == model]
        data.append(msub['sd'].values)
        positions.append(pos)
        labels.append(model)
        colors_list.append(COLORS.get(model, '#888'))
        pos += 1

    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7, rotation=15)
    ax.set_ylabel('Std Dev across 5 reps', fontsize=8)
    ax.set_title('Intra-Model Variance (Baselines)', fontsize=9, fontweight='bold')
    ax.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Threshold (SD ≤ 5)')
    ax.legend(fontsize=7)


def plot_driver_distribution(df, ax):
    """Stacked bar of Driver_Category by model."""
    sub = df[df.is_baseline == 1].copy()
    ct = pd.crosstab(sub['model'], sub['parsed_driver_category'], normalize='index') * 100

    ct.plot(kind='barh', stacked=True, ax=ax, colormap='Set2', edgecolor='white', linewidth=0.5)
    ax.set_xlabel('% of responses', fontsize=8)
    ax.set_title('Driver Category Distribution (Baselines)', fontsize=9, fontweight='bold')
    ax.legend(fontsize=6, loc='lower right', ncol=2)
    ax.tick_params(labelsize=7)


def plot_prompt_ab_comparison(df, ax):
    """Grouped bar comparing Prompt A vs B means by model and baseline type."""
    sub = df[df.is_baseline == 1].copy()
    means = sub.groupby(['model', 'prompt_version', 'baseline_type'])['parsed_acceptance_probability'].mean().reset_index()

    models = sorted(means.model.unique())
    x = np.arange(len(models))
    width = 0.18

    for i, (bt, pv) in enumerate([('HIGH', 'A'), ('HIGH', 'B'), ('LOW', 'A'), ('LOW', 'B')]):
        vals = []
        for m in models:
            row = means[(means.model == m) & (means.prompt_version == pv) & (means.baseline_type == bt)]
            vals.append(row['parsed_acceptance_probability'].values[0] if len(row) > 0 else 0)
        label = f'{bt} / Prompt {pv}'
        color = ['#2563EB', '#60A5FA', '#DC2626', '#F87171'][i]
        ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Mean Acceptance Probability', fontsize=8)
    ax.set_title('A/B Prompt Comparison by Baseline', fontsize=9, fontweight='bold')
    ax.legend(fontsize=6, ncol=2)
    ax.axhline(y=80, color='green', linestyle='--', alpha=0.3)
    ax.axhline(y=20, color='red', linestyle='--', alpha=0.3)


def plot_persona_sensitivity(df, ax):
    """Show how each model differentiates between personas."""
    sub = df[df.is_baseline == 1].copy()
    means = sub.groupby(['model', 'persona', 'baseline_type'])['parsed_acceptance_probability'].mean().reset_index()

    models = sorted(means.model.unique())
    x = np.arange(len(models))
    width = 0.12

    for i, (persona, bt) in enumerate([('A', 'HIGH'), ('B', 'HIGH'), ('C', 'HIGH'),
                                         ('A', 'LOW'), ('B', 'LOW'), ('C', 'LOW')]):
        vals = []
        for m in models:
            row = means[(means.model == m) & (means.persona == persona) & (means.baseline_type == bt)]
            vals.append(row['parsed_acceptance_probability'].values[0] if len(row) > 0 else 0)
        colors = ['#1E40AF', '#3B82F6', '#93C5FD', '#991B1B', '#EF4444', '#FCA5A5']
        label = f'{PERSONA_LABELS[persona][:8]} ({bt})'
        ax.bar(x + i * width, vals, width, label=label, color=colors[i], alpha=0.85)

    ax.set_xticks(x + 2.5 * width)
    ax.set_xticklabels(models, fontsize=7, rotation=15)
    ax.set_ylabel('Mean Acceptance Probability', fontsize=8)
    ax.set_title('Persona Sensitivity by Model', fontsize=9, fontweight='bold')
    ax.legend(fontsize=5, ncol=3, loc='upper right')


def plot_latency(df, ax):
    """Latency distribution by model."""
    sub = df[df.is_baseline == 1].copy()
    models = sorted(sub.model.unique())
    data = [sub[sub.model == m]['latency_ms'].values for m in models]
    colors_list = [COLORS.get(m, '#888') for m in models]

    bp = ax.boxplot(data, labels=models, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('Latency (ms)', fontsize=8)
    ax.set_title('API Latency Distribution', fontsize=9, fontweight='bold')
    ax.tick_params(labelsize=7)


def generate_dashboard():
    df = load_data()
    print(f"Loaded {len(df)} valid results")

    fig = plt.figure(figsize=(18, 22))
    fig.suptitle('LLM Persona Sensitivity Test — Baseline Dashboard',
                 fontsize=14, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(4, 2, hspace=0.4, wspace=0.3,
                           left=0.06, right=0.96, top=0.94, bottom=0.04)

    # Row 1: Heatmaps
    ax1 = fig.add_subplot(gs[0, 0])
    plot_baseline_heatmap(df, ax1, 'HIGH', 'A')
    ax2 = fig.add_subplot(gs[0, 1])
    plot_baseline_heatmap(df, ax2, 'LOW', 'A')

    # Row 2: Heatmaps prompt B + variance
    ax3 = fig.add_subplot(gs[1, 0])
    plot_baseline_heatmap(df, ax3, 'HIGH', 'B')
    ax4 = fig.add_subplot(gs[1, 1])
    plot_baseline_heatmap(df, ax4, 'LOW', 'B')

    # Row 3: A/B comparison + Driver distribution
    ax5 = fig.add_subplot(gs[2, 0])
    plot_prompt_ab_comparison(df, ax5)
    ax6 = fig.add_subplot(gs[2, 1])
    plot_driver_distribution(df, ax6)

    # Row 4: Persona sensitivity + Latency
    ax7 = fig.add_subplot(gs[3, 0])
    plot_persona_sensitivity(df, ax7)
    ax8 = fig.add_subplot(gs[3, 1])
    plot_latency(df, ax8)

    out_path = 'dashboard_baselines.png'
    fig.savefig(out_path, dpi=150, facecolor='white')
    plt.close()
    print(f"Dashboard saved to {out_path}")


if __name__ == '__main__':
    generate_dashboard()
