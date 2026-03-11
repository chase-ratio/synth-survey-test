import sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

conn = sqlite3.connect('results.db')
conn.row_factory = sqlite3.Row

FILTER = """
    model='gpt-5.4' AND prompt_version='B4'
    AND is_valid_json=1 AND retry_attempt_n=0 AND is_baseline=0
"""

# ── Color scheme ──
COLORS = {'A': '#2E86AB', 'B': '#A23B72', 'C': '#F18F01'}
BG = '#FAFAFA'
GRID_COLOR = '#E0E0E0'

fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor=BG)
fig.suptitle('LLM Synthetic Data Generation — Full Run Results (GPT 5.4 / B4)',
             fontsize=15, fontweight='bold', y=0.97, color='#222222')

# ════════════════════════════════════════════
# Panel 1 – Elasticity Curves (top-left)
# ════════════════════════════════════════════
ax = axes[0, 0]
ax.set_facecolor(BG)
for persona in ['A', 'B', 'C']:
    rows = conn.execute(f"""
        SELECT discount_percent, AVG(parsed_acceptance_probability) as mean_acc
        FROM results WHERE {FILTER} AND persona=?
        GROUP BY discount_percent ORDER BY discount_percent
    """, (persona,)).fetchall()
    x = [r['discount_percent'] for r in rows]
    y = [r['mean_acc'] for r in rows]
    ax.plot(x, y, 'o-', color=COLORS[persona], linewidth=2.2, markersize=7,
            label=f'Persona {persona}', zorder=3)

ax.set_xlabel('Discount %', fontsize=10)
ax.set_ylabel('Acceptance Probability', fontsize=10)
ax.set_title('Elasticity Curves by Persona', fontsize=11, fontweight='bold', pad=8)
ax.legend(fontsize=9, framealpha=0.9)
ax.grid(True, color=GRID_COLOR, linewidth=0.6)
ax.set_xticks([0, 5, 15, 25])

# ════════════════════════════════════════════
# Panel 2 – Persona Sensitivity (top-right)
# ════════════════════════════════════════════
ax = axes[0, 1]
ax.set_facecolor(BG)
means = {'A': 43.6, 'B': 58.8, 'C': 64.3}
bars = ax.bar(means.keys(), means.values(),
              color=[COLORS[p] for p in means], width=0.55, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, means.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.2,
            f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333')
ax.set_ylabel('Mean Acceptance Probability', fontsize=10)
ax.set_xlabel('Persona', fontsize=10)
ax.set_title('Persona Sensitivity', fontsize=11, fontweight='bold', pad=8)
ax.set_ylim(0, 80)
ax.grid(axis='y', color=GRID_COLOR, linewidth=0.6)

# ════════════════════════════════════════════
# Panel 3 – Distribution Histogram (bottom-left)
# ════════════════════════════════════════════
ax = axes[1, 0]
ax.set_facecolor(BG)
probs = [r[0] for r in conn.execute(f"""
    SELECT parsed_acceptance_probability FROM results WHERE {FILTER}
""").fetchall()]

ax.hist(probs, bins=20, color='#457B9D', edgecolor='white', linewidth=0.8, alpha=0.9)
ax.axvline(np.mean(probs), color='#E63946', linestyle='--', linewidth=1.5,
           label=f'Mean = {np.mean(probs):.1f}')
ax.set_xlabel('Acceptance Probability', fontsize=10)
ax.set_ylabel('Count', fontsize=10)
ax.set_title(f'Distribution of Acceptance Probability (n={len(probs):,})', fontsize=11, fontweight='bold', pad=8)
ax.legend(fontsize=9)
ax.grid(axis='y', color=GRID_COLOR, linewidth=0.6)

# ════════════════════════════════════════════
# Panel 4 – Driver Category (bottom-right)
# ════════════════════════════════════════════
ax = axes[1, 1]
ax.set_facecolor(BG)
drivers = conn.execute(f"""
    SELECT parsed_driver_category, COUNT(*) as cnt
    FROM results WHERE {FILTER}
    GROUP BY parsed_driver_category ORDER BY cnt DESC
""").fetchall()
labels = [r['parsed_driver_category'] for r in drivers]
counts = [r['cnt'] for r in drivers]
total = sum(counts)
pcts = [c/total*100 for c in counts]

bar_colors = ['#264653', '#2A9D8F', '#E9C46A', '#F4A261', '#E76F51', '#457B9D', '#A23B72']
bars = ax.barh(labels[::-1], pcts[::-1], color=bar_colors[:len(labels)][::-1],
               edgecolor='white', linewidth=0.8, height=0.6)
for bar, pct in zip(bars, pcts[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{pct:.1f}%', va='center', fontsize=9, color='#333')
ax.set_xlabel('Share of Responses (%', fontsize=10)
ax.set_title('Driver Category Distribution', fontsize=11, fontweight='bold', pad=8)
ax.set_xlim(0, max(pcts) + 6)
ax.grid(axis='x', color=GRID_COLOR, linewidth=0.6)

# ── Final layout ──
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig('dashboard_final.png', dpi=150, facecolor=BG, bbox_inches='tight')
plt.close()
conn.close()
print("Saved dashboard_final.png")
