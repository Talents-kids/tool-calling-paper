#!/usr/bin/env python3
"""
Generate Architecture Diagram for the tool-calling paper.
Shows the two-stage training pipeline and inference flow with <tool_call> tags.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib
matplotlib.use('Agg')

from pathlib import Path

# Paths
SCRIPT_DIR = Path(__file__).parent
FIGURES_DIR = SCRIPT_DIR.parent / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def create_architecture_diagram():
    """Create the main architecture diagram showing tool calling flow."""

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 10)
    ax.axis('off')

    # Colors
    colors = {
        'input': '#E3F2FD',      # Light blue
        'model': '#FFF3E0',      # Light orange
        'decision': '#F3E5F5',   # Light purple
        'tool': '#E8F5E9',       # Light green
        'output': '#FFEBEE',     # Light red
        'training': '#E0F7FA',   # Light cyan
    }

    # Title
    ax.text(7, 9.5, 'Two-Stage Training & Inference Architecture',
            fontsize=16, fontweight='bold', ha='center', va='center')

    # ==================== TRAINING PIPELINE (Top) ====================
    ax.text(7, 8.8, 'Training Pipeline', fontsize=12, ha='center',
            style='italic', color='gray')

    # Stage 1: SFT
    sft_box = FancyBboxPatch((0.5, 7.5), 3, 1, boxstyle="round,pad=0.05",
                              facecolor=colors['training'], edgecolor='#00796B', linewidth=2)
    ax.add_patch(sft_box)
    ax.text(2, 8, 'Stage 1: SFT', fontsize=11, fontweight='bold', ha='center', va='center')
    ax.text(2, 7.7, 'Tool calling capability', fontsize=9, ha='center', va='center', color='gray')

    # Arrow SFT -> DPO
    ax.annotate('', xy=(5.5, 8), xytext=(3.5, 8),
                arrowprops=dict(arrowstyle='->', color='#00796B', lw=2))
    ax.text(4.5, 8.2, 'checkpoint', fontsize=8, ha='center', color='#00796B')

    # Stage 2: DPO
    dpo_box = FancyBboxPatch((5.5, 7.5), 3, 1, boxstyle="round,pad=0.05",
                              facecolor=colors['training'], edgecolor='#7B1FA2', linewidth=2)
    ax.add_patch(dpo_box)
    ax.text(7, 8, 'Stage 2: DPO', fontsize=11, fontweight='bold', ha='center', va='center')
    ax.text(7, 7.7, 'When NOT to use tools', fontsize=9, ha='center', va='center', color='gray')

    # Arrow DPO -> Final Model
    ax.annotate('', xy=(10.5, 8), xytext=(8.5, 8),
                arrowprops=dict(arrowstyle='->', color='#7B1FA2', lw=2))

    # Final Model
    final_box = FancyBboxPatch((10.5, 7.5), 3, 1, boxstyle="round,pad=0.05",
                                facecolor=colors['model'], edgecolor='#E65100', linewidth=2)
    ax.add_patch(final_box)
    ax.text(12, 8, 'Qwen3-8B DPO v2.2', fontsize=10, fontweight='bold', ha='center', va='center')
    ax.text(12, 7.7, '73% no-tool / 100% tool', fontsize=9, ha='center', va='center', color='gray')

    # DPO Details box
    dpo_details = FancyBboxPatch((5.5, 6.3), 3, 1, boxstyle="round,pad=0.03",
                                  facecolor='white', edgecolor='#7B1FA2', linewidth=1, linestyle='--')
    ax.add_patch(dpo_details)
    ax.text(7, 6.95, 'β=0.1, 2 epochs', fontsize=9, ha='center', va='center')
    ax.text(7, 6.65, '376 diverse examples', fontsize=9, ha='center', va='center', color='#7B1FA2')
    ax.text(7, 6.45, '(NOT uniform!)', fontsize=8, ha='center', va='center', color='red')

    # ==================== INFERENCE FLOW (Bottom) ====================
    ax.text(7, 5.2, 'Inference Flow with <tool_call> Tags', fontsize=12, ha='center',
            style='italic', color='gray')

    # User Query
    query_box = FancyBboxPatch((0.5, 3.2), 2.5, 1.2, boxstyle="round,pad=0.05",
                                facecolor=colors['input'], edgecolor='#1565C0', linewidth=2)
    ax.add_patch(query_box)
    ax.text(1.75, 3.95, 'User Query', fontsize=10, fontweight='bold', ha='center', va='center')
    ax.text(1.75, 3.6, '"What activities for', fontsize=8, ha='center', va='center')
    ax.text(1.75, 3.35, '5-year-old?"', fontsize=8, ha='center', va='center')

    # Arrow to Model
    ax.annotate('', xy=(4.3, 3.8), xytext=(3, 3.8),
                arrowprops=dict(arrowstyle='->', color='#1565C0', lw=2))

    # LLM Decision
    decision_box = FancyBboxPatch((4.3, 2.9), 2.8, 1.8, boxstyle="round,pad=0.05",
                                   facecolor=colors['decision'], edgecolor='#7B1FA2', linewidth=2)
    ax.add_patch(decision_box)
    ax.text(5.7, 4.4, 'LLM Decision', fontsize=10, fontweight='bold', ha='center', va='center')
    ax.text(5.7, 4.0, 'Tool needed?', fontsize=9, ha='center', va='center')

    # Decision diamond
    diamond = plt.Polygon([[5.7, 3.6], [6.1, 3.3], [5.7, 3.0], [5.3, 3.3]],
                          facecolor='#CE93D8', edgecolor='#7B1FA2', linewidth=1.5)
    ax.add_patch(diamond)

    # YES path (Tool Call)
    ax.annotate('', xy=(8.5, 3.8), xytext=(7.1, 3.8),
                arrowprops=dict(arrowstyle='->', color='#388E3C', lw=2))
    ax.text(7.8, 4.05, 'YES', fontsize=9, fontweight='bold', ha='center', color='#388E3C')

    # Tool Call Box
    tool_box = FancyBboxPatch((8.5, 2.7), 3, 2.2, boxstyle="round,pad=0.05",
                               facecolor=colors['tool'], edgecolor='#388E3C', linewidth=2)
    ax.add_patch(tool_box)
    ax.text(10, 4.6, '<tool_call>', fontsize=10, fontweight='bold', ha='center',
            va='center', family='monospace', color='#1B5E20')
    ax.text(10, 4.2, '{"name": "search_resources",', fontsize=7, ha='center',
            va='center', family='monospace')
    ax.text(10, 3.9, ' "args": {"age": 5}}', fontsize=7, ha='center',
            va='center', family='monospace')
    ax.text(10, 3.5, '</tool_call>', fontsize=10, fontweight='bold', ha='center',
            va='center', family='monospace', color='#1B5E20')

    # Tool Result
    ax.text(10, 3.1, '↓ execute ↓', fontsize=8, ha='center', color='gray')
    ax.text(10, 2.85, '<tool_result>...</tool_result>', fontsize=7, ha='center',
            va='center', family='monospace', color='#1B5E20')

    # NO path (Direct Response)
    ax.annotate('', xy=(5.7, 1.7), xytext=(5.7, 2.9),
                arrowprops=dict(arrowstyle='->', color='#D32F2F', lw=2))
    ax.text(6.1, 2.3, 'NO', fontsize=9, fontweight='bold', ha='left', color='#D32F2F')

    # Direct Response Box
    direct_box = FancyBboxPatch((4.2, 0.7), 3, 1, boxstyle="round,pad=0.05",
                                 facecolor=colors['output'], edgecolor='#D32F2F', linewidth=2)
    ax.add_patch(direct_box)
    ax.text(5.7, 1.35, 'Direct Response', fontsize=10, fontweight='bold', ha='center', va='center')
    ax.text(5.7, 0.95, '(No tool needed)', fontsize=9, ha='center', va='center', color='gray')

    # Final Output
    output_box = FancyBboxPatch((10.5, 0.7), 3, 1, boxstyle="round,pad=0.05",
                                 facecolor='#C8E6C9', edgecolor='#2E7D32', linewidth=2)
    ax.add_patch(output_box)
    ax.text(12, 1.35, 'Final Response', fontsize=10, fontweight='bold', ha='center', va='center')
    ax.text(12, 0.95, 'to User', fontsize=9, ha='center', va='center', color='gray')

    # Arrows to Final Output
    ax.annotate('', xy=(10.5, 1.2), xytext=(7.2, 1.2),
                arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=2))
    ax.annotate('', xy=(10.5, 1.9), xytext=(10, 2.7),
                arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=2))

    # ==================== KEY INSIGHT BOX ====================
    insight_box = FancyBboxPatch((0.5, -0.3), 5, 0.8, boxstyle="round,pad=0.05",
                                  facecolor='#FFF9C4', edgecolor='#F9A825', linewidth=2)
    ax.add_patch(insight_box)
    ax.text(3, 0.25, 'Key Insight: DPO teaches when NOT to call tools',
            fontsize=9, fontweight='bold', ha='center', va='center')
    ax.text(3, -0.05, 'Diverse rejected examples >> Uniform rejected examples',
            fontsize=8, ha='center', va='center', color='#E65100')

    # Platform note
    ax.text(12, 0.1, 'Platform: Tinker', fontsize=8, ha='center',
            va='center', color='gray', style='italic')

    plt.tight_layout()
    output_path = FIGURES_DIR / 'architecture_diagram.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == '__main__':
    print("Generating Architecture Diagram...")
    create_architecture_diagram()
    print("Done!")
