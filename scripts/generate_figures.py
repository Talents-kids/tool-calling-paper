#!/usr/bin/env python3
"""
Generate figures for the tool-calling paper.
Run this script to create all figures in paper/figures/
"""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Paths
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "metrics"
FIGURES_DIR = SCRIPT_DIR.parent / "paper" / "figures"

# Ensure figures directory exists
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics(filename):
    """Load metrics from JSONL file."""
    metrics = []
    filepath = DATA_DIR / filename
    if not filepath.exists():
        print(f"Warning: {filepath} not found")
        return []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                metrics.append(json.loads(line))
    return metrics


def figure1_dpo_evolution():
    """Figure 1: DPO Evolution - No-Tool Accuracy across versions."""
    print("Generating Figure 1: DPO Evolution...")

    fig, ax = plt.subplots(figsize=(10, 6))

    # Data from experiments
    versions = ['Base\n(SFT only)', 'DPO v1\n(134 pairs)', 'DPO v2\n(1133 uniform)', 'DPO v2.1\n(diverse β=0.5)', 'DPO v2.2\n(diverse β=0.1)']
    no_tool_acc = [18, 36, 27, 45, 73]
    tool_acc = [100, 100, 100, 100, 100]

    x = np.arange(len(versions))
    width = 0.35

    bars1 = ax.bar(x - width/2, no_tool_acc, width, label='No-Tool Accuracy', color='#2196F3', edgecolor='black')
    bars2 = ax.bar(x + width/2, tool_acc, width, label='Tool Accuracy', color='#4CAF50', alpha=0.7, edgecolor='black')

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('DPO Evolution: Teaching LLMs When NOT to Use Tools')
    ax.set_xticks(x)
    ax.set_xticklabels(versions)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 115)

    # Add value labels
    for bar, val in zip(bars1, no_tool_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val}%', ha='center', fontweight='bold', fontsize=10)

    # Highlight best result
    ax.annotate('Best!', xy=(4 - width/2, 73), xytext=(4 - width/2, 90),
                ha='center', fontsize=11, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green', lw=2))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'dpo_evolution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / 'dpo_evolution.png'}")


def figure2_uniform_vs_diverse():
    """Figure 2: Uniform vs Diverse rejected examples comparison."""
    print("Generating Figure 2: Uniform vs Diverse...")

    fig, ax = plt.subplots(figsize=(8, 6))

    # Data (renamed: V7.1->DPO v2, V7.3->DPO v2.2)
    categories = ['DPO v2\n(Uniform Rejected)', 'DPO v2.2\n(Diverse Rejected)']
    examples = [1133, 376]
    accuracy = [27, 73]

    x = np.arange(len(categories))
    width = 0.35

    # Normalize examples for visualization (divide by 15 to fit scale)
    examples_scaled = [e / 15 for e in examples]

    bars1 = ax.bar(x - width/2, examples_scaled, width, label='DPO Examples (÷15)',
                   color='#FF9800', edgecolor='black')
    bars2 = ax.bar(x + width/2, accuracy, width, label='No-Tool Accuracy (%)',
                   color='#E91E63', edgecolor='black')

    ax.set_ylabel('Value')
    ax.set_title('Rejected Diversity: Quality > Quantity\n(376 diverse examples beat 1,133 uniform)')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(0, 100)

    # Add value labels
    for bar, val in zip(bars1, examples):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val}', ha='center', fontsize=10)
    for bar, val in zip(bars2, accuracy):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val}%', ha='center', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'uniform_vs_diverse.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / 'uniform_vs_diverse.png'}")


def figure3_8b_vs_32b():
    """Figure 3: 8B vs 32B model comparison."""
    print("Generating Figure 3: 8B vs 32B Compression...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = ['Qwen3-32B SFT\n(Fireworks)', 'Qwen3-8B DPO v2.2\n(Tinker)']

    # Left: Model size
    ax1 = axes[0]
    sizes = [32, 8]
    colors = ['#FF5722', '#4CAF50']

    bars = ax1.bar(models, sizes, color=colors, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Model Size (Billion Parameters)')
    ax1.set_title('4x Model Compression')
    ax1.set_ylim(0, 40)

    for bar, size in zip(bars, sizes):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{size}B', ha='center', fontweight='bold', fontsize=14)

    # Compression arrow
    ax1.annotate('', xy=(1, 12), xytext=(0, 28),
                arrowprops=dict(arrowstyle='->', color='red', lw=3))
    ax1.text(0.5, 22, '4x smaller', ha='center', color='red', fontweight='bold', fontsize=12)

    # Right: Response quality (avg tokens)
    ax2 = axes[1]
    tokens = [722, 715]

    bars2 = ax2.bar(models, tokens, color=colors, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Average Response Tokens')
    ax2.set_title('Same Quality')
    ax2.set_ylim(700, 730)

    for bar, tok in zip(bars2, tokens):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(tok), ha='center', fontweight='bold', fontsize=14)

    # Add comparison line
    ax2.axhline(y=718.5, color='gray', linestyle='--', alpha=0.5)
    ax2.text(0.5, 725, 'Nearly identical!', ha='center', color='green', fontweight='bold', fontsize=11)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '8b_vs_32b.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / '8b_vs_32b.png'}")


def figure4_dpo_loss_curves():
    """Figure 4: DPO training loss curves comparison."""
    print("Generating Figure 4: DPO Loss Curves...")

    # Load metrics (renamed from V7.x to DPO vX)
    dpo_v1_metrics = load_metrics('dpo_v1_metrics.jsonl')
    dpo_v2_metrics = load_metrics('dpo_v2_metrics.jsonl')
    dpo_v22_metrics = load_metrics('dpo_v2.2_metrics.jsonl')

    fig, ax = plt.subplots(figsize=(10, 6))

    if dpo_v1_metrics:
        steps = [m['step'] for m in dpo_v1_metrics]
        loss = [m['dpo_loss'] for m in dpo_v1_metrics]
        ax.plot(steps, loss, 'b-', linewidth=2, label='DPO v1 (134 examples)', alpha=0.7)

    if dpo_v2_metrics:
        steps = [m['step'] for m in dpo_v2_metrics]
        loss = [m['dpo_loss'] for m in dpo_v2_metrics]
        ax.plot(steps, loss, 'r-', linewidth=2, label='DPO v2 (1133 uniform)', alpha=0.7)

    if dpo_v22_metrics:
        steps = [m['step'] for m in dpo_v22_metrics]
        loss = [m['dpo_loss'] for m in dpo_v22_metrics]
        ax.plot(steps, loss, 'g-', linewidth=2, label='DPO v2.2 (376 diverse)', alpha=0.9)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('DPO Loss')
    ax.set_title('DPO Training Loss Curves (β=0.1, 2 epochs)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'dpo_loss_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / 'dpo_loss_curves.png'}")


def figure5_reward_margins():
    """Figure 5: Reward margins during DPO v2.2 training."""
    print("Generating Figure 5: Reward Margins...")

    dpo_v22_metrics = load_metrics('dpo_v2.2_metrics.jsonl')

    if not dpo_v22_metrics:
        print("  Skipped: No DPO v2.2 metrics found")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    steps = [m['step'] for m in dpo_v22_metrics]
    chosen = [m['chosen_reward'] for m in dpo_v22_metrics]
    rejected = [m['rejected_reward'] for m in dpo_v22_metrics]

    ax.plot(steps, chosen, 'b-', linewidth=2, label='Chosen Reward')
    ax.plot(steps, rejected, 'r-', linewidth=2, label='Rejected Reward')
    ax.fill_between(steps, chosen, rejected, alpha=0.2, color='green', label='Margin')

    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Reward')
    ax.set_title('DPO v2.2 Training: Reward Margins (376 diverse examples)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'reward_margins.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / 'reward_margins.png'}")


def figure6_accuracy_convergence():
    """Figure 6: DPO accuracy convergence."""
    print("Generating Figure 6: Accuracy Convergence...")

    dpo_v22_metrics = load_metrics('dpo_v2.2_metrics.jsonl')

    if not dpo_v22_metrics:
        print("  Skipped: No DPO v2.2 metrics found")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    steps = [m['step'] for m in dpo_v22_metrics]
    accuracy = [m['accuracy'] * 100 for m in dpo_v22_metrics]

    ax.plot(steps, accuracy, 'g-', linewidth=2, marker='o', markersize=6)
    ax.axhline(y=100, color='green', linestyle='--', alpha=0.3)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Preference Accuracy (%)')
    ax.set_title('DPO v2.2 Training: Fast Convergence to 100% Preference Accuracy')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Mark where 100% is reached
    for i, acc in enumerate(accuracy):
        if acc >= 100:
            ax.annotate(f'100% at step {steps[i]}',
                       xy=(steps[i], 100), xytext=(steps[i]+2, 85),
                       fontsize=10, color='green',
                       arrowprops=dict(arrowstyle='->', color='green'))
            break

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'accuracy_convergence.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {FIGURES_DIR / 'accuracy_convergence.png'}")


def main():
    print("=" * 60)
    print("Generating figures for tool-calling paper")
    print("=" * 60)
    print(f"Output directory: {FIGURES_DIR}")
    print()

    # Generate all figures
    figure1_dpo_evolution()
    figure2_uniform_vs_diverse()
    figure3_8b_vs_32b()
    figure4_dpo_loss_curves()
    figure5_reward_margins()
    figure6_accuracy_convergence()

    print()
    print("=" * 60)
    print("Done! Generated figures:")
    for f in sorted(FIGURES_DIR.glob('*.png')):
        print(f"  - {f.name}")
    print("=" * 60)


if __name__ == '__main__':
    main()
