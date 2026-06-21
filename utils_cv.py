import numpy as np
import json
import os
import matplotlib.pyplot as plt


def analyze_cv_results(results_dir):
    """
    分析交叉验证结果并生成报告
    """
    summary_file = os.path.join(results_dir, 'cross_validation', 'summary', 'cv_summary.json')

    if not os.path.exists(summary_file):
        print(f"Summary file not found: {summary_file}")
        return None

    with open(summary_file, 'r') as f:
        summary = json.load(f)

    print("\n" + "=" * 60)
    print("CROSS VALIDATION ANALYSIS REPORT")
    print("=" * 60)

    # 打印配置信息
    print("\nConfiguration:")
    for key, value in summary['config'].items():
        print(f"  {key}: {value}")

    # 打印指标汇总
    metrics = summary['metrics_summary']
    print("\nPerformance Metrics:")
    print(f"  Mean Validation Loss: {metrics['mean_val_loss']:.4f} ± {metrics['std_val_loss']:.4f}")
    print(f"  Mean Test Loss: {metrics['mean_test_loss']:.4f} ± {metrics['std_test_loss']:.4f}")
    print(f"  Range: [{metrics['min_val_loss']:.4f}, {metrics['max_val_loss']:.4f}]")

    # 建议
    print("\nRecommendations:")
    if metrics['std_val_loss'] < 0.05:
        print("  ✓ Low variance across folds: Model is stable")
    else:
        print("  ⚠ High variance across folds: Consider more data or regularization")

    best_fold = np.argmin(metrics['folds_val_loss']) + 1
    print(f"  Best performing fold: Fold {best_fold}")

    return summary


def compare_cv_runs(run_dirs, labels=None):
    """
    比较多次交叉验证运行的结果
    """
    plt.figure(figsize=(10, 6))

    for i, run_dir in enumerate(run_dirs):
        summary_file = os.path.join(run_dir, 'cross_validation', 'summary', 'cv_summary.json')

        if os.path.exists(summary_file):
            with open(summary_file, 'r') as f:
                summary = json.load(f)

            label = labels[i] if labels else f'Run {i + 1}'
            metrics = summary['metrics_summary']

            plt.errorbar(
                i, metrics['mean_val_loss'],
                yerr=metrics['std_val_loss'],
                fmt='o', capsize=10, capthick=2,
                label=f"{label}: {metrics['mean_val_loss']:.4f}±{metrics['std_val_loss']:.4f}",
                markersize=10
            )

    plt.xlabel('Experimental Runs')
    plt.ylabel('Validation Loss')
    plt.title('Cross Validation Results Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig('cv_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()