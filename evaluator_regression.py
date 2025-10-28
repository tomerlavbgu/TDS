"""
Active Learning Evaluator for Regression

Comprehensive evaluation framework for comparing active learning methods,
including metrics computation, statistical analysis, and visualization for regression tasks.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import logging

logger = logging.getLogger('active_learning')

class ALEvaluator:
    """
    Comprehensive evaluator for active learning methods comparison in regression.

    Provides statistical analysis, visualization, and reporting capabilities
    for comparing different active learning strategies on regression tasks.
    """

    def __init__(self, results: Dict[str, Dict[str, Any]], config: Dict[str, Any]):
        """
        Initialize evaluator with results and configuration.

        Args:
            results: Dictionary mapping method names to their evaluation results
            config: Configuration dictionary with experimental parameters
        """
        self.results = results
        self.config = config
        self.comparison_df = None
        self.summary_stats = None

        # Filter out failed methods
        self.valid_results = {k: v for k, v in results.items() if v is not None}

        logger.info(f"Initialized evaluator with {len(self.valid_results)} valid methods")

    def generate_comparison_table(self) -> pd.DataFrame:
        """Generate comprehensive comparison table of all methods."""
        comparison_data = []

        for method_name, method_results in self.valid_results.items():
            row = {
                'method': method_name,
                'final_rmse': method_results.get('final_rmse', np.inf),
                'final_mae': method_results.get('final_mae', np.inf),
                'final_r2': method_results.get('final_r2', -np.inf),
                'final_rmse_test': method_results.get('final_rmse_test', np.inf),
                'final_mae_test': method_results.get('final_mae_test', np.inf),
                'final_r2_test': method_results.get('final_r2_test', -np.inf),
                'final_aulc': method_results.get('final_aulc', np.inf),
                'total_labeled': method_results.get('total_labeled', 0),
                'avg_training_time': method_results.get('avg_training_time', 0),
                'avg_selection_time': method_results.get('avg_selection_time', 0),
                'sample_efficiency_rmse': self._calculate_sample_efficiency(method_results, 'rmse'),
                'sample_efficiency_r2': self._calculate_sample_efficiency(method_results, 'r2'),
                'rmse_improvement': self._calculate_improvement(method_results, 'rmse_scores'),
                'r2_improvement': self._calculate_improvement(method_results, 'r2_scores')
            }
            comparison_data.append(row)

        self.comparison_df = pd.DataFrame(comparison_data)
        # Sort by R² (higher is better) then by RMSE (lower is better)
        self.comparison_df = self.comparison_df.sort_values(['final_r2', 'final_rmse'], ascending=[False, True])

        return self.comparison_df

    def compute_summary_statistics(self) -> Dict[str, Any]:
        """Compute comprehensive summary statistics."""
        if self.comparison_df is None:
            self.generate_comparison_table()

        stats_dict = {
            'n_methods': len(self.valid_results),
            'best_method': self.comparison_df.iloc[0]['method'],
            'best_aulc': self.comparison_df['final_aulc'].min(),
            'best_rmse': self.comparison_df['final_rmse'].min(),
            'best_mae': self.comparison_df['final_mae'].min(),
            'best_r2': self.comparison_df['final_r2'].max(),
            'worst_rmse': self.comparison_df['final_rmse'].max(),
            'worst_r2': self.comparison_df['final_r2'].min(),
            'rmse_range': self.comparison_df['final_rmse'].max() - self.comparison_df['final_rmse'].min(),
            'r2_range': self.comparison_df['final_r2'].max() - self.comparison_df['final_r2'].min(),
            'mean_rmse': self.comparison_df['final_rmse'].mean(),
            'mean_r2': self.comparison_df['final_r2'].mean(),
            'std_rmse': self.comparison_df['final_rmse'].std(),
            'std_r2': self.comparison_df['final_r2'].std(),
            'mean_training_time': self.comparison_df['avg_training_time'].mean(),
            'total_experiments': len(self.valid_results),
            'random_baseline': self._get_random_baseline()
        }

        # Statistical significance tests
        stats_dict.update(self._compute_statistical_tests())

        self.summary_stats = stats_dict
        return stats_dict

    def plot_learning_curves(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot learning curves for all methods."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Active Learning Methods Comparison - Regression', fontsize=16, fontweight='bold')

        # Plot 1: RMSE curves
        ax1 = axes[0, 0]
        for method_name, method_results in self.valid_results.items():
            if 'rmse_scores' in method_results and 'n_labeled' in method_results:
                ax1.plot(method_results['n_labeled'], method_results['rmse_scores'],
                        marker='o', label=method_name, linewidth=2, markersize=4)

        ax1.set_xlabel('Number of Labeled Samples')
        ax1.set_ylabel('RMSE')
        ax1.set_title('Learning Curves - RMSE (Lower is Better)')
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)

        # Plot 2: R² curves
        ax2 = axes[0, 1]
        for method_name, method_results in self.valid_results.items():
            if 'r2_scores' in method_results and 'n_labeled' in method_results:
                ax2.plot(method_results['n_labeled'], method_results['r2_scores'],
                        marker='s', label=method_name, linewidth=2, markersize=4)

        ax2.set_xlabel('Number of Labeled Samples')
        ax2.set_ylabel('R² Score')
        ax2.set_title('Learning Curves - R² (Higher is Better)')
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Sample efficiency comparison (RMSE-based)
        ax3 = axes[1, 0]
        if self.comparison_df is not None:
            methods = self.comparison_df['method']
            efficiencies = self.comparison_df['sample_efficiency_rmse']
            colors = plt.cm.viridis(np.linspace(0, 1, len(methods)))
            bars = ax3.bar(range(len(methods)), efficiencies, color=colors, alpha=0.7)

            ax3.set_xlabel('Methods')
            ax3.set_ylabel('Sample Efficiency (1/RMSE per Sample)')
            ax3.set_title('Sample Efficiency Comparison')
            ax3.set_xticks(range(len(methods)))
            ax3.set_xticklabels(methods, rotation=45, ha='right')

            for bar, eff in zip(bars, efficiencies):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'{eff:.4f}', ha='center', va='bottom', fontsize=8)

        # Plot 4: Training time comparison
        ax4 = axes[1, 1]
        if self.comparison_df is not None:
            methods = self.comparison_df['method']
            times = self.comparison_df['avg_training_time']
            bars = ax4.bar(range(len(methods)), times, color='lightcoral', alpha=0.7)

            ax4.set_xlabel('Methods')
            ax4.set_ylabel('Average Training Time (s)')
            ax4.set_title('Training Time Comparison')
            ax4.set_xticks(range(len(methods)))
            ax4.set_xticklabels(methods, rotation=45, ha='right')

            for bar, time in zip(bars, times):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'{time:.2f}', ha='center', va='bottom', fontsize=8)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Learning curves saved to: {save_path}")

        return fig

    def generate_detailed_report(self) -> str:
        """Generate detailed text report of the evaluation."""
        if self.comparison_df is None:
            self.generate_comparison_table()

        if self.summary_stats is None:
            self.compute_summary_statistics()

        report = []
        report.append("=" * 80)
        report.append("ACTIVE LEARNING METHODS COMPARISON REPORT - REGRESSION")
        report.append("=" * 80)
        report.append("")

        # Executive summary
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 40)
        report.append(f"• Total methods evaluated: {self.summary_stats['n_methods']}")
        report.append(f"• Best performing method: {self.summary_stats['best_method']}")
        report.append(f"• Best RMSE achieved: {self.summary_stats['best_rmse']:.4f}")
        report.append(f"• Best R² achieved: {self.summary_stats['best_r2']:.4f}")
        report.append(f"• RMSE performance range: {self.summary_stats['rmse_range']:.4f}")
        report.append(f"• R² performance range: {self.summary_stats['r2_range']:.4f}")
        report.append("")

        # Detailed rankings
        report.append("DETAILED PERFORMANCE RANKINGS")
        report.append("-" * 40)
        for idx, (_, row) in enumerate(self.comparison_df.iterrows(), 1):
            report.append(f"{idx:2d}. {row['method']:20s} - "
                         f"RMSE: {row['final_rmse']:.4f}, "
                         f"MAE: {row['final_mae']:.4f}, "
                         f"R²: {row['final_r2']:.4f}")
        report.append("")

        # Statistical analysis
        if 'statistical_tests' in self.summary_stats:
            report.append("STATISTICAL SIGNIFICANCE ANALYSIS")
            report.append("-" * 40)
            for test_name, test_result in self.summary_stats['statistical_tests'].items():
                report.append(f"• {test_name}: {test_result}")
            report.append("")

        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 40)
        best_method = self.summary_stats['best_method']
        random_rmse = self.summary_stats.get('random_baseline', {}).get('rmse', np.inf)
        random_r2 = self.summary_stats.get('random_baseline', {}).get('r2', 0)
        best_rmse = self.summary_stats['best_rmse']
        best_r2 = self.summary_stats['best_r2']

        rmse_improvement = (random_rmse - best_rmse) / random_rmse * 100 if random_rmse > 0 else 0
        r2_improvement = (best_r2 - random_r2) * 100

        report.append(f"• Primary recommendation: Use {best_method}")
        report.append(f"• RMSE improvement over random: {rmse_improvement:.1f}%")
        report.append(f"• R² improvement over random: +{r2_improvement:.3f}")

        return "\n".join(report)

    def _calculate_sample_efficiency(self, method_results: Dict[str, Any], metric: str) -> float:
        """Calculate sample efficiency as performance per labeled sample."""
        total_labeled = method_results.get('total_labeled', 1)

        if metric == 'rmse':
            final_rmse = method_results.get('final_rmse', np.inf)
            # Efficiency = 1/RMSE per sample (higher is better)
            return (1 / final_rmse) / total_labeled if final_rmse > 0 and total_labeled > 0 else 0
        elif metric == 'r2':
            final_r2 = method_results.get('final_r2', 0)
            # Efficiency = R² per sample (higher is better)
            return final_r2 / total_labeled if total_labeled > 0 else 0

        return 0

    def _calculate_improvement(self, method_results: Dict[str, Any], metric: str) -> float:
        """Calculate improvement from first to last iteration."""
        values = method_results.get(metric, [])
        if len(values) < 2:
            return 0

        if 'rmse' in metric:
            # For RMSE, improvement is reduction (negative change is good)
            return values[0] - values[-1]
        else:
            # For R², improvement is increase (positive change is good)
            return values[-1] - values[0]

    def _get_random_baseline(self) -> Dict[str, float]:
        """Get random sampling baseline performance."""
        if 'random' in self.valid_results:
            return {
                'rmse': self.valid_results['random'].get('final_rmse', np.inf),
                'mae': self.valid_results['random'].get('final_mae', np.inf),
                'r2': self.valid_results['random'].get('final_r2', 0)
            }
        return {'rmse': np.inf, 'mae': np.inf, 'r2': 0}

    def _compute_statistical_tests(self) -> Dict[str, Any]:
        """Compute statistical significance tests."""
        tests = {}

        if len(self.valid_results) < 2:
            return {'statistical_tests': tests}

        # Get RMSE values for each method
        rmse_data = {}
        r2_data = {}

        for method, results in self.valid_results.items():
            if 'rmse_scores' in results:
                rmse_data[method] = results['rmse_scores']
            if 'r2_scores' in results:
                r2_data[method] = results['r2_scores']

            # Perform pairwise t-tests between top methods
            if len(rmse_data) >= 2:
                methods = list(rmse_data.keys())
                method1, method2 = methods[0], methods[1]

                rmse1, rmse2 = rmse_data[method1], rmse_data[method2]
                if len(rmse1) == len(rmse2) and len(rmse1) > 1:
                    t_stat, p_value = stats.ttest_rel(rmse1, rmse2)
                    tests[f'{method1}_vs_{method2}_rmse'] = f"t={t_stat:.3f}, p={p_value:.3f}"

                if method1 in r2_data and method2 in r2_data:
                    r2_1, r2_2 = r2_data[method1], r2_data[method2]
                    if len(r2_1) == len(r2_2) and len(r2_1) > 1:
                        t_stat, p_value = stats.ttest_rel(r2_1, r2_2)
                        tests[f'{method1}_vs_{method2}_r2'] = f"t={t_stat:.3f}, p={p_value:.3f}"

        return {'statistical_tests': tests}

    def export_results(self, output_dir: str) -> Dict[str, str]:
        """Export all results to files."""
        import os
        os.makedirs(output_dir, exist_ok=True)

        exported_files = {}

        # Export comparison table
        if self.comparison_df is not None:
            csv_path = os.path.join(output_dir, 'regression_comparison_results.csv')
            self.comparison_df.to_csv(csv_path, index=False)
            exported_files['comparison_table'] = csv_path

        # Export summary statistics
        if self.summary_stats is not None:
            stats_path = os.path.join(output_dir, 'regression_summary_statistics.json')
            import json
            with open(stats_path, 'w') as f:
                json.dump(self.summary_stats, f, indent=2, default=str)
            exported_files['summary_stats'] = stats_path

        # Export detailed report
        report_path = os.path.join(output_dir, 'regression_detailed_report.txt')
        with open(report_path, 'w') as f:
            f.write(self.generate_detailed_report())
        exported_files['detailed_report'] = report_path

        # Export learning curves
        curves_path = os.path.join(output_dir, 'regression_learning_curves.png')
        fig = self.plot_learning_curves(save_path=curves_path)
        plt.close(fig)
        exported_files['learning_curves'] = curves_path

        return exported_files
