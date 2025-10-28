"""
Active Learning Evaluator

Comprehensive evaluation framework for comparing active learning methods,
including metrics computation, statistical analysis, and visualization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import logging

logger = logging.getLogger(__name__)

class ALEvaluator:
    """
    Comprehensive evaluator for active learning methods comparison.
    
    Provides statistical analysis, visualization, and reporting capabilities
    for comparing different active learning strategies.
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
                'final_accuracy': method_results.get('final_accuracy', 0),
                'final_auc': method_results.get('final_auc', 0),
                'final_log_loss': method_results.get('final_log_loss', np.inf),
                'final_brier': method_results.get('final_brier', np.inf),
                'final_aulc': method_results.get('final_aulc', np.inf),
                'total_labeled': method_results.get('total_labeled', 0),
                'avg_training_time': method_results.get('avg_training_time', 0),
                'avg_selection_time': method_results.get('avg_selection_time', 0),
                'sample_efficiency': self._calculate_sample_efficiency(method_results),
                'auc_improvement': self._calculate_improvement(method_results, 'aucs'),
                'accuracy_improvement': self._calculate_improvement(method_results, 'accuracies')
            }
            comparison_data.append(row)
        
        self.comparison_df = pd.DataFrame(comparison_data)
        self.comparison_df = self.comparison_df.sort_values('final_accuracy', ascending=False)
        
        return self.comparison_df
    
    def compute_summary_statistics(self) -> Dict[str, Any]:
        """Compute comprehensive summary statistics."""
        if self.comparison_df is None:
            self.generate_comparison_table()
        
        stats_dict = {
            'n_methods': len(self.valid_results),
            'best_method': self.comparison_df.iloc[0]['method'],
            'best_accuracy': self.comparison_df.iloc[0]['final_accuracy'],
            'best_auc': self.comparison_df['final_auc'].max(),
            'worst_accuracy': self.comparison_df['final_accuracy'].min(),
            'accuracy_range': self.comparison_df['final_accuracy'].max() - self.comparison_df['final_accuracy'].min(),
            'mean_accuracy': self.comparison_df['final_accuracy'].mean(),
            'std_accuracy': self.comparison_df['final_accuracy'].std(),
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
        fig.suptitle('Active Learning Methods Comparison', fontsize=16, fontweight='bold')

        # Plot 1: Accuracy curves
        ax1 = axes[0, 0]
        for method_name, method_results in self.valid_results.items():
            if 'accuracies' in method_results and 'n_labeled' in method_results:
                ax1.plot(method_results['n_labeled'], method_results['accuracies'], 
                        marker='o', label=method_name, linewidth=2, markersize=4)
        ax1.set_xlabel('Number of Labeled Samples')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Learning Curves - Accuracy')
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)

        # Plot 2: AUC curves
        ax2 = axes[0, 1]
        for method_name, method_results in self.valid_results.items():
            if 'aucs' in method_results and 'n_labeled' in method_results:
                ax2.plot(method_results['n_labeled'], method_results['aucs'],
                        marker='s', label=method_name, linewidth=2, markersize=4)
        ax2.set_xlabel('Number of Labeled Samples')
        ax2.set_ylabel('AUC')
        ax2.set_title('Learning Curves - AUC')
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Sample efficiency comparison
        ax3 = axes[1, 0]
        for method_name, method_results in self.valid_results.items():
            if 'brier_losses' in method_results and 'n_labeled' in method_results:
                ax3.plot(method_results['n_labeled'], method_results['brier_losses'],
                        marker='s', label=method_name, linewidth=2, markersize=4)
        ax3.set_xlabel('Number of Labeled Samples')
        ax3.set_ylabel('Brier')
        ax3.set_title('Learning Curves - Brier Loss')
        ax3.legend(loc='best', fontsize=9)
        ax3.grid(True, alpha=0.3)

        # if self.comparison_df is not None:
        #     methods = self.comparison_df['method']
        #     efficiencies = self.comparison_df['sample_efficiency']
        #     colors = plt.cm.viridis(np.linspace(0, 1, len(methods)))
        #     bars = ax3.bar(range(len(methods)), efficiencies, color=colors, alpha=0.7)
        #     ax3.set_xlabel('Methods')
        #     ax3.set_ylabel('Sample Efficiency')
        #     ax3.set_title('Sample Efficiency Comparison')
        #     ax3.set_xticks(range(len(methods)))
        #     ax3.set_xticklabels(methods, rotation=45, ha='right')
        #     for bar, eff in zip(bars, efficiencies):
        #         height = bar.get_height()
        #         ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
        #                 f'{eff:.3f}', ha='center', va='bottom', fontsize=8)

        # Plot 4: Training time comparison
        ax4 = axes[1, 1]
        for method_name, method_results in self.valid_results.items():
            if 'log_losses' in method_results and 'n_labeled' in method_results:
                ax4.plot(method_results['n_labeled'], method_results['log_losses'],
                        marker='s', label=method_name, linewidth=2, markersize=4)
        ax4.set_xlabel('Number of Labeled Samples')
        ax4.set_ylabel('Log Loss')
        ax4.set_title('Learning Curves - Log Loss')
        ax4.legend(loc='best', fontsize=9)
        ax4.grid(True, alpha=0.3)

        # if self.comparison_df is not None:
        #     methods = self.comparison_df['method']
        #     times = self.comparison_df['avg_training_time']
        #     bars = ax4.bar(range(len(methods)), times, color='lightcoral', alpha=0.7)
        #     ax4.set_xlabel('Methods')
        #     ax4.set_ylabel('Average Training Time (s)')
        #     ax4.set_title('Training Time Comparison')
        #     ax4.set_xticks(range(len(methods)))
        #     ax4.set_xticklabels(methods, rotation=45, ha='right')
        #     for bar, time in zip(bars, times):
        #         height = bar.get_height()
        #         ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
        #                 f'{time:.2f}', ha='center', va='bottom', fontsize=8)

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
        report.append("ACTIVE LEARNING METHODS COMPARISON REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Executive summary
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 40)
        report.append(f"• Total methods evaluated: {self.summary_stats['n_methods']}")
        report.append(f"• Best performing method: {self.summary_stats['best_method']}")
        report.append(f"• Best accuracy achieved: {self.summary_stats['best_accuracy']:.4f}")
        report.append(f"• Performance range: {self.summary_stats['accuracy_range']:.4f}")
        report.append("")
        
        # Detailed rankings
        report.append("DETAILED PERFORMANCE RANKINGS")
        report.append("-" * 40)
        for idx, (_, row) in enumerate(self.comparison_df.iterrows(), 1):
            report.append(f"{idx:2d}. {row['method']:20s} - "
                         f"Acc: {row['final_accuracy']:.4f}, "
                         f"AUC: {row['final_auc']:.4f}, "
                         f"Efficiency: {row['sample_efficiency']:.4f}")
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
        random_acc = self.summary_stats.get('random_baseline', 0)
        best_acc = self.summary_stats['best_accuracy']
        improvement = best_acc - random_acc
        
        report.append(f"• Primary recommendation: Use {best_method}")
        report.append(f"• Performance improvement over random: {improvement:.4f}")
        report.append(f"• Expected accuracy gain: {improvement/random_acc*100:.1f}%")
        
        return "\n".join(report)
    
    def _calculate_sample_efficiency(self, method_results: Dict[str, Any]) -> float:
        """Calculate sample efficiency as final accuracy / total labeled samples."""
        final_acc = method_results.get('final_accuracy', 0)
        total_labeled = method_results.get('total_labeled', 1)
        return final_acc / total_labeled if total_labeled > 0 else 0
    
    def _calculate_improvement(self, method_results: Dict[str, Any], metric: str) -> float:
        """Calculate improvement from first to last iteration."""
        values = method_results.get(metric, [])
        if len(values) < 2:
            return 0
        return values[-1] - values[0]
    
    def _get_random_baseline(self) -> float:
        """Get random sampling baseline performance."""
        if 'random' in self.valid_results:
            return self.valid_results['random'].get('final_accuracy', 0)
        return 0
    
    def _compute_statistical_tests(self) -> Dict[str, Any]:
        """Compute statistical significance tests."""
        tests = {}
        
        if len(self.valid_results) < 2:
            return {'statistical_tests': tests}
        
        # Get accuracy values for each method
        accuracy_data = {}
        for method, results in self.valid_results.items():
            if 'accuracies' in results:
                accuracy_data[method] = results['accuracies']
        
        if len(accuracy_data) >= 2:
            # Perform pairwise t-tests between top methods
            methods = list(accuracy_data.keys())
            if len(methods) >= 2:
                method1, method2 = methods[0], methods[1]
                acc1, acc2 = accuracy_data[method1], accuracy_data[method2]
                
                if len(acc1) == len(acc2) and len(acc1) > 1:
                    t_stat, p_value = stats.ttest_rel(acc1, acc2)
                    tests[f'{method1}_vs_{method2}'] = f"t={t_stat:.3f}, p={p_value:.3f}"
        
        return {'statistical_tests': tests}
    
    def export_results(self, output_dir: str) -> Dict[str, str]:
        """Export all results to files."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        exported_files = {}
        
        # Export comparison table
        if self.comparison_df is not None:
            csv_path = os.path.join(output_dir, 'comparison_results.csv')
            self.comparison_df.to_csv(csv_path, index=False)
            exported_files['comparison_table'] = csv_path
        
        # Export summary statistics
        if self.summary_stats is not None:
            stats_path = os.path.join(output_dir, 'summary_statistics.json')
            import json
            with open(stats_path, 'w') as f:
                json.dump(self.summary_stats, f, indent=2, default=str)
            exported_files['summary_stats'] = stats_path
        
        # Export detailed report
        report_path = os.path.join(output_dir, 'detailed_report.txt')
        with open(report_path, 'w') as f:
            f.write(self.generate_detailed_report())
        exported_files['detailed_report'] = report_path
        
        # Export learning curves
        curves_path = os.path.join(output_dir, 'learning_curves.png')
        fig = self.plot_learning_curves(save_path=curves_path)
        plt.close(fig)
        exported_files['learning_curves'] = curves_path
        
        return exported_files
