# Quick test script - runs just scenario A with 10 iterations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Override N_ITERATIONS before importing
import monte_carlo_simulation as mc
mc.N_ITERATIONS = 10

# Run just scenario A
print("Running quick test: Scenario A, 10 iterations")
summary, all_results = mc.run_monte_carlo(scenario='A', n_iterations=10, N=600, T=12)

# Print summary
print(f"\nTrue ATT: {summary['tau_true']:.4f}")
for method in ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']:
    if method in summary:
        m = summary[method]
        print(f"{method:20s}: Bias={m['bias']:.4f}, RMSE={m['rmse']:.4f}, Coverage={m['coverage']:.3f}")

print("\nTest completed successfully!")
