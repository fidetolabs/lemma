"""Reproduce the confidence interval shown in the bootstrap math reel."""
from lemma.bootstrap import bootstrap_ci

values = [24, 37, 41, 32, 58, 44, 67, 49, 54, 39, 65, 51, 72, 47, 60, 56]

if __name__ == "__main__":
    result = bootstrap_ci(values, seed=42)
    print(f'Mean: {result["estimate"]:.2f}')
    print(f'95% percentile CI: [{result["lower"]:.2f}, {result["upper"]:.2f}]')
    print(f'Bootstrap standard error: {result["standard_error"]:.2f}')
