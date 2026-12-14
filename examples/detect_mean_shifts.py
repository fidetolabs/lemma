"""Find a change in the mean absolute move of simulated daily returns."""
import numpy as np

from lemma.change_points import detect_mean_shifts

magnitudes = np.array([
    0.6, 0.9, 0.7, 1.1, 0.8, 1.0, 0.7, 0.9, 0.6, 1.2, 0.8, 0.7,
    2.9, 3.5, 2.7, 4.1, 3.3, 2.5, 3.7, 3.0, 3.8, 2.8, 3.2, 3.6,
])
returns = magnitudes * np.where(np.arange(magnitudes.size) % 2 == 0, 1., -1.)

if __name__ == "__main__":
    print(detect_mean_shifts(np.abs(returns).tolist(), penalty=4, min_segment_length=5))
