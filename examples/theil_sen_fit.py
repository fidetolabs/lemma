"""Compare two linear fits when a synthetic observation is far away."""
import numpy as np

from lemma.regression import theil_sen_fit

# Paired synthetic returns, in percentage points.
x = np.array([-2.4, -2, -1.5, -1.2, -.9, -.5, -.2, .1, .4, .7,
              1.1, 1.4, 1.8, 2.1, 2.4])
y = np.array([-2.642, -2.44, -1.53, -1.526, -.922, -.65, -.116, .078,
              .642, .726, 1.518, 1.542, 2.284, 2.448, 2.962])

if __name__ == "__main__":
    for name, xs, ys in (
        ("baseline", x, y),
        ("with one extreme point", np.r_[x, 5], np.r_[y, -8]),
    ):
        print(name)
        print("Least-squares slope:", np.polyfit(xs, ys, 1)[0])
        print("Theil–Sen:", theil_sen_fit(xs, ys))
