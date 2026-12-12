"""Principal component analysis for sample-by-feature matrices."""
import numpy as np

MAX_SAMPLES = 1024
MAX_FEATURES = 64


def pca_project(
    samples: list[list[float]],
    n_components: int,
    standardize: bool = False,
) -> dict:
    """Fit a centered PCA via SVD and project the supplied samples."""
    try:
        x = np.asarray(samples, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("samples must be a rectangular numeric matrix") from exc
    if x.ndim != 2 or not 2 <= x.shape[0] <= MAX_SAMPLES or not 1 <= x.shape[1] <= MAX_FEATURES:
        raise ValueError(f"samples must have 2–{MAX_SAMPLES} rows and 1–{MAX_FEATURES} features")
    if not np.isfinite(x).all():
        raise ValueError("samples must contain only finite values")
    n, d = x.shape
    maximum = min(n-1, d)
    if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or not 1 <= n_components <= maximum:
        raise ValueError(f"n_components must be an integer between 1 and {maximum}")

    constants = np.all(x == x[0], axis=0)
    if constants.all():
        raise ValueError("samples have zero total variance")
    scales = np.ones(d)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # Sum after dividing by n to avoid overflowing when the mean is finite.
        means = np.sum(x / n, axis=0)
        means[constants] = x[0, constants]
        centered = x - means
        if not np.isfinite(centered).all():
            raise ValueError("centering exceeds numerical limits")
        if standardize:
            variable = ~constants
            selected = centered[:, variable]
            peak = np.max(np.abs(selected), axis=0)
            if np.any(peak == 0):
                raise ValueError("feature scale is below floating-point resolution")
            # ddof=1, without squaring very large or very small input values.
            scales[variable] = peak * np.sqrt(np.sum((selected / peak)**2, axis=0) / (n-1))
            if not np.isfinite(scales).all() or np.any(scales == 0):
                raise ValueError("feature scales exceed numerical limits")
        working = centered / scales
        if not np.isfinite(working).all():
            raise ValueError("standardized values exceed numerical limits")
        try:
            _, singular_values, vt = np.linalg.svd(working, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise ValueError("PCA singular value decomposition did not converge") from exc
        if not np.isfinite(singular_values).all() or singular_values[0] <= 0:
            raise ValueError("PCA has zero variance or exceeds numerical limits")

        components = vt[:n_components].copy()
        # Resolve sign ambiguity, but do not assign meaning to degenerate axes.
        anchors = np.argmax(np.abs(components), axis=1)
        signs = np.where(components[np.arange(n_components), anchors] < 0, -1., 1.)
        components *= signs[:, None]
        scores = working @ components.T

        variance = (singular_values[:n_components] / np.sqrt(n-1))**2
        relative = (singular_values / singular_values[0])**2
        ratios = relative[:n_components] / relative.sum()
        if not np.isfinite(scores).all() or not np.isfinite(variance).all() or variance[0] <= 0:
            raise ValueError("PCA scores or explained variance exceed numerical limits")

    return {
        "scores": scores.tolist(),
        "components": components.tolist(),
        "explained_variance": variance.tolist(),
        "explained_variance_ratio": ratios.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
        "sample_count": n,
        "feature_count": d,
        "standardized": standardize,
        "method": "pca_project",
    }
