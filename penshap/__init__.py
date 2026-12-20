"""PenSHAP. A stroke-set classifier with analytic Shapley values."""

LABELS = (
    "airplane",
    "apple",
    "banana",
    "bicycle",
    "bird",
    "butterfly",
    "cactus",
    "camera",
    "car",
    "cat",
    "chair",
    "clock",
    "cloud",
    "crown",
    "dog",
    "eye",
    "fish",
    "flower",
    "guitar",
    "hat",
    "house",
    "ice cream",
    "key",
    "light bulb",
    "moon",
    "mushroom",
    "pizza",
    "sailboat",
    "star",
    "sun",
    "tree",
    "umbrella",
)
POINTS = 24


def explain(paths, favor=None, against=None, *, model="base", intervention="original"):
    """Classify a list of strokes and report each stroke's share of the margin.

    Every stroke contains one or more (x, y) points. The optional intervention
    changes pen segmentation or direction before computing the drawing frame.
    """
    from .runtime import DEFAULT, Runtime

    if model not in ("base", "adapted"):
        raise ValueError("expected base or adapted")
    if intervention != "original":
        from .features import canonical_paths
        from .stability import transform

        paths = transform(canonical_paths(paths), intervention)
    root = DEFAULT if model == "base" else DEFAULT / "adapted"
    return Runtime.load(root).inspect(paths, favor=favor, against=against)
