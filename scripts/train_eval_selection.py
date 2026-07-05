"""Small loader-selection helpers for training scripts.

Kept torch-free so the behavior can be unit-tested without importing the full
training stack.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple


def d1_effective_val_ratio(args: Any) -> float:
    """Disable D1 validation split when --eval-on-train is requested."""

    if bool(getattr(args, "eval_on_train", False)):
        return 0.0
    return float(getattr(args, "val_ratio", 0.0))


def select_d1_eval_loaders(
    train_loader: Any,
    val_loader: Optional[Any],
    args: Any,
) -> Tuple[Optional[Any], Any]:
    """Return (full_eval_loader, selected_distribution_loader) for D1.

    When --eval-on-train is enabled, evaluate on the full training loader even
    if a validation split exists. This is useful for calibration runs where the
    validation slice is tiny and not diagnostic for selected_tau.
    """

    if bool(getattr(args, "eval_on_train", False)):
        return train_loader, train_loader
    return None, val_loader or train_loader
