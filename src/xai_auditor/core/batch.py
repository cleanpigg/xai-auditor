"""Immutable batch container for post-hoc feature attribution explanations."""

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from xai_auditor.core.exceptions import ValidationError
from xai_auditor.core.validation import (
    validate_2d_array,
    validate_evaluated_mask,
    validate_feature_names,
)


class ExplanationBatch:
    """
    Immutable container representing a batch of post-hoc feature attributions.

    Attributes
    ----------
    values : np.ndarray
        Read-only 2D float64 attribution matrix of shape (n_instances, n_features).
    feature_names : Tuple[str, ...]
        Explicit canonical feature names corresponding to columns of values.
    explainer_name : str
        Identifier of the generating explainer (e.g. 'shap', 'lime', 'custom').
    target_class : Optional[int]
        Class index for multiclass models, or None for regression/binary positive class.
    evaluated_mask : Optional[np.ndarray]
        Read-only 2D boolean mask of shape (n_instances, n_features) indicating
        which features were intentionally evaluated (critical for sparse explainers such as LIME).
        Features with mask=False are intentionally unevaluated, not zero-attribution.
    metadata : Dict[str, Any]
        Optional contextual metadata dictionary.
    """

    __slots__ = (
        "_values",
        "_feature_names",
        "_explainer_name",
        "_target_class",
        "_evaluated_mask",
        "_metadata",
    )

    def __init__(
        self,
        values: Any,
        feature_names: Optional[Sequence[str]] = None,
        explainer_name: str = "custom",
        target_class: Optional[int] = None,
        evaluated_mask: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Validate values to 2D float64 array
        val_arr = validate_2d_array(values, name="values", allow_nan=True, allow_inf=True)

        # Validate feature names against feature dimension
        validated_names = validate_feature_names(feature_names, val_arr.shape[1])

        # Validate evaluated mask against attribution shape
        validated_mask = validate_evaluated_mask(evaluated_mask, val_arr.shape)

        # Make arrays immutable to prevent accidental in-place mutations
        val_arr_copy = val_arr.copy()
        val_arr_copy.flags.writeable = False

        if validated_mask is not None:
            mask_copy = validated_mask.copy()
            mask_copy.flags.writeable = False
        else:
            mask_copy = None

        # Validate target_class
        if target_class is not None:
            if isinstance(target_class, (bool, np.bool_)):
                raise ValidationError(
                    f"target_class must be a non-negative integer or None, got {type(target_class).__name__}."
                )
            if not isinstance(target_class, (int, np.integer)):
                raise TypeError(f"target_class must be an integer, got {type(target_class).__name__}.")
            if int(target_class) < 0:
                raise ValidationError(
                    f"target_class must be a non-negative integer (>= 0), got {int(target_class)}."
                )

        object.__setattr__(self, "_values", val_arr_copy)
        object.__setattr__(self, "_feature_names", validated_names)
        object.__setattr__(self, "_explainer_name", str(explainer_name))
        object.__setattr__(self, "_target_class", int(target_class) if target_class is not None else None)
        object.__setattr__(self, "_evaluated_mask", mask_copy)
        object.__setattr__(self, "_metadata", dict(metadata) if metadata is not None else {})

    @property
    def values(self) -> np.ndarray:
        """Return the read-only attribution matrix."""
        return self._values

    @property
    def feature_names(self) -> Tuple[str, ...]:
        """Return the immutable tuple of feature names."""
        return self._feature_names

    @property
    def explainer_name(self) -> str:
        """Return the explainer identifier string."""
        return self._explainer_name

    @property
    def target_class(self) -> Optional[int]:
        """Return target class index if set."""
        return self._target_class

    @property
    def evaluated_mask(self) -> Optional[np.ndarray]:
        """Return the read-only boolean evaluated mask if set."""
        return self._evaluated_mask

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return a copy of the metadata dictionary."""
        return dict(self._metadata)

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (n_instances, n_features)."""
        return self._values.shape

    @property
    def n_instances(self) -> int:
        """Return count of evaluated instances."""
        return self._values.shape[0]

    @property
    def n_features(self) -> int:
        """Return count of evaluated features."""
        return self._values.shape[1]

    @property
    def is_sparse(self) -> bool:
        """True if an evaluated_mask exists with at least one unevaluated feature."""
        if self._evaluated_mask is None:
            return False
        return not bool(np.all(self._evaluated_mask))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{self.__class__.__name__} is immutable; modifying '{name}' is not allowed.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{self.__class__.__name__} is immutable; deleting '{name}' is not allowed.")

    def __repr__(self) -> str:
        cls_name = self.__class__.__name__
        n_inst, n_feat = self.shape
        sparse_str = f", sparse=True" if self.is_sparse else ""
        class_str = f", target_class={self._target_class}" if self._target_class is not None else ""
        return (
            f"{cls_name}(n_instances={n_inst}, n_features={n_feat}, "
            f"explainer='{self._explainer_name}'{class_str}{sparse_str})"
        )
