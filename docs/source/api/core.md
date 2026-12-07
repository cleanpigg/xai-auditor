# Core Data, Ingestion, and Exceptions

## Batch Container & Ingestion

```{eval-rst}
.. autoclass:: xai_auditor.ExplanationBatch
   :members:
   :undoc-members:

.. autofunction:: xai_auditor.from_shap

.. autofunction:: xai_auditor.from_lime
```

## Validation Helpers

```{eval-rst}
.. autofunction:: xai_auditor.core.validation.validate_2d_array

.. autofunction:: xai_auditor.core.validation.validate_feature_names

.. autofunction:: xai_auditor.core.validation.validate_evaluated_mask
```

## Exceptions

```{eval-rst}
.. autoexception:: xai_auditor.XAIAuditorError

.. autoexception:: xai_auditor.ValidationError

.. autoexception:: xai_auditor.ShapeMismatchError

.. autoexception:: xai_auditor.NumericalIntegrityError

.. autoexception:: xai_auditor.ConfigurationError

.. autoexception:: xai_auditor.AuditExecutionError
```
