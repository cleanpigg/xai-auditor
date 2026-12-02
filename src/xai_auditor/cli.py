"""
Simple file-based Command-Line Interface (CLI) for xai-auditor v1.0.0.

Supports only static attribution audits (`coverage`, `consistency`, `drift`)
operating on saved `.csv`, `.npy`, and `.npz` files without loading pickled
models or arbitrary Python callables. Interactive audits (`fidelity`,
`stability`, `manipulation`) require live model/explainer objects via the
Python `Auditor` API.
"""

import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from xai_auditor.__version__ import __version__
from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import XAIAuditorError
from xai_auditor.orchestrator import Auditor

_SUPPORTED_CLI_AUDITS: Tuple[str, ...] = ("coverage", "consistency", "drift")
_PYTHON_API_ONLY_AUDITS: Tuple[str, ...] = ("fidelity", "stability", "manipulation")
_SUPPORTED_INPUT_EXTENSIONS: Tuple[str, ...] = (".csv", ".npy", ".npz")
_SUPPORTED_OUTPUT_EXTENSIONS: Tuple[str, ...] = (".html", ".htm", ".json")
_ALLOWED_NPZ_KEYS: Set[str] = {
    "values",
    "evaluated_mask",
    "feature_names",
    "explainer_name",
    "target_class",
}


class _CLIInputError(ValueError):
    """Expected CLI argument or input-file validation failure (exit code 2)."""


def _looks_like_numeric_float_token(token: str) -> bool:
    """Return True if a token parses as a non-integer float (e.g. '0.1', '1e-3', 'nan')."""
    stripped = token.strip()
    if not stripped:
        return False
    if stripped.lstrip("+-").isdigit():
        return False
    try:
        float(stripped)
        return True
    except ValueError:
        return False


def _parse_feature_names_arg(raw_names: Optional[str]) -> Optional[Tuple[str, ...]]:
    """Parse optional comma-separated `--feature-names` CLI string."""
    if raw_names is None:
        return None
    parts = [part.strip() for part in raw_names.split(",")]
    if not parts or any(not p for p in parts):
        raise _CLIInputError(
            "--feature-names must be a non-empty comma-separated list of non-empty names."
        )
    return tuple(parts)


def _validate_input_file_path(raw_path: str, label: str) -> Path:
    """Validate that an input file path exists and is a regular file."""
    if not raw_path or not raw_path.strip():
        raise _CLIInputError(f"{label} file path cannot be empty.")
    path = Path(raw_path)
    if not path.exists():
        raise _CLIInputError(f"{label} file not found: '{path}'.")
    if path.is_dir():
        raise _CLIInputError(f"{label} path is a directory, expected a file: '{path}'.")
    return path


def _parse_bool_cell(cell: str, row_idx: int, col_idx: int, path: Path) -> bool:
    """Parse strict boolean/binary CSV mask cell."""
    norm = cell.strip().lower()
    if norm in ("1", "true"):
        return True
    if norm in ("0", "false"):
        return False
    raise _CLIInputError(
        f"Invalid boolean mask value '{cell}' at row {row_idx}, column {col_idx} in '{path}'. "
        "Expected 0/1 or true/false."
    )


def _load_external_mask(
    mask_path: Path,
    expected_shape: Tuple[int, int],
) -> np.ndarray:
    """Load and validate an external 2D boolean evaluated_mask from `.csv` or `.npy`."""
    ext = mask_path.suffix.lower()
    if ext == ".npy":
        try:
            raw_mask = np.load(mask_path, allow_pickle=False)
        except Exception as exc:
            raise _CLIInputError(f"Failed to load mask NPY file '{mask_path}': {exc}") from exc

        if not isinstance(raw_mask, np.ndarray) or raw_mask.ndim != 2:
            ndim = getattr(raw_mask, "ndim", "unknown")
            raise _CLIInputError(
                f"Mask NPY file '{mask_path}' must be a 2D array, got {ndim}D."
            )
        if np.issubdtype(raw_mask.dtype, np.bool_):
            mask_arr = raw_mask.copy()
        elif np.issubdtype(raw_mask.dtype, np.integer):
            if not np.all((raw_mask == 0) | (raw_mask == 1)):
                raise _CLIInputError(
                    f"Integer mask NPY file '{mask_path}' may only contain 0 and 1 values."
                )
            mask_arr = raw_mask.astype(bool)
        else:
            raise _CLIInputError(
                f"Mask NPY file '{mask_path}' must have boolean or 0/1 integer dtype, got '{raw_mask.dtype}'."
            )

    elif ext == ".csv":
        try:
            with mask_path.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
        except (OSError, UnicodeDecodeError) as exc:
            raise _CLIInputError(f"Failed to read mask CSV file '{mask_path}': {exc}") from exc

        if not rows:
            raise _CLIInputError(f"Mask CSV file '{mask_path}' is empty.")

        first_row = rows[0]
        if not first_row:
            raise _CLIInputError(f"Mask CSV file '{mask_path}' contains an empty first row.")

        # Detect optional header row if first row is not strictly 0/1/true/false tokens
        first_is_bool = all(cell.strip().lower() in ("0", "1", "true", "false") for cell in first_row)
        data_rows = rows if first_is_bool else rows[1:]
        row_offset = 1 if first_is_bool else 2

        if not data_rows:
            raise _CLIInputError(f"Mask CSV file '{mask_path}' contains no data rows.")

        n_cols = len(first_row)
        parsed_rows: List[List[bool]] = []
        for idx, row in enumerate(data_rows, start=row_offset):
            if len(row) != n_cols:
                raise _CLIInputError(
                    f"Ragged row {idx} in mask CSV '{mask_path}': expected {n_cols} columns, got {len(row)}."
                )
            parsed_rows.append(
                [_parse_bool_cell(cell, idx, col_i + 1, mask_path) for col_i, cell in enumerate(row)]
            )
        mask_arr = np.asarray(parsed_rows, dtype=bool)
    else:
        raise _CLIInputError(
            f"Unsupported mask file extension '{mask_path.suffix}' for '{mask_path}'. "
            "Supported external mask formats are '.csv' and '.npy'."
        )

    if mask_arr.shape != expected_shape:
        raise _CLIInputError(
            f"External mask shape {mask_arr.shape} from '{mask_path}' does not match "
            f"attribution matrix shape {expected_shape}."
        )
    return mask_arr


def _load_csv_batch_data(path: Path) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Load 2D float64 matrix and header feature names from a CSV file."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
    except (OSError, UnicodeDecodeError) as exc:
        raise _CLIInputError(f"Failed to read CSV file '{path}': {exc}") from exc

    if not rows:
        raise _CLIInputError(f"CSV file '{path}' is empty.")

    header_row = rows[0]
    if not header_row or all(not cell.strip() for cell in header_row):
        raise _CLIInputError(f"CSV file '{path}' is missing a header row of feature names.")

    feature_names = tuple(cell.strip() for cell in header_row)
    if any(not name for name in feature_names):
        raise _CLIInputError(f"CSV file '{path}' contains an empty column name in its header row.")

    if all(_looks_like_numeric_float_token(name) for name in feature_names):
        raise _CLIInputError(
            f"CSV file '{path}' appears to be missing a feature header row "
            "(first row contains purely floating-point numeric values)."
        )

    data_rows = rows[1:]
    if not data_rows:
        raise _CLIInputError(
            f"CSV file '{path}' contains a header row but no attribution data rows."
        )

    n_cols = len(feature_names)
    matrix_rows: List[List[float]] = []
    for row_idx, row in enumerate(data_rows, start=2):
        if len(row) != n_cols:
            raise _CLIInputError(
                f"Ragged CSV row {row_idx} in '{path}': expected {n_cols} columns, got {len(row)}."
            )
        parsed_row: List[float] = []
        for col_idx, cell in enumerate(row):
            stripped = cell.strip()
            if not stripped:
                raise _CLIInputError(
                    f"Empty attribution value at row {row_idx}, column {col_idx + 1} "
                    f"('{feature_names[col_idx]}') in '{path}'."
                )
            try:
                parsed_row.append(float(stripped))
            except ValueError as exc:
                raise _CLIInputError(
                    f"Non-numeric attribution value '{cell}' at row {row_idx}, column {col_idx + 1} "
                    f"('{feature_names[col_idx]}') in '{path}'."
                ) from exc
        matrix_rows.append(parsed_row)

    return np.asarray(matrix_rows, dtype=np.float64), feature_names


def _load_npy_batch_data(path: Path) -> np.ndarray:
    """Load 2D numeric attribution matrix from a `.npy` file with pickle disabled."""
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise _CLIInputError(f"Failed to load NPY file '{path}': {exc}") from exc

    if not isinstance(arr, np.ndarray):
        raise _CLIInputError(f"NPY file '{path}' did not contain a NumPy array.")
    if arr.ndim != 2:
        raise _CLIInputError(
            f"NPY file '{path}' must contain a 2D array (n_instances, n_features), got {arr.ndim}D with shape {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise _CLIInputError(
            f"NPY file '{path}' must have non-empty shape, got {arr.shape}."
        )
    if not np.issubdtype(arr.dtype, np.number):
        raise _CLIInputError(
            f"NPY file '{path}' must have a numeric dtype, got '{arr.dtype}'."
        )
    return np.asarray(arr, dtype=np.float64)


def _extract_npz_scalar_str(arr: np.ndarray, key: str, path: Path) -> str:
    """Extract a scalar string from an NPZ array entry."""
    if arr.ndim > 1 or arr.size != 1:
        raise _CLIInputError(
            f"NPZ field '{key}' in '{path}' must be a scalar string, got shape {arr.shape}."
        )
    raw = arr.item()
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace").strip()
    elif isinstance(raw, str):
        text = raw.strip()
    else:
        raise _CLIInputError(
            f"NPZ field '{key}' in '{path}' must be a string, got '{type(raw).__name__}'."
        )
    if not text:
        raise _CLIInputError(f"NPZ field '{key}' in '{path}' cannot be empty.")
    return text


def _extract_npz_scalar_int(arr: np.ndarray, key: str, path: Path) -> int:
    """Extract a scalar integer from an NPZ array entry."""
    if arr.ndim > 1 or arr.size != 1:
        raise _CLIInputError(
            f"NPZ field '{key}' in '{path}' must be a scalar integer, got shape {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise _CLIInputError(
            f"NPZ field '{key}' in '{path}' must have an integer dtype, got '{arr.dtype}'."
        )
    return int(arr.item())


def _load_npz_batch_data(
    path: Path,
) -> Tuple[np.ndarray, Optional[Tuple[str, ...]], Optional[np.ndarray], Optional[str], Optional[int]]:
    """Load validated attribution data and optional schema fields from `.npz` without pickle."""
    try:
        loaded = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise _CLIInputError(f"Failed to load NPZ archive '{path}': {exc}") from exc

    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise _CLIInputError(
            f"File '{path}' is not a valid NPZ archive (did you save a single NPY array with a .npz extension?)."
        )

    with loaded as archive:
        keys = set(archive.files)
        unknown_keys = sorted(keys - _ALLOWED_NPZ_KEYS)
        if unknown_keys:
            raise _CLIInputError(
                f"NPZ archive '{path}' contains unsupported key(s): {unknown_keys}. "
                f"Allowed schema keys are: {sorted(_ALLOWED_NPZ_KEYS)}."
            )
        if "values" not in keys:
            raise _CLIInputError(
                f"NPZ archive '{path}' is missing required 'values' array. Found keys: {sorted(keys)}."
            )

        raw_values = archive["values"]
        if not isinstance(raw_values, np.ndarray) or raw_values.ndim != 2:
            ndim = getattr(raw_values, "ndim", "unknown")
            raise _CLIInputError(
                f"NPZ 'values' in '{path}' must be a 2D array, got {ndim}D."
            )
        if raw_values.shape[0] == 0 or raw_values.shape[1] == 0:
            raise _CLIInputError(
                f"NPZ 'values' in '{path}' must be non-empty, got shape {raw_values.shape}."
            )
        if not np.issubdtype(raw_values.dtype, np.number):
            raise _CLIInputError(
                f"NPZ 'values' in '{path}' must have a numeric dtype, got '{raw_values.dtype}'."
            )
        values = np.asarray(raw_values, dtype=np.float64)

        embedded_names: Optional[Tuple[str, ...]] = None
        if "feature_names" in keys:
            raw_names = archive["feature_names"]
            if raw_names.ndim != 1:
                raise _CLIInputError(
                    f"NPZ 'feature_names' in '{path}' must be a 1D array, got {raw_names.ndim}D."
                )
            if raw_names.shape[0] != values.shape[1]:
                raise _CLIInputError(
                    f"NPZ 'feature_names' length ({raw_names.shape[0]}) in '{path}' does not match "
                    f"'values' feature count ({values.shape[1]})."
                )
            if not (np.issubdtype(raw_names.dtype, np.str_) or np.issubdtype(raw_names.dtype, np.bytes_)):
                raise _CLIInputError(
                    f"NPZ 'feature_names' in '{path}' must have a string dtype, got '{raw_names.dtype}'."
                )
            decoded_names = []
            for item in raw_names.tolist():
                text = item.decode("utf-8", errors="replace").strip() if isinstance(item, (bytes, bytearray)) else str(item).strip()
                if not text:
                    raise _CLIInputError(
                        f"NPZ 'feature_names' in '{path}' contains an empty feature name."
                    )
                decoded_names.append(text)
            embedded_names = tuple(decoded_names)

        embedded_mask: Optional[np.ndarray] = None
        if "evaluated_mask" in keys:
            raw_mask = archive["evaluated_mask"]
            if raw_mask.ndim != 2 or raw_mask.shape != values.shape:
                raise _CLIInputError(
                    f"NPZ 'evaluated_mask' shape {raw_mask.shape} in '{path}' does not match "
                    f"'values' shape {values.shape}."
                )
            if np.issubdtype(raw_mask.dtype, np.bool_):
                embedded_mask = raw_mask.copy()
            elif np.issubdtype(raw_mask.dtype, np.integer) and np.all((raw_mask == 0) | (raw_mask == 1)):
                embedded_mask = raw_mask.astype(bool)
            else:
                raise _CLIInputError(
                    f"NPZ 'evaluated_mask' in '{path}' must be boolean or 0/1 integer dtype, got '{raw_mask.dtype}'."
                )

        explainer_name: Optional[str] = None
        if "explainer_name" in keys:
            explainer_name = _extract_npz_scalar_str(archive["explainer_name"], "explainer_name", path)

        embedded_target_class: Optional[int] = None
        if "target_class" in keys:
            embedded_target_class = _extract_npz_scalar_int(archive["target_class"], "target_class", path)

    return values, embedded_names, embedded_mask, explainer_name, embedded_target_class


def _load_batch_from_file(
    raw_path: str,
    *,
    label: str = "input",
    feature_names_override: Optional[Tuple[str, ...]] = None,
    external_mask_path: Optional[Path] = None,
    target_class: Optional[int] = None,
    default_explainer_name: str = "custom",
) -> ExplanationBatch:
    """
    Internal loader converting a `.csv`, `.npy`, or `.npz` attribution file into
    a validated `ExplanationBatch` instance using existing package constructors.
    """
    path = _validate_input_file_path(raw_path, label)
    ext = path.suffix.lower()

    if ext not in _SUPPORTED_INPUT_EXTENSIONS:
        ext_desc = repr(path.suffix) if path.suffix else "no extension"
        raise _CLIInputError(
            f"Unsupported input file extension ({ext_desc}) for '{path}'. "
            f"Supported formats are: {', '.join(_SUPPORTED_INPUT_EXTENSIONS)}."
        )

    embedded_names: Optional[Tuple[str, ...]] = None
    embedded_mask: Optional[np.ndarray] = None
    embedded_explainer: Optional[str] = None
    embedded_target_class: Optional[int] = None

    if ext == ".csv":
        values, embedded_names = _load_csv_batch_data(path)
    elif ext == ".npy":
        values = _load_npy_batch_data(path)
    else:
        values, embedded_names, embedded_mask, embedded_explainer, embedded_target_class = _load_npz_batch_data(path)

    # Resolve feature names: explicit --feature-names overrides embedded only if length matches
    if feature_names_override is not None:
        if len(feature_names_override) != values.shape[1]:
            raise _CLIInputError(
                f"--feature-names count ({len(feature_names_override)}) does not match "
                f"feature dimension ({values.shape[1]}) of '{path}'."
            )
        resolved_names: Optional[Tuple[str, ...]] = feature_names_override
    else:
        resolved_names = embedded_names

    # Resolve evaluated_mask: reject external mask if NPZ already carries one
    if external_mask_path is not None:
        if embedded_mask is not None:
            raise _CLIInputError(
                f"Conflicting evaluated masks: NPZ archive '{path}' already contains an embedded "
                f"'evaluated_mask', so --mask '{external_mask_path}' cannot also be supplied."
            )
        resolved_mask: Optional[np.ndarray] = _load_external_mask(external_mask_path, values.shape)
    else:
        resolved_mask = embedded_mask

    # Resolve target_class compatibility
    if target_class is not None and embedded_target_class is not None and target_class != embedded_target_class:
        raise _CLIInputError(
            f"Conflicting target_class: '{path}' defines target_class={embedded_target_class}, "
            f"which conflicts with --target-class={target_class}."
        )
    resolved_target_class = target_class if target_class is not None else embedded_target_class
    resolved_explainer = embedded_explainer or default_explainer_name

    return ExplanationBatch(
        values=values,
        feature_names=resolved_names,
        explainer_name=resolved_explainer,
        target_class=resolved_target_class,
        evaluated_mask=resolved_mask,
        metadata={"source_file": str(path)},
    )


def _parse_audits_selection(raw_audits: Optional[Sequence[str]]) -> Optional[Tuple[str, ...]]:
    """Validate `--audits` / `-a` selections and give explicit guidance on Python-API-only audits."""
    if raw_audits is None:
        return None

    selected: List[str] = []
    for item in raw_audits:
        for token in item.split(","):
            name = token.strip().lower()
            if not name:
                raise _CLIInputError("--audits cannot contain empty audit names.")
            if name in _PYTHON_API_ONLY_AUDITS:
                raise _CLIInputError(
                    f"Audit '{name}' is not supported by the CLI because it requires live Python "
                    f"model/explainer objects. Use the Python API (`xai_auditor.Auditor` or "
                    f"`xai_auditor.audit_{name}`) instead."
                )
            if name not in _SUPPORTED_CLI_AUDITS:
                raise _CLIInputError(
                    f"Unknown audit '{name}'. Supported CLI audits are: {', '.join(_SUPPORTED_CLI_AUDITS)}."
                )
            if name not in selected:
                selected.append(name)

    if not selected:
        raise _CLIInputError("--audits requires at least one audit name.")
    return tuple(selected)


def _resolve_audits_and_validate_inputs(
    requested_audits: Optional[Tuple[str, ...]],
    *,
    batch_path: Optional[str],
    comparison_path: Optional[str],
    batches_paths: Optional[Sequence[str]],
    mask_path: Optional[str],
) -> Tuple[str, ...]:
    """Infer default audits when omitted and enforce strict input/flag compatibility."""
    has_batch = batch_path is not None
    has_comparison = comparison_path is not None
    has_batches = batches_paths is not None

    if has_comparison and not has_batch:
        raise _CLIInputError("--comparison requires --batch as the reference attribution file.")

    if has_batches and len(batches_paths) < 2:  # type: ignore[arg-type]
        raise _CLIInputError(
            "--batches requires at least 2 attribution files for consistency auditing."
        )

    if not has_batch and not has_batches:
        raise _CLIInputError(
            "No input attribution files supplied. Provide --batch (and optionally --comparison) "
            "or --batches."
        )

    if mask_path is not None and not has_batch:
        raise _CLIInputError(
            "--mask can only be used with --batch; for multiple files in --batches, embed "
            "'evaluated_mask' inside each .npz archive."
        )

    if requested_audits is None:
        if has_batch and has_batches:
            raise _CLIInputError(
                "Ambiguous input combination: both --batch and --batches were provided without "
                "--audits. Specify --audits explicitly or run them separately."
            )
        if has_batch and has_comparison:
            return ("coverage", "drift")
        if has_batch:
            return ("coverage",)
        return ("consistency",)

    # Explicit --audits: check every requested audit has its inputs AND no supplied input is unused
    if "coverage" in requested_audits and not has_batch:
        raise _CLIInputError("Audit 'coverage' requires --batch.")
    if "drift" in requested_audits and (not has_batch or not has_comparison):
        raise _CLIInputError("Audit 'drift' requires both --batch and --comparison.")
    if "consistency" in requested_audits and not has_batches:
        raise _CLIInputError("Audit 'consistency' requires --batches with at least 2 files.")

    if has_comparison and "drift" not in requested_audits:
        raise _CLIInputError(
            f"--comparison was supplied, which is only used by 'drift' (selected: {', '.join(requested_audits)})."
        )
    if has_batches and "consistency" not in requested_audits:
        raise _CLIInputError(
            f"--batches was supplied, which is only used by 'consistency' (selected: {', '.join(requested_audits)})."
        )
    if has_batch and not ("coverage" in requested_audits or "drift" in requested_audits):
        raise _CLIInputError(
            f"--batch was supplied, which is not used by the selected audit(s) ({', '.join(requested_audits)})."
        )

    return requested_audits


def _validate_output_path_early(raw_output: Optional[str]) -> Optional[Path]:
    """Validate `--output` extension before executing audits so bad paths fail fast."""
    if raw_output is None:
        return None
    if not raw_output.strip():
        raise _CLIInputError("Output file path cannot be empty.")
    out_path = Path(raw_output)
    if out_path.exists() and out_path.is_dir():
        raise _CLIInputError(
            f"Output path '{out_path}' is a directory; provide a file ending in '.html', '.htm', or '.json'."
        )
    if out_path.suffix.lower() not in _SUPPORTED_OUTPUT_EXTENSIONS:
        ext_desc = repr(out_path.suffix) if out_path.suffix else "no extension"
        raise _CLIInputError(
            f"Unsupported output file extension ({ext_desc}) for '{out_path}'. "
            "Supported extensions are '.html', '.htm', and '.json'."
        )
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    """Construct the concise CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="xai-auditor",
        description=(
            "Command-line interface for running file-based xai-auditor checks "
            "(coverage, consistency, drift) on saved attribution matrices."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"xai-auditor {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    run_parser = subparsers.add_parser(
        "run",
        help="Run file-based explanation audits (coverage, consistency, drift).",
        description=(
            "Run file-based audits on .csv, .npy, or .npz attribution files. "
            "Note: fidelity, stability, and manipulation require live model/explainer "
            "objects and are available via the Python Auditor API."
        ),
    )

    run_parser.add_argument(
        "--batch",
        metavar="PATH",
        help="Primary attribution file (.csv, .npy, .npz) for coverage and drift reference.",
    )
    run_parser.add_argument(
        "--comparison",
        metavar="PATH",
        help="Comparison attribution file (.csv, .npy, .npz) for drift (requires --batch).",
    )
    run_parser.add_argument(
        "--batches",
        nargs="+",
        action="extend",
        metavar="PATH",
        help="Two or more attribution files (.csv, .npy, .npz) for consistency auditing.",
    )
    run_parser.add_argument(
        "--mask",
        metavar="PATH",
        help="Optional external evaluated-mask file (.csv or .npy) for --batch.",
    )
    run_parser.add_argument(
        "--feature-names",
        metavar="NAMES",
        help="Optional comma-separated feature names (overrides embedded names when length matches).",
    )
    run_parser.add_argument(
        "--target-class",
        type=int,
        metavar="INT",
        help="Optional integer target-class metadata attached to loaded batches.",
    )
    run_parser.add_argument(
        "--audits",
        "-a",
        nargs="+",
        action="extend",
        metavar="AUDIT",
        help=(
            "Audits to run from {coverage, consistency, drift}. "
            "Inferred from inputs when omitted."
        ),
    )
    run_parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop executing remaining requested audits after the first failure.",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        metavar="PATH",
        help="Optional output report path (.html, .htm, or .json).",
    )
    run_parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of human-readable console summary.",
    )
    return parser


def _execute_run(args: argparse.Namespace) -> int:
    """Execute the `run` command and return standard CLI exit code (0, 1, or 2)."""
    requested_audits = _parse_audits_selection(args.audits)
    selected_audits = _resolve_audits_and_validate_inputs(
        requested_audits,
        batch_path=args.batch,
        comparison_path=args.comparison,
        batches_paths=args.batches,
        mask_path=args.mask,
    )
    feature_names_override = _parse_feature_names_arg(args.feature_names)
    output_path = _validate_output_path_early(args.output)
    external_mask_path = (
        _validate_input_file_path(args.mask, "External mask")
        if args.mask is not None
        else None
    )

    primary_batch: Optional[ExplanationBatch] = None
    comparison_batch: Optional[ExplanationBatch] = None
    consistency_batches: Optional[List[ExplanationBatch]] = None

    if args.batch is not None:
        primary_batch = _load_batch_from_file(
            args.batch,
            label="Primary batch",
            feature_names_override=feature_names_override,
            external_mask_path=external_mask_path,
            target_class=args.target_class,
        )

    if args.comparison is not None:
        comparison_batch = _load_batch_from_file(
            args.comparison,
            label="Comparison batch",
            feature_names_override=feature_names_override,
            external_mask_path=None,
            target_class=args.target_class,
        )

    if args.batches is not None:
        consistency_batches = [
            _load_batch_from_file(
                b_path,
                label=f"Consistency batch #{idx + 1}",
                feature_names_override=feature_names_override,
                external_mask_path=None,
                target_class=args.target_class,
                default_explainer_name=Path(b_path).stem or f"explainer_{idx}",
            )
            for idx, b_path in enumerate(args.batches)
        ]

    auditor = Auditor(fail_fast=bool(args.fail_fast))
    result = auditor.run(
        audits=selected_audits,
        batch=primary_batch,
        batches=consistency_batches,
        comparison_batch=comparison_batch,
        metadata={"invocation": "cli"},
    )

    if args.json:
        print(result.to_json())
    else:
        print(result)

    if output_path is not None:
        result.to_file(output_path)

    return 0 if result.all_succeeded else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning exit status 0 (success), 1 (audit failure), or 2 (invalid CLI/input)."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_usage(sys.stderr)
        print(
            "Error: Missing command. Run 'xai-auditor run --help' for usage.",
            file=sys.stderr,
        )
        return 2

    try:
        if args.command == "run":
            return _execute_run(args)
        raise _CLIInputError(f"Unknown command '{args.command}'.")
    except (_CLIInputError, XAIAuditorError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
