from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


BCIC_IV_2A_EEG_CH_NAMES: list[str] = [
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
]


def _parse_runs(raw: str) -> list[int]:
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token == "":
            continue
        out.append(int(token))
    if not out:
        raise ValueError("No runs selected; provide comma-separated run indices, e.g. '3,4,5'")
    return out


def _extract_run_x(run_cell: np.ndarray) -> np.ndarray:
    # BCIC-IV-2A MATLAB files store each run as a structured element with field "X".
    if not isinstance(run_cell, np.ndarray) or run_cell.dtype.names is None:
        raise ValueError("Unexpected run cell format; expected structured ndarray")
    if "X" not in run_cell.dtype.names:
        raise ValueError("Run entry missing field 'X'")
    x_field = run_cell["X"]
    x = x_field.flat[0] if isinstance(x_field, np.ndarray) and x_field.size == 1 else x_field
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 2:
        raise ValueError(f"Run X must be 2D, got shape {x_arr.shape}")
    return x_arr


def _extract_fs_hz(run_cell: np.ndarray) -> int:
    if not isinstance(run_cell, np.ndarray) or run_cell.dtype.names is None:
        raise ValueError("Unexpected run cell format; expected structured ndarray")
    if "fs" not in run_cell.dtype.names:
        raise ValueError("Run entry missing field 'fs'")
    fs_field = run_cell["fs"]
    fs_raw = fs_field.flat[0] if isinstance(fs_field, np.ndarray) and fs_field.size >= 1 else fs_field
    fs_val = fs_raw.flat[0] if isinstance(fs_raw, np.ndarray) else fs_raw
    fs_hz = int(fs_val)
    if fs_hz <= 0:
        raise ValueError(f"Invalid fs_hz extracted: {fs_hz}")
    return fs_hz


def convert_bcic_mat(
    input_path: Path,
    output_path: Path,
    run_indices: list[int],
    max_minutes: float,
) -> tuple[int, int, int]:
    mat = loadmat(str(input_path), struct_as_record=True, squeeze_me=False)
    if "data" not in mat:
        raise ValueError("Expected top-level variable 'data' in .mat file")

    data_cell = mat["data"]
    if not isinstance(data_cell, np.ndarray) or data_cell.ndim != 2:
        raise ValueError("Expected 'data' to be a 2D cell array")

    n_runs = int(data_cell.shape[1])
    for idx in run_indices:
        if idx < 0 or idx >= n_runs:
            raise ValueError(f"Run index {idx} out of range [0, {n_runs - 1}]")

    run_chunks: list[np.ndarray] = []
    fs_hz: int | None = None
    for idx in run_indices:
        run_cell = data_cell[0, idx]
        x = _extract_run_x(run_cell)
        if x.shape[1] < 22:
            raise ValueError(f"Run {idx} has {x.shape[1]} channels; expected at least 22")
        run_chunks.append(x[:, :22].astype(np.float32, copy=False))
        run_fs = _extract_fs_hz(run_cell)
        if fs_hz is None:
            fs_hz = run_fs
        elif fs_hz != run_fs:
            raise ValueError(f"Inconsistent fs_hz across runs: {fs_hz} vs {run_fs}")

    assert fs_hz is not None
    data_uv = np.concatenate(run_chunks, axis=0).astype(np.float32, copy=False)

    if max_minutes > 0:
        max_samples = int(round(max_minutes * 60.0 * fs_hz))
        if max_samples > 0 and data_uv.shape[0] > max_samples:
            data_uv = data_uv[:max_samples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        data=data_uv,
        fs_hz=np.int32(fs_hz),
        ch_names=np.asarray(BCIC_IV_2A_EEG_CH_NAMES, dtype=object),
    )

    return fs_hz, data_uv.shape[0], data_uv.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert BCI Competition IV 2a .mat file into replay .npz format.",
    )
    parser.add_argument(
        "--input",
        default="data/A01T.mat",
        help="Path to input BCIC-IV-2A .mat file (default: data/A01T.mat)",
    )
    parser.add_argument(
        "--output",
        default="data/bcic_a01t.npz",
        help="Path to output .npz replay file (default: data/bcic_a01t.npz)",
    )
    parser.add_argument(
        "--runs",
        default="3",
        help="Comma-separated zero-based run indices to concatenate (default: 3)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=5.0,
        help="Maximum minutes to keep after concatenation; <=0 disables truncation (default: 5)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    run_indices = _parse_runs(args.runs)

    fs_hz, n_samples, n_channels = convert_bcic_mat(
        input_path=input_path,
        output_path=output_path,
        run_indices=run_indices,
        max_minutes=float(args.max_minutes),
    )

    duration_s = n_samples / fs_hz
    print(f"Wrote {output_path}")
    print(f"shape=(samples={n_samples}, channels={n_channels}), fs_hz={fs_hz}, duration_s={duration_s:.2f}")
    print("Units: microvolts (uV)")


if __name__ == "__main__":
    main()
