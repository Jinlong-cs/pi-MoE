import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tqdm

import openpi.shared.normalize as normalize
import openpi.training.config as _config


LOCAL_LIBERO_ROOT = Path(
    os.environ.get("OPENPI_LOCAL_LIBERO_ROOT", "data/libero_mujoco3.3.2")
).expanduser().resolve()
LOCAL_LIBERO_SUITES = (
    "libero_spatial_no_noops_lerobot",
    "libero_object_no_noops_lerobot",
    "libero_goal_no_noops_lerobot",
    "libero_10_no_noops_lerobot",
)
DEFAULT_CONFIG_NAMES = (
    "pi05_larmoe_libero_stage1",
    "pi05_larmoe_libero_stage2b",
    "pi05_larmoe_libero_stage3",
)


def _load_column(parquet_files: list[Path], column: str) -> np.ndarray:
    chunks = []
    for parquet_file in tqdm.tqdm(parquet_files, desc=f"Reading {column}"):
        table = pq.read_table(parquet_file, columns=[column])
        chunks.append(np.asarray(table[column].to_pylist(), dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _stats(array: np.ndarray) -> normalize.NormStats:
    array = array.reshape(-1, array.shape[-1])
    return normalize.NormStats(
        mean=np.mean(array, axis=0),
        std=np.std(array, axis=0),
        q01=np.quantile(array, 0.01, axis=0),
        q99=np.quantile(array, 0.99, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=LOCAL_LIBERO_ROOT)
    parser.add_argument("--config-name", action="append", dest="config_names")
    args = parser.parse_args()

    parquet_files = []
    for suite in LOCAL_LIBERO_SUITES:
        suite_dir = args.data_root / suite / "data"
        parquet_files.extend(sorted(suite_dir.rglob("*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {args.data_root}")

    state = _load_column(parquet_files, "observation.state")
    actions = _load_column(parquet_files, "action")
    norm_stats = {
        "state": _stats(state),
        "actions": _stats(actions),
    }

    config_names = tuple(args.config_names or DEFAULT_CONFIG_NAMES)
    for config_name in config_names:
        config = _config.get_config(config_name)
        data_config = config.data.create(config.assets_dirs, config.model)
        output_path = config.assets_dirs / (data_config.asset_id or data_config.repo_id)
        print(f"Writing stats to: {output_path}")
        normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    main()
