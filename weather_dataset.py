"""
weather_dataset.py

PyTorch Geometric Dataset wrapper for the WeatherBench2 competition data.
Expects .pt files produced by download_and_process.py.

Each sample is a global atmospheric state at one 6-hourly timestep:

    x          [N, F]    Normalised node features        (N=2048, F=69)
    y          [N, 13]   12-hour Δtemperature target     (physical units, Kelvin)
    edge_index [2, E]    4-connected lat-lon graph        (shared across samples)
    pos        [N, 2]    (latitude, longitude) in degrees (shared across samples)

Usage
-----
    from weather_dataset import WeatherGraphDataset
    from torch_geometric.loader import DataLoader

    train_ds = WeatherGraphDataset('data/processed/train.pt')
    val_ds   = WeatherGraphDataset('data/processed/val.pt')
    test_ds  = WeatherGraphDataset('data/processed/test.pt')

    loader = DataLoader(train_ds, batch_size=4, shuffle=True)

    for batch in loader:
        # batch.x          [B*N, F]     (B graphs concatenated)
        # batch.y          [B*N, 13]
        # batch.edge_index [2, B*E]     (remapped node indices)
        # batch.pos        [B*N, 2]
        # batch.batch      [B*N]        (graph index for each node)
        pred = model(batch)
        loss = F.mse_loss(pred, batch.y)
        ...

Normalisation
-------------
Features x are normalised using the training set mean and std, stored inside
each .pt file.  To denormalise predictions on x:

    mean = train_ds.mean   # FloatTensor [F]
    std  = train_ds.std    # FloatTensor [F]
    x_physical = x * std + mean

The target y is in physical units (Kelvin change over 12 h) — not normalised.
You may want to normalise y in your own training loop.

Pressure levels for y columns (index 0 → 50 hPa, index 12 → 1000 hPa):
    [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000] hPa

Feature layout of x (F=69 columns):
    indices  0–12  : geopotential       at 13 pressure levels
    indices 13–25  : temperature        at 13 pressure levels
    indices 26–38  : u_component_of_wind at 13 pressure levels
    indices 39–51  : v_component_of_wind at 13 pressure levels
    indices 52–64  : specific_humidity  at 13 pressure levels
    index   65     : 2m_temperature
    index   66     : 10m_u_component_of_wind
    index   67     : 10m_v_component_of_wind
    index   68     : mean_sea_level_pressure
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data, Dataset


class WeatherGraphDataset(Dataset):
    """
    A PyG Dataset where each item is one 6-hourly global atmospheric snapshot.

    Parameters
    ----------
    path : str | Path
        Path to a .pt file produced by download_and_process.py.
        (e.g. 'data/processed/train.pt')
    """

    # Pressure levels corresponding to the 13 target columns in y
    PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

    # Feature index ranges within x
    FEATURE_SLICES = {
        "geopotential":          slice(0,  13),
        "temperature":           slice(13, 26),
        "u_component_of_wind":   slice(26, 39),
        "v_component_of_wind":   slice(39, 52),
        "specific_humidity":     slice(52, 65),
        "2m_temperature":        slice(65, 66),
        "10m_u_component_of_wind": slice(66, 67),
        "10m_v_component_of_wind": slice(67, 68),
        "mean_sea_level_pressure": slice(68, 69),
    }

    def __init__(self, path: str):
        super().__init__()
        blob = torch.load(path, map_location="cpu", weights_only=False)

        self._x          = blob["x"]           # [T, N, F]   float32
        self._y          = blob["y"]           # [T, N, 13]  float32
        self._edge_index = blob["edge_index"]  # [2, E]      int64
        self._pos        = blob["pos"]         # [N, 2]      float32

        self.times = blob["times"]    # list[str], one per sample
        self.mean  = blob["mean"]     # [F]  training feature mean
        self.std   = blob["std"]      # [F]  training feature std

        self._path = str(path)

    # ── Properties ────────────────────────────────────────────────────────── #

    @property
    def num_graphs(self) -> int:
        return self._x.shape[0]

    @property
    def num_nodes(self) -> int:
        """Nodes per graph (2048 for 32×64 grid)."""
        return self._x.shape[1]

    @property
    def num_node_features(self) -> int:
        """Number of input features per node (69)."""
        return self._x.shape[2]

    @property
    def num_targets(self) -> int:
        """Number of target values per node (13 pressure levels)."""
        return self._y.shape[2]

    # ── Required PyG methods ───────────────────────────────────────────────── #

    def len(self) -> int:
        return self.num_graphs

    def get(self, idx: int) -> Data:
        return Data(
            x=self._x[idx],                # [N, F]
            y=self._y[idx],                # [N, 13]
            edge_index=self._edge_index,   # [2, E]
            pos=self._pos,                 # [N, 2]
        )

    # ── Utility ────────────────────────────────────────────────────────────── #

    def denormalise(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reverse the z-score normalisation applied to node features.

        Parameters
        ----------
        x : FloatTensor [..., F]

        Returns
        -------
        FloatTensor [..., F] in physical units.
        """
        return x * self.std + self.mean

    def get_feature(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """
        Extract a named variable from a feature tensor.

        Parameters
        ----------
        x    : FloatTensor [..., F]  (normalised)
        name : one of FEATURE_SLICES keys

        Returns
        -------
        FloatTensor [..., k]  where k is the number of levels (1 or 13)
        """
        if name not in self.FEATURE_SLICES:
            raise KeyError(
                f"Unknown feature '{name}'. "
                f"Choose from: {list(self.FEATURE_SLICES)}"
            )
        return x[..., self.FEATURE_SLICES[name]]

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"path='{self._path}', "
            f"samples={self.num_graphs}, "
            f"nodes={self.num_nodes}, "
            f"features={self.num_node_features}, "
            f"targets={self.num_targets}"
            f")"
        )


# ── Quick sanity check ────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import sys
    from torch_geometric.loader import DataLoader

    if len(sys.argv) < 2:
        print("Usage: python weather_dataset.py <path/to/split.pt>")
        sys.exit(1)

    path = sys.argv[1]
    print(f"Loading {path} ...")
    ds = WeatherGraphDataset(path)
    print(ds)
    print(f"  Time range : {ds.times[0]} → {ds.times[-1]}")
    print(f"  Edge count : {ds._edge_index.shape[1]}")
    print(f"  Pos range  : lat [{ds._pos[:, 0].min():.1f}, {ds._pos[:, 0].max():.1f}]"
          f"  lon [{ds._pos[:, 1].min():.1f}, {ds._pos[:, 1].max():.1f}]")

    # Check first sample
    sample = ds[0]
    print(f"\nFirst sample:")
    print(f"  x : {tuple(sample.x.shape)}  "
          f"min={sample.x.min():.3f}  max={sample.x.max():.3f}")
    print(f"  y : {tuple(sample.y.shape)}  "
          f"min={sample.y.min():.3f}K  max={sample.y.max():.3f}K")

    # Check DataLoader collation
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    print(f"\nBatched (batch_size=2):")
    print(f"  batch.x          : {tuple(batch.x.shape)}")
    print(f"  batch.y          : {tuple(batch.y.shape)}")
    print(f"  batch.edge_index : {tuple(batch.edge_index.shape)}")
    print(f"  batch.batch      : {tuple(batch.batch.shape)}")
    print("\nAll checks passed.")
