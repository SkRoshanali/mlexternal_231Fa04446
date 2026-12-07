import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def generate_dataset(n_records, seed, version="v1"):
    """Generate synthetic pharmaceutical cold-chain data."""

    rng = np.random.default_rng(seed)

    normalized = rng.uniform(0, 1, size=(n_records, 8))

    # V2 changed-condition distributions
    if version.lower() == "v2":
        normalized[:, 1] = rng.uniform(0.25, 1, n_records)
        normalized[:, 2] = rng.uniform(0.25, 1, n_records)
        normalized[:, 5] = rng.uniform(0, 0.75, n_records)
        normalized[:, 3] = rng.uniform(0.25, 1, n_records)

    # Map normalized inputs to physical ranges
    a = 2 + normalized[:, 0] * 6
    b = 18 + normalized[:, 1] * 28
    c = 1 + normalized[:, 2] * 11
    d = np.rint(normalized[:, 3] * 12).astype(int)
    e = 40 + normalized[:, 4] * 60
    f = 40 + normalized[:, 5] * 60
    g = 20 + normalized[:, 6] * 80
    h = rng.binomial(1, 0.5, n_records)

    # Recompute normalized values after integer rounding
    an = (a - 2) / 6
    bn = (b - 18) / 28
    cn = (c - 1) / 11
    dn = d / 12
    en = (e - 40) / 60
    fn = (f - 40) / 60
    gn = (g - 20) / 80
    hn = h

    risk = (
        0.14 * an
        + 0.15 * bn
        + 0.12 * cn
        + 0.10 * dn
        + 0.12 * (1 - en)
        + 0.14 * (1 - fn)
        + 0.06 * gn
        + 0.05 * hn
        + 0.15 * bn * cn
    )

    noise = rng.normal(0, 0.09, n_records)
    target = ((risk + noise) >= 0.54).astype(int)

    df = pd.DataFrame({
        "record_id": [f"{version.upper()}_{i+1:04d}"
                      for i in range(n_records)],
        "initial_temperature": a,
        "ambient_temperature": b,
        "route_duration": c,
        "planned_door_openings": d,
        "insulation_efficiency": e,
        "compressor_efficiency": f,
        "vehicle_load": g,
        "traffic_alert": h,
        "thermal_excursion": target
    })

    return df


def main():
    datasets = [
        ("v1", 800, 42),
        ("v2", 400, 43)
    ]

    for version, records, seed in datasets:
        df = generate_dataset(records, seed, version)

        output = ROOT / "data" / "raw" / f"{version}.csv"
        df.to_csv(output, index=False)

        print(f"{version.upper()} generated: {len(df)} records")
        print(f"Saved to: {output}")


if __name__ == "__main__":
    main()