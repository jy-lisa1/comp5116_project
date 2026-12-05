
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .load_globi_bees import orient_bee_plant_interactions
else:
    from load_globi_bees import orient_bee_plant_interactions

METADATA_KEY = b"multilabel_genus_cols"

BATCH_RANGES = {
    1: (2000, 2017),
    2: (2018, 2021),
    3: (2022, 2023),
    4: (2024, 2024),
    5: (2025, 2025),
}


def species_key(name):
    """Reduce a name to 'Genus species'.
    Drops subgenus in brackets, author/year and subspecies; returns None if there is no clean binomial."""
    if not isinstance(name, str):
        return None
    name = re.sub(r"\([^)]*\)", " ", name)   # remove subgenus, e.g. "Andrena (Plastandrena) x" -> "Andrena x"
    m = re.match(r"^\s*([A-Za-z]{3,})\s+([A-Za-z\-]{3,})\b", name)
    if not m or m.group(2).lower() in ("sp", "spp", "cf", "aff"):
        return None
    return f"{m.group(1).capitalize()} {m.group(2).lower()}"


def load_body_size(trait_dir: Path | str) -> pd.Series:
    """Body size (ITD, mm) per 'Genus species', averaged over the European and Ostwald tables."""
    trait_dir = Path(trait_dir)

    eu = pd.read_csv(
        trait_dir / "bee_trait_20240922.csv",
        sep=";",
        decimal=",",
        encoding="latin-1",
        low_memory=False,
    )
    eu = eu[["Species", "ITD_F_mm"]].rename(columns={"Species": "name", "ITD_F_mm": "itd"})
    eu["itd"] = pd.to_numeric(eu["itd"], errors="coerce")

    parts = []
    for fname, name_col in (
        ("Sup Table 4 Morphological Dataset Revised.csv", "verbatimAcceptedNameUsage"),
        ("Sup Table 5 Trait Data Template.csv", "acceptedNameUsage"),
    ):
        t = pd.read_csv(trait_dir / fname, encoding="latin-1", low_memory=False)
        # keep only intertegular distance; "body size" also holds wing/body/thorax lengths
        t = t[(t["traitName"] == "body size") & (t["measurementType"] == "ITD")]
        parts.append(
            pd.DataFrame(
                {
                    "name": t[name_col],
                    "itd": pd.to_numeric(t["measurementValue"], errors="coerce"),
                }
            )
        )

    both = pd.concat([eu] + parts)
    both["species_key"] = both["name"].map(species_key)
    both = both.dropna(subset=["species_key", "itd"])
    return both.groupby("species_key")["itd"].mean()


def prepare_interaction_rows(df: pd.DataFrame, grid_degrees: float = 0.5) -> pd.DataFrame:
    """Orient and bin source observations before applying a label vocabulary."""
    if not np.isfinite(grid_degrees) or grid_degrees <= 0:
        raise ValueError("Grid size must be finite and positive")
    df = orient_bee_plant_interactions(df)

    df["bee_species"] = df["sourceTaxonName"]
    df["bee_genus"] = df["sourceTaxonGenusName"]
    df["bee_family"] = df["sourceTaxonFamilyName"]
    df["plant_genus"] = df["targetTaxonGenusName"]

    df = df.dropna(
        subset=[
            "bee_species",
            "plant_genus",
            "eventDate",
            "decimalLatitude",
            "decimalLongitude",
        ]
    )

    event_dt = pd.to_datetime(df["eventDate"], format="mixed", utc=True, errors="coerce")
    df = df.loc[event_dt.notna()].copy()
    df["eventDate"] = event_dt.loc[df.index]
    df["year"] = df["eventDate"].dt.year.astype(int)
    df["month"] = df["eventDate"].dt.month.astype(int)
    latitude = pd.to_numeric(df["decimalLatitude"], errors="coerce")
    longitude = pd.to_numeric(df["decimalLongitude"], errors="coerce")
    valid_coords = latitude.between(-90, 90) & longitude.between(-180, 180)
    print(f"Excluded {(~valid_coords).sum():,} out-of-range or nonnumeric coordinate pairs")
    df = df.loc[valid_coords].copy()
    df["decimalLatitude"] = latitude.loc[df.index]
    df["decimalLongitude"] = longitude.loc[df.index]
    first_year = min(start for start, _ in BATCH_RANGES.values())
    last_year = max(end for _, end in BATCH_RANGES.values())
    df = df.loc[df["year"].between(first_year, last_year)].copy()

    # Format latitude and longitude into grid bins.
    df["lat_bin"] = (
        np.floor(df["decimalLatitude"] / grid_degrees) * grid_degrees
    ).round(4)

    df["lon_bin"] = (
        np.floor(df["decimalLongitude"] / grid_degrees) * grid_degrees
    ).round(4)
    return df


def build_multi_label_genus_dataset(
    parquet_path: Path | str = Path("data") / "processed" / "bees.parquet",
    grid_degrees: float = 0.5,
    min_genus_count: int = 20,
    output_dir: Path | str = Path("data/processed/audited"),
    trait_dir: Path | str = Path("data/raw"),
) -> tuple[dict, list[str]]:
    """Build batches with a vocabulary fitted to all chronological observations."""
    if min_genus_count < 1:
        raise ValueError("Minimum genus count must be positive")
    previous_interactions = set()
    df = prepare_interaction_rows(pd.read_parquet(Path(parquet_path)), grid_degrees)

    # Filter rare plant genera using the entire dataset.
    genus_counts = df["plant_genus"].value_counts()
    allowed_genera = sorted(
        genus_counts[genus_counts >= min_genus_count].index.tolist()
    )
    if not allowed_genera:
        raise ValueError("No plant genera meet the minimum frequency")

    df = df[df["plant_genus"].isin(allowed_genera)].copy()

    # --------------------------------------------------------
    # CATEGORICAL ENCODING
    # --------------------------------------------------------

    # Encode bee taxonomy using consistent integer IDs.
    # Reserve 0 for unknown/unseen categories.
    # Original categorical columns are preserved.

    encoding_maps = {}

    categorical_columns = [
        "bee_species",
        "bee_genus",
        "bee_family",
    ]

    for col in categorical_columns:

        values = df[col].astype("string")
        categories = sorted(values.dropna().unique().tolist())

        mapping = {
            category: index + 1
            for index, category in enumerate(categories)
        }

        encoding_maps[col] = mapping

        df[f"{col}_id"] = (
            values.map(mapping)
            .fillna(0)
            .astype("int32")
        )

        print(f"{col}: {len(mapping)} categories")

    # Save plant genus label mapping.
    # The multi-hot target matrix continues to use the original
    # plant genus names as its column names.

    encoding_maps["plant_genus"] = {
        genus: index
        for index, genus in enumerate(allowed_genera)
    }

    # Save categorical encoding mappings.
    processed_dir = Path(output_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    with open(
        processed_dir / "categorical_encodings.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(encoding_maps, f, indent=4)

    # Load bee body size (ITD in mm) from the trait tables once.
    body_sizes = load_body_size(trait_dir)

    # Create one multi-label dataset per temporal batch.
    batch_datasets = {}

    group_cols = ["bee_species", "month", "lat_bin", "lon_bin"]

    for batch, (start_year, end_year) in BATCH_RANGES.items():

        batch_df = df[df["year"].between(start_year, end_year)].copy()

        # Group observations and collect unique plant genera.
        grouped_lists = (
            batch_df.groupby(group_cols, observed=True)["plant_genus"]
            .unique()
            .reset_index()
        )

        # Create multi-label target matrix using the global label vocabulary.
        observations = grouped_lists["plant_genus"].explode()
        label_indices = observations.map(encoding_maps["plant_genus"]).to_numpy(dtype=int)
        targets = np.zeros((len(grouped_lists), len(allowed_genera)), dtype=np.uint8)
        targets[observations.index.to_numpy(), label_indices] = 1
        Y = pd.DataFrame(targets, index=grouped_lists.index, columns=allowed_genera)

        # Attach bee taxonomy metadata.
        bee_meta = (
            batch_df[
                [
                    "bee_species",
                    "bee_genus",
                    "bee_family",
                    "bee_species_id",
                    "bee_genus_id",
                    "bee_family_id",
                ]
            ]
            .drop_duplicates(subset=["bee_species"])
            .copy()
        )

        # Body size in mm; 0 where the species has no measurement.
        bee_meta["body_size_mm"] = (
            bee_meta["bee_species"].map(species_key).map(body_sizes).fillna(0.0)
        )

        X = grouped_lists[group_cols].merge(
            bee_meta,
            on="bee_species",
            how="left",
            validate="many_to_one",
        )

        # Encode month as cyclical variables.
        # December and January are numerically close to each other.
        X["month_sin"] = np.sin(
            2 * np.pi * (X["month"] - 1) / 12
        )

        X["month_cos"] = np.cos(
            2 * np.pi * (X["month"] - 1) / 12
        )

        # Normalize latitude and wrap longitude.
        X["latitude"] = X["lat_bin"] / 90.0

        X["longitude_sin"] = np.sin(np.radians(X["lon_bin"]))
        X["longitude_cos"] = np.cos(np.radians(X["lon_bin"]))

        X["num_target_genera"] = Y.sum(axis=1).values

        batch_datasets[batch] = (X, Y)

        # print stats for each batch

        interactions = batch_df[
            ["bee_species", "plant_genus"]
        ].drop_duplicates()

        print(
            f"Batch {batch}: "
            f"{len(interactions):,} unique interactions, "
            f"{interactions['plant_genus'].nunique():,} plant genera"
        )

        print(f"  body size known for {(X['body_size_mm'] > 0).mean():.1%} of rows")

        current_interactions = set(
            zip(
                batch_df["bee_species"],
                batch_df["plant_genus"],
            )
        )

        new_interactions = current_interactions - previous_interactions
        recurring_interactions = current_interactions & previous_interactions

        print(f"New interactions: {len(new_interactions):,}")
        print(f"Recurring interactions: {len(recurring_interactions):,}")

        previous_interactions.update(current_interactions)

        # encode month as cyclical variables
        # Month encoding is now included in X above.

    return batch_datasets, allowed_genera


def save_multi_label_parquet(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    label_cols: list[str],
    output_path: Path | str,
) -> Path:

    """Save X and Y with shared label vocabulary and metadata."""

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    multilabel_df = pd.concat(
        [X.reset_index(drop=True), Y[label_cols].reset_index(drop=True)],
        axis=1,
    )

    table = pa.Table.from_pandas(multilabel_df, preserve_index=False)

    existing_meta = dict(table.schema.metadata or {})
    existing_meta[METADATA_KEY] = json.dumps(label_cols).encode("utf-8")

    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, target_path)

    print(
        f"Saved {len(multilabel_df):,} rows and "
        f"{len(label_cols)} genus labels to {target_path}"
    )

    return target_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build direction-audited chronological batches.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/bees.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--trait-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--min-genus-count", type=int, default=20)
    args = parser.parse_args()
    batch_datasets, label_cols = build_multi_label_genus_dataset(
        args.input,
        min_genus_count=args.min_genus_count,
        output_dir=args.output_dir,
        trait_dir=args.trait_dir,
    )

    for batch, (X, Y) in batch_datasets.items():

        start_year, end_year = BATCH_RANGES[batch]

        output_path = (
            args.output_dir / f"globi_multilabel_batch_{batch}.parquet"
        )

        save_multi_label_parquet(
            X,
            Y,
            label_cols,
            output_path,
        )

        print(f"Batch {batch}: {start_year}-{end_year}")

    