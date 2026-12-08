"""Audit periodic B–O geometry on the retained parent-oxide structures.

The first oxygen shell uses a relative distance tolerance and an absolute cap.
We pool B–O bonds for distance statistics and give each oxygen bonded to
exactly two periodic B images equal weight for bridge angles. The scalar
tilt proxy is half the supplement of the mean bridge angle. The topology
test examines B sites joined by shared oxygen, including cell translations.
A pass establishes the stated geometric criteria under this shell definition.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import tempfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

MAX_BO_ANGSTROM = 3.0
SHELL_RATIO = 1.22
FIELDS = [
    "material_id",
    "A_element",
    "B_element",
    "status",
    "flags",
    "b_sites",
    "oxygen_sites",
    "min_b_oxygen_coordination",
    "max_b_oxygen_coordination",
    "fraction_six_coordinate_b",
    "fraction_two_b_oxygen",
    "bo_bonds",
    "mean_bo_angstrom",
    "population_sd_bo_angstrom",
    "bob_bridges",
    "mean_bob_degrees",
    "tilt_proxy_degrees",
    "multiply_bridged_b_pairs",
    "quotient_components",
    "min_translation_rank",
    "max_translation_rank",
    "single_periodic_framework",
]


def translation_lattice(generators):
    """Return rank and whether cycle translations generate all of Z^3."""
    vectors = set()
    for vector in generators:
        if np.any(vector):
            vectors.add(min(tuple(vector), tuple(-vector)))
    vectors = sorted(vectors)
    if not vectors:
        return 0, False
    rank = int(np.linalg.matrix_rank(vectors))
    if rank < 3:
        return rank, False
    # The gcd of the 3x3 minors gives the sublattice index at full rank.
    index = 0
    for a, b, c in itertools.combinations(vectors, 3):
        index = math.gcd(index, int(np.dot(a, np.cross(b, c))))
        if index == 1:
            return rank, True
    return rank, False


def periodic_components(b_sites, edges):
    """Find quotient components and translation cycles via lifted site offsets."""
    graph = defaultdict(list)
    for b, other, delta in edges:
        shift = np.array(delta, dtype=int)
        graph[b].append((other, shift))
        graph[other].append((b, -shift))
    offsets = {}
    components = []
    for root in b_sites:
        if root in offsets:
            continue
        offsets[root] = np.zeros(3, dtype=int)
        stack, cycles = [root], []
        while stack:
            b = stack.pop()
            for neighbor, shift in graph[b]:
                destination = offsets[b] + shift
                if neighbor in offsets:
                    cycles.append(destination - offsets[neighbor])
                else:
                    offsets[neighbor] = destination
                    stack.append(neighbor)
        components.append(translation_lattice(cycles))
    return components


def measure(structure, a_symbol, b_symbol):
    """Measure one structure using the supplied chemical site-role hypothesis."""
    if not structure.is_ordered:
        return {"status": "unresolved", "flags": "disordered_sites"}
    if len({a_symbol, b_symbol, "O"}) != 3:
        return {"status": "unresolved", "flags": "invalid_site_assignment"}
    symbols = [site.specie.symbol for site in structure]
    if set(symbols) != {a_symbol, b_symbol, "O"}:
        return {"status": "unresolved", "flags": "incompatible_site_assignment"}
    b_sites = [i for i, symbol in enumerate(symbols) if symbol == b_symbol]
    n_oxygen = symbols.count("O")
    bonded = defaultdict(list)
    distances, coordination = [], []
    centers, neighbors, images, lengths = structure.get_neighbor_list(MAX_BO_ANGSTROM)
    shell = defaultdict(list)
    for b, neighbor, shift, distance in zip(
        centers, neighbors, images, lengths, strict=True
    ):
        if symbols[b] == b_symbol and symbols[neighbor] == "O":
            shell[b].append((neighbor, shift, distance))
    for b in b_sites:
        nearest = min((dist for _, _, dist in shell[b]), default=0.0)
        count = 0
        for oxygen, shift, dist in shell[b]:
            if dist <= nearest * SHELL_RATIO + 1e-8:
                # In the cell of the unshifted O, the B image has shift -shift.
                bonded[oxygen].append((b, -np.asarray(shift, dtype=int)))
                distances.append(dist)
                count += 1
        coordination.append(count)
    bridges = Counter()
    angles = []
    for oxygen, pair in bonded.items():
        if len(pair) != 2:
            continue
        (b, shift), (other, other_shift) = pair
        delta = other_shift - shift
        edge = min((b, other, tuple(delta)), (other, b, tuple(-delta)))
        bridges[edge] += 1
        vectors = [
            structure.lattice.get_cartesian_coords(
                structure[i].frac_coords + offset - structure[oxygen].frac_coords
            )
            for i, offset in pair
        ]
        norm = np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
        if norm <= 1e-12:
            return {"status": "unresolved", "flags": "overlapping_sites"}
        cosine = np.dot(*vectors) / norm
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    multiply_bridged = sum(count > 1 for count in bridges.values())
    components = periodic_components(b_sites, bridges)
    ranks = [rank for rank, _ in components]
    connected = len(components) == 1 and components[0][1]
    flags = []
    if min(coordination) != 6 or max(coordination) != 6:
        flags.append("non_six_coordinate_b")
    if len(angles) != n_oxygen:
        flags.append("non_two_b_oxygen")
    if multiply_bridged:
        flags.append("multiple_oxygen_bridges_per_b_pair")
    if not connected:
        flags.append("multiple_or_lower_dimensional_frameworks")
    angle = float(np.mean(angles)) if angles else None
    return dict(
        status="review" if flags else "passes_network_screen",
        flags="|".join(flags),
        b_sites=len(b_sites),
        oxygen_sites=n_oxygen,
        bo_bonds=len(distances),
        min_b_oxygen_coordination=min(coordination),
        max_b_oxygen_coordination=max(coordination),
        fraction_six_coordinate_b=coordination.count(6) / len(b_sites),
        fraction_two_b_oxygen=len(angles) / n_oxygen,
        mean_bo_angstrom=float(np.mean(distances)) if distances else None,
        population_sd_bo_angstrom=float(np.std(distances)) if distances else None,
        bob_bridges=len(angles),
        mean_bob_degrees=angle,
        tilt_proxy_degrees=(180 - angle) / 2 if angles else None,
        multiply_bridged_b_pairs=multiply_bridged,
        quotient_components=len(components),
        min_translation_rank=min(ranks),
        max_translation_rank=max(ranks),
        single_periodic_framework=connected,
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(ingest, descriptors, destination):
    """Join input artifacts by source material ID and publish a fresh audit."""
    if destination.exists():
        raise FileExistsError(destination)
    raw = (
        ingest
        / load_yaml_config(CONFIG_DIR / "data.yaml")["outputs"]["raw_candidates_csv"]
    )
    config = load_yaml_config(CONFIG_DIR / "descriptors.yaml")
    retained = descriptors / config["outputs"]["filtered_csv"]
    meta = json.loads((descriptors / "reports/descriptor_metadata.json").read_text())
    raw_digest, retained_digest = sha256(raw), sha256(retained)
    if raw_digest != meta["raw_csv_sha256"]:
        raise ValueError("Raw structure table differs from descriptor source")
    if retained_digest != meta["output_sha256"][config["outputs"]["filtered_csv"]]:
        raise ValueError("Retained table differs from descriptor manifest")
    csv.field_size_limit(max(csv.field_size_limit(), 32 * 1024 * 1024))
    with retained.open(encoding="utf8", newline="") as handle:
        assignments = list(csv.DictReader(handle))
    lookup = {row["material_id"]: row for row in assignments}
    if len(lookup) != len(assignments) or "" in lookup:
        raise ValueError("Retained table has duplicate or missing IDs")
    results = {}
    with raw.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            mid = row["material_id"]
            if mid not in lookup:
                continue
            if mid in results:
                raise ValueError(f"Repeated source material ID {mid}")
            assignment = lookup[mid]
            try:
                structure = Structure.from_str(row["structure"], fmt="json")
            except (ValueError, TypeError, KeyError):
                result = {"status": "unresolved", "flags": "invalid_structure"}
            else:
                result = measure(
                    structure, assignment["A_element"], assignment["B_element"]
                )
            results[mid] = result
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        output = stage / "geometry.csv"
        counts = Counter()
        with output.open("w", encoding="utf8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            for assignment in assignments:
                mid = assignment["material_id"]
                result = results.get(
                    mid, {"status": "unresolved", "flags": "missing_source_id"}
                )
                counts[result["status"]] += 1
                keys = ("material_id", "A_element", "B_element")
                writer.writerow({**{k: assignment[k] for k in keys}, **result})
        metadata = dict(
            input_rows=len(assignments),
            status_counts=dict(counts),
            max_bo_angstrom=MAX_BO_ANGSTROM,
            max_ratio_to_nearest_bo=SHELL_RATIO,
            shell_policy="All oxygens within both limits, including periodic images.",
            network_screen="All B six-coordinate, all O two-B, single O per B pair, "
            "one B framework generating all three cell translations.",
            distance_weighting="Pooled B-O bonds, population deviation (angstrom).",
            angle_weighting="One angle per doubly B-bonded oxygen, in degrees.",
            tilt_proxy="(180 - mean B-O-B angle)/2, in degrees; blank if no bridges.",
            versions={name: version(name) for name in ("pymatgen", "numpy")},
            raw_sha256=raw_digest,
            retained_sha256=retained_digest,
            geometry_sha256=sha256(output),
            module_sha256=sha256(Path(__file__)),
        )
        (stage / "geometry_metadata.json").write_text(json.dumps(metadata, indent=2))
        stage.rename(destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ingestion_run", "descriptor_run", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report = run(args.ingestion_run, args.descriptor_run, args.destination)
    print(json.dumps(report["status_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
