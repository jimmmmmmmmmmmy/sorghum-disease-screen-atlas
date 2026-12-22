#!/usr/bin/env python3
"""Execute the analysis notebooks and verify their reported results."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

from build_recurrent_registry import build as build_registry, reader_view
from validate_release import validate


NOTEBOOKS = (
    "01_data_overview.ipynb",
    "02_manuscript_analyses.ipynb",
)


def execute_notebook(
    notebook_path: Path,
    executed_path: Path,
    package_root: Path,
    output_dir: Path,
) -> None:
    """Execute one notebook with the current Python interpreter."""

    with tempfile.TemporaryDirectory(prefix="atlas_kernel_") as temporary:
        temporary_path = Path(temporary)
        kernel_name = "sorghum-atlas"
        kernel_directory = temporary_path / "kernels" / kernel_name
        kernel_directory.mkdir(parents=True)
        (kernel_directory / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    "display_name": "Python 3 (Sorghum Atlas)",
                    "language": "python",
                }
            ),
            encoding="utf-8",
        )

        previous = {
            name: os.environ.get(name)
            for name in ("JUPYTER_PATH", "ATLAS_PACKAGE_ROOT", "ATLAS_OUTPUT_DIR")
        }
        try:
            existing_jupyter_path = previous["JUPYTER_PATH"]
            os.environ["JUPYTER_PATH"] = (
                str(temporary_path)
                if not existing_jupyter_path
                else os.pathsep.join((str(temporary_path), existing_jupyter_path))
            )
            os.environ["ATLAS_PACKAGE_ROOT"] = str(package_root)
            os.environ["ATLAS_OUTPUT_DIR"] = str(output_dir)

            notebook = nbformat.read(notebook_path, as_version=4)
            client = NotebookClient(
                notebook,
                timeout=900,
                kernel_name=kernel_name,
                allow_errors=False,
            )
            client.execute(cwd=str(notebook_path.parent))
            for cell in notebook.cells:
                cell.metadata.pop("execution", None)
            nbformat.write(notebook, executed_path)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def locate(package_root: Path, filename: str) -> Path:
    candidates = [
        package_root / "data" / "analysis_inputs" / filename,
        package_root / "reproducibility" / "data" / "analysis_inputs" / filename,
        package_root / filename,
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) == 1:
        return found[0]
    if not found:
        searched = "\n  ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not find {filename}. Searched:\n  {searched}")
    raise ValueError(f"Found multiple copies of {filename}: {found}")


def canonical_registry(package_root: Path) -> Path | None:
    candidates = [
        package_root
        / "reproducibility"
        / "data"
        / "aggregate_data"
        / "Recurrent_Candidate_Registry.csv",
        package_root / "data" / "derived_registry" / "Recurrent_Candidate_Registry.csv",
        package_root
        / "reproducibility"
        / "data"
        / "derived_registry"
        / "Recurrent_Candidate_Registry.csv",
        package_root / "Recurrent_Candidate_Registry.csv",
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Found multiple registries for candidates identified repeatedly: {found}"
        )
    return found[0] if found else None


def reader_registry(package_root: Path) -> Path | None:
    path = package_root / "supplement" / "Recurrent_Candidate_Registry.csv"
    return path if path.is_file() else None


def optional_registry_memberships(package_root: Path) -> Path | None:
    candidates = [
        package_root
        / "reproducibility"
        / "data"
        / "analysis_inputs"
        / "Recurrent_Candidate_Qualifying_Memberships.csv",
        package_root / "data" / "analysis_inputs" / "Recurrent_Candidate_Qualifying_Memberships.csv",
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Found multiple files containing observations of qualifying candidates: {found}"
        )
    return found[0] if found else None


def optional_registry_citations(package_root: Path) -> Path | None:
    candidates = [
        package_root / "supplement" / "Recurrent_Candidate_Source_Citations.csv",
        package_root / "Recurrent_Candidate_Source_Citations.csv",
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Found multiple source-citation files for candidates identified repeatedly: {found}"
        )
    return found[0] if found else None



N_PERMUTATIONS = 10_000
SEED = 20_260_714
CHUNK_SIZE = 500


def _check_design(design: pd.DataFrame) -> None:
    if design.duplicated(["analysis_identity_id", "evidence_set_id"]).any():
        raise ValueError("Duplicate accession-by-screen rows found")
    if not design["candidate_selected"].isin([0, 1]).all():
        raise ValueError("candidate_selected must be binary (0 or 1)")


def observed_counts(design: pd.DataFrame) -> dict[str, object]:
    _check_design(design)
    by_id = design.groupby("analysis_identity_id").agg(
        opp=("evidence_set_id", "nunique"),
        sel=("candidate_selected", "sum"),
    )
    eligible = by_id[by_id["opp"] >= 2]
    once = int((eligible["sel"] == 1).sum())
    repeated = int((eligible["sel"] >= 2).sum())
    candidates = once + repeated
    return {
        "screens": int(design["evidence_set_id"].nunique()),
        "assessed_ge2": int(len(eligible)),
        "candidates": candidates,
        "once": once,
        "repeated": repeated,
        "obs_frac": repeated / candidates if candidates else float("nan"),
    }


def permute_design(
    design: pd.DataFrame,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    _check_design(design)
    ids = sorted(set(design["analysis_identity_id"]))
    index_map = {acc: idx for idx, acc in enumerate(ids)}
    opp = design.groupby("analysis_identity_id").size()
    included = np.array([opp[acc] >= 2 for acc in ids])

    screen_sets = []
    for sid, group in design.groupby("evidence_set_id", sort=True):
        assessed_idx = np.sort(
            np.array([index_map[a] for a in group["analysis_identity_id"]], dtype=np.int32)
        )
        screen_sets.append((sid, assessed_idx, int(group["candidate_selected"].sum())))

    rng = np.random.default_rng(seed)
    once_chunks: list[np.ndarray] = []
    rep_chunks: list[np.ndarray] = []
    for start in range(0, n_permutations, chunk_size):
        size = min(chunk_size, n_permutations - start)
        counts = np.zeros((size, len(ids)), dtype=np.int16)
        rows = np.arange(size)[:, None]
        for _, assessed_idx, k in screen_sets:
            if k == 0:
                continue
            if k == len(assessed_idx):
                counts[:, assessed_idx] += 1
                continue
            rand_vals = rng.random((size, len(assessed_idx)))
            cols = np.argpartition(rand_vals, k - 1, axis=1)[:, :k]
            chosen = assessed_idx[cols]
            np.add.at(counts, (rows, chosen), 1)
        eligible = counts[:, included]
        once_chunks.append(np.count_nonzero(eligible == 1, axis=1))
        rep_chunks.append(np.count_nonzero(eligible >= 2, axis=1))
    return {"once": np.concatenate(once_chunks), "rep": np.concatenate(rep_chunks)}


def summarize_permutations(
    obs_rep: int, obs_any: int, perm_rep: np.ndarray, perm_once: np.ndarray
) -> dict[str, object]:
    totals = (perm_rep + perm_once).astype(np.int64)
    valid = totals > 0
    if obs_any == 0 or valid.sum() == 0:
        return {
            "obs_pct": float("nan"),
            "perm_median_pct": float("nan"),
            "lo95_pct": float("nan"),
            "hi95_pct": float("nan"),
            "excess_pp": float("nan"),
            "p_two_sided": float("nan"),
            "n_undefined_perms": int((~valid).sum()),
        }
    pr = perm_rep[valid].astype(np.int64)
    pt = totals[valid]
    pf = pr / pt
    obs_frac = obs_rep / obs_any
    n_valid = int(valid.sum())
    lo = (int(np.count_nonzero(pr * obs_any <= obs_rep * pt)) + 1) / (n_valid + 1)
    hi = (int(np.count_nonzero(pr * obs_any >= obs_rep * pt)) + 1) / (n_valid + 1)
    return {
        "obs_pct": 100.0 * obs_frac,
        "perm_median_pct": 100.0 * float(np.median(pf)),
        "lo95_pct": 100.0 * float(np.quantile(pf, 0.025)),
        "hi95_pct": 100.0 * float(np.quantile(pf, 0.975)),
        "excess_pp": 100.0 * (obs_frac - float(np.median(pf))),
        "p_two_sided": min(1.0, 2.0 * min(lo, hi)),
        "n_undefined_perms": int((~valid).sum()),
    }


def run_analysis(design: pd.DataFrame, analysis_id: str) -> dict[str, object]:
    obs = observed_counts(design)
    if obs["candidates"] == 0 or obs["assessed_ge2"] == 0:
        return {
            "analysis_id": analysis_id,
            **obs,
            "note": "no candidate assessed in at least two screens",
        }
    perm = permute_design(design)
    summary = summarize_permutations(
        int(obs["repeated"]), int(obs["candidates"]), perm["rep"], perm["once"]
    )
    return {"analysis_id": analysis_id, **obs, **summary}


def build_screen_clusters(
    screens: list[str], assessed_by_screen: dict[str, set[str]], theta: float
) -> list[list[str]]:
    parent = {s: s for s in screens}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in itertools.combinations(screens, 2):
        shared = len(assessed_by_screen[a] & assessed_by_screen[b])
        if shared and shared / min(len(assessed_by_screen[a]), len(assessed_by_screen[b])) >= theta:
            parent[find(a)] = find(b)

    components: dict[str, list[str]] = {}
    for screen in screens:
        components.setdefault(find(screen), []).append(screen)
    return sorted(components.values(), key=lambda c: (-len(c), c[0]))


def run_sensitivity_analyses(repo_root: Path, output_dir: Path) -> None:
    data_dir = repo_root / "reproducibility" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    design = pd.read_csv(
        data_dir / "analysis_inputs" / "Recurrence_Analysis_Matrix_Anonymous.csv",
        dtype={"analysis_identity_id": str, "evidence_set_id": str},
    )
    design["candidate_selected"] = design["candidate_selected"].astype(np.int8)
    design = design.sort_values(["analysis_identity_id", "evidence_set_id"]).reset_index(drop=True)

    # Verify parity with the shipped primary permutation results
    base = run_analysis(design, "primary_baseline")
    ref = pd.read_csv(data_dir / "aggregate_data" / "Repeated_Identification_Summary.csv").iloc[0]
    if base["repeated"] != 171 or base["candidates"] != 612:
        raise ValueError(f"Primary baseline mismatch: {base}")
    if abs(float(base["perm_median_pct"]) / 100.0 - float(ref["Permutation median"])) >= 1e-12:
        raise ValueError("Primary permutation median does not match aggregate summary")

    # Screen-exclusion sensitivity analyses using Table S6 metadata
    s6 = pd.read_csv(data_dir / "supplementary_tables" / "Table_S6_Experiments_and_Assays.csv")
    g6 = (
        s6.groupby("Independent screen identifier")
        .agg(
            roles=("Study roles", lambda x: " || ".join(sorted(set(x.dropna().astype(str))))),
            role_in_analysis=(
                "Role in the analysis",
                lambda x: " || ".join(sorted(set(x.dropna().astype(str)))),
            ),
        )
    )
    screens = sorted(design["evidence_set_id"].unique())

    def exclude_narrow(sid: str) -> bool:
        text = str(g6.loc[sid, "role_in_analysis"]).lower()
        return any(
            kw in text
            for kw in ("selected subset", "subset selected by outcome", "selected follow-up")
        )

    def exclude_broad(sid: str) -> bool:
        roles = str(g6.loc[sid, "roles"]).lower()
        ria = str(g6.loc[sid, "role_in_analysis"]).lower()
        return (
            exclude_narrow(sid)
            or any(
                kw in roles
                for kw in ("selected by outcome", "selected for favorable disease response")
            )
            or any(kw in ria for kw in ("designed hybrid trial", "pooled means"))
        )

    exclusion_rows = []
    for label, predicate in (
        ("excluding_outcome_selected_screens_narrow", exclude_narrow),
        ("excluding_outcome_selected_screens_broad", exclude_broad),
    ):
        excluded = [s for s in screens if predicate(s)]
        row = run_analysis(design[~design["evidence_set_id"].isin(excluded)].copy(), label)
        row["n_excluded"] = len(excluded)
        row["excluded_screens"] = " ; ".join(excluded)
        exclusion_rows.append(row)

    girma = [s for s in screens if "girma_ethiopian_head_smut" in s]
    girma_row = run_analysis(
        design[~design["evidence_set_id"].isin(girma)].copy(), "excluding_girma_head_smut"
    )
    girma_row["n_excluded"] = len(girma)
    girma_row["excluded_screens"] = " ; ".join(girma)
    exclusion_rows.append(girma_row)
    pd.DataFrame(exclusion_rows).to_csv(output_dir / "screen_exclusion_sensitivity.csv", index=False)

    # Screen-cluster sensitivity analyses (overlap thresholds 0.25, 0.50, 0.75)
    assessed_by_screen = {
        sid: set(group["analysis_identity_id"]) for sid, group in design.groupby("evidence_set_id")
    }
    cluster_rows = []
    split_rows = []
    loco_rows = []
    for theta in (0.25, 0.50, 0.75):
        clusters = build_screen_clusters(screens, assessed_by_screen, theta)
        cluster_map = {s: f"C{idx + 1:02d}" for idx, comp in enumerate(clusters) for s in comp}
        clustered = design.copy()
        clustered["cluster"] = clustered["evidence_set_id"].map(cluster_map)

        collapsed = (
            clustered.groupby(["analysis_identity_id", "cluster"], as_index=False)["candidate_selected"]
            .max()
            .rename(columns={"cluster": "evidence_set_id"})
        )
        row_or = run_analysis(collapsed, f"cluster_collapse_theta{theta:.2f}")
        row_or["overlap_threshold"] = theta
        row_or["clusters"] = len(clusters)
        row_or["multi_screen_clusters"] = sum(len(c) > 1 for c in clusters)
        cluster_rows.append(row_or)

        rep_screens = [min(c, key=lambda s: (-len(assessed_by_screen[s]), s)) for c in clusters]
        row_rep = run_analysis(
            design[design["evidence_set_id"].isin(rep_screens)].copy(),
            f"cluster_representative_theta_{theta:.2f}",
        )
        row_rep["overlap_threshold"] = theta
        row_rep["clusters"] = len(clusters)
        cluster_rows.append(row_rep)

        selected = clustered[clustered["candidate_selected"] == 1]
        by_acc = selected.groupby("analysis_identity_id").agg(
            screens=("evidence_set_id", "nunique"),
            clusters=("cluster", "nunique"),
        )
        elig = clustered.groupby("analysis_identity_id")["evidence_set_id"].nunique()
        by_acc = by_acc.loc[by_acc.index.intersection(elig[elig >= 2].index)]
        repeated = by_acc[by_acc["screens"] >= 2]
        split_rows.append(
            {
                "overlap_threshold": theta,
                "clusters": len(clusters),
                "repeated_total": int(len(repeated)),
                "cross_cluster": int((repeated["clusters"] >= 2).sum()),
                "within_cluster_only": int((repeated["clusters"] == 1).sum()),
            }
        )

        if theta == 0.50:
            pd.DataFrame(
                [
                    {
                        "cluster": f"C{idx + 1:02d}",
                        "screen_id": sid,
                        "is_representative": sid in rep_screens,
                    }
                    for idx, comp in enumerate(clusters)
                    for sid in comp
                ]
            ).to_csv(output_dir / "cluster_membership_theta0.50.csv", index=False)

            for idx, comp in enumerate(clusters):
                if len(comp) == len(screens):
                    continue
                row_loco = run_analysis(
                    design[~design["evidence_set_id"].isin(comp)].copy(),
                    f"leave_out_C{idx + 1:02d}",
                )
                row_loco["dropped_screens"] = len(comp)
                loco_rows.append(row_loco)

    pd.DataFrame(cluster_rows).to_csv(output_dir / "cluster_collapse_permutation.csv", index=False)
    pd.DataFrame(split_rows).to_csv(output_dir / "within_vs_cross_cluster_split.csv", index=False)
    pd.DataFrame(loco_rows).to_csv(output_dir / "leave_one_cluster_out_theta0.50.csv", index=False)



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    recurrence_input = locate(package_root, "Recurrence_Analysis_Matrix_Anonymous.csv")
    fixed_margin_input = locate(package_root, "Fixed_Margin_Comparison_Blocks.csv")
    registry = canonical_registry(package_root)
    released_reader_registry = reader_registry(package_root)
    registry_memberships = optional_registry_memberships(package_root)
    registry_citations = optional_registry_citations(package_root)

    code_dir = Path(__file__).resolve().parent
    for notebook_name in NOTEBOOKS:
        notebook_path = code_dir / notebook_name
        if not notebook_path.is_file():
            raise FileNotFoundError(f"Required notebook is absent: {notebook_path}")
        executed_path = output_dir / notebook_name.replace(
            ".ipynb", ".executed.ipynb"
        )
        execute_notebook(
            notebook_path,
            executed_path,
            package_root,
            output_dir,
        )
    if registry is not None and registry_memberships is not None:
        if registry_citations is None:
            raise FileNotFoundError(
                "Observations of qualifying candidates require the source-citation table"
            )
        rebuilt = build_registry(registry_memberships, registry_citations)
        rebuilt_path = output_dir / "reconstructed_recurrent_candidate_registry.csv"
        rebuilt.to_csv(rebuilt_path, index=False)
        canonical = pd.read_csv(registry, dtype=str, keep_default_na=False)
        comparison_columns = [
            "canonical_identity_key",
            "normalized_accession_or_line_id",
            "recurrence_pattern",
            "qualifying_evidence_set_n",
            "qualifying_evidence_set_ids",
            "disease_categories",
            "same_disease_recurrence_categories",
            "source_ids",
        ]
        canonical_core = canonical[comparison_columns].sort_values(
            "canonical_identity_key"
        ).reset_index(drop=True)
        rebuilt_core = rebuilt[comparison_columns].astype(str).sort_values(
            "canonical_identity_key"
        ).reset_index(drop=True)
        if not canonical_core.equals(rebuilt_core):
            raise AssertionError(
                "Reconstructed and released detailed registries differ"
            )
        rebuilt_reader = reader_view(rebuilt)
        rebuilt_reader_path = (
            output_dir / "reconstructed_recurrent_candidate_registry_for_readers.csv"
        )
        rebuilt_reader.to_csv(rebuilt_reader_path, index=False)
        if released_reader_registry is None:
            raise FileNotFoundError(
                "Expected supplementary registry for candidates identified repeatedly"
            )
        released_reader = pd.read_csv(
            released_reader_registry, dtype=str, keep_default_na=False
        )
        rebuilt_reader_text = rebuilt_reader.astype(str)
        if not released_reader.equals(rebuilt_reader_text):
            raise AssertionError(
                "Reconstructed and released supplementary candidate tables differ"
            )
    run_sensitivity_analyses(package_root, output_dir / "sensitivity_analyses")
    validation = validate(
        recurrence_input,
        fixed_margin_input,
        output_dir,
        registry,
        registry_memberships,
        package_root,
    )
    (output_dir / "analysis_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(validation, sort_keys=True))
    return 0 if validation["validation_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
