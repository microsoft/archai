# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""JSON export helpers for discrete search results.

These helpers complement `SearchResults` by allowing the outcome of any
search algorithm to be persisted as a machine-readable JSON file, making
search results easier to store, compare and share across runs.
"""

import json
import os
from typing import Any, Dict, List

from archai.discrete_search.api.archai_model import ArchaiModel
from archai.discrete_search.api.search_results import SearchResults


def _to_json_serializable(value: Any) -> Any:
    """Convert a value to a JSON-serializable representation.

    Args:
        value: Value to be converted.

    Returns:
        A JSON-serializable representation of `value`. Values that are already
        JSON-serializable are returned unchanged, while values that cannot be
        serialized are returned as their string representation.
    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)

    return value


def search_results_to_json_dict(search_results: SearchResults) -> Dict[str, Any]:
    """Convert search results to a JSON-serializable dictionary.

    The returned document contains the names of the recorded objectives and
    one record per evaluated model, in the same order as
    `search_results.models`. Each record contains the model's `archid`, its
    metadata dictionary and its recorded value for every objective. Values
    that are not JSON-serializable are converted to their string
    representation.

    Args:
        search_results: Search results to be converted. Only the `models` and
            `evaluation_values` attributes are read, where `evaluation_values`
            maps each objective name to a list of values, one per model.

    Returns:
        JSON-serializable dictionary with the search results.
    """

    records: List[Dict[str, Any]] = []

    for i, model in enumerate(search_results.models):
        assert isinstance(model, ArchaiModel), f"`models[{i}]` must be an `ArchaiModel` instance."

        records.append(
            {
                "archid": model.archid,
                "metadata": {
                    key: _to_json_serializable(value) for key, value in model.metadata.items()
                },
                "objective_values": {
                    objective: _to_json_serializable(values[i])
                    for objective, values in search_results.evaluation_values.items()
                },
            }
        )

    return {
        "objectives": list(search_results.evaluation_values.keys()),
        "results": records,
    }


def export_search_results_to_json(search_results: SearchResults, path: str) -> None:
    """Export search results to a JSON file.

    Writes the document produced by `search_results_to_json_dict` to `path`,
    creating parent directories if they do not exist. The export is opt-in:
    no file is written unless this function is called explicitly.

    Args:
        search_results: Search results to be exported.
        path: Path to the output JSON file.
    """

    document = search_results_to_json_dict(search_results)

    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=2)
