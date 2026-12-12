# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from typing import Any, Dict, List

import pytest

from archai.discrete_search.api.archai_model import ArchaiModel
from archai.discrete_search.api.search_results_export import (
    export_search_results_to_json,
    search_results_to_json_dict,
)


class UnserializableArtifact:
    """Object without a native JSON representation."""

    def __repr__(self) -> str:
        return "<unserializable-artifact>"


class StubSearchResults:
    """Minimal stand-in for `SearchResults`.

    Exposes exactly the attributes read by the export helpers (`models` and
    `evaluation_values`), keeping the tests focused on the export behavior
    without depending on the `SearchResults` constructor.
    """

    def __init__(self, models: List[ArchaiModel], evaluation_values: Dict[str, List[Any]]) -> None:
        self.models = models
        self.evaluation_values = evaluation_values


@pytest.fixture
def models() -> List[ArchaiModel]:
    return [
        ArchaiModel(
            arch={"id": 0},
            archid="arch_0",
            metadata={"dataset": "wik-103", "seed": 10, "layers": [2, 4]},
        ),
        ArchaiModel(arch={"id": 1}, archid="arch_1", metadata={"dataset": "wik-103", "seed": 20}),
        ArchaiModel(arch={"id": 2}, archid="arch_2", metadata={"dataset": "wik-103", "seed": 30}),
    ]


@pytest.fixture
def evaluation_values() -> Dict[str, List[Any]]:
    return {"accuracy": [0.1, 0.5, 0.9], "latency": [80.0, 40.0, 20.0]}


@pytest.fixture
def search_results(models, evaluation_values) -> StubSearchResults:
    return StubSearchResults(models, evaluation_values)


def _load_exported(path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_export_to_json_round_trip(tmp_path, search_results):
    output_path = tmp_path / "results.json"
    export_search_results_to_json(search_results, str(output_path))

    document = _load_exported(output_path)
    assert document["objectives"] == ["accuracy", "latency"]
    assert len(document["results"]) == len(search_results.models)

    for i, record in enumerate(document["results"]):
        model = search_results.models[i]
        assert record["archid"] == model.archid
        assert record["metadata"] == model.metadata

        for objective, values in search_results.evaluation_values.items():
            assert record["objective_values"][objective] == values[i]


def test_export_to_json_preserves_model_order(tmp_path, search_results):
    output_path = tmp_path / "results.json"
    export_search_results_to_json(search_results, str(output_path))

    document = _load_exported(output_path)
    assert [record["archid"] for record in document["results"]] == ["arch_0", "arch_1", "arch_2"]


def test_export_to_json_keeps_serializable_containers(tmp_path, search_results):
    output_path = tmp_path / "results.json"
    export_search_results_to_json(search_results, str(output_path))

    document = _load_exported(output_path)
    assert document["results"][0]["metadata"]["layers"] == [2, 4]


def test_export_to_json_does_not_mutate_results(tmp_path, search_results):
    archids_before = [model.archid for model in search_results.models]
    metadata_before = [dict(model.metadata) for model in search_results.models]
    values_before = {name: list(values) for name, values in search_results.evaluation_values.items()}

    output_path = tmp_path / "results.json"
    export_search_results_to_json(search_results, str(output_path))

    assert [model.archid for model in search_results.models] == archids_before
    assert [dict(model.metadata) for model in search_results.models] == metadata_before
    assert {
        name: list(values) for name, values in search_results.evaluation_values.items()
    } == values_before


def test_export_to_json_serializes_non_serializable_metadata(tmp_path):
    artifact = UnserializableArtifact()
    model = ArchaiModel(arch=None, archid="arch_0", metadata={"dataset": "ptb", "artifact": artifact})
    results = StubSearchResults([model], {"accuracy": [0.42]})

    output_path = tmp_path / "results.json"
    export_search_results_to_json(results, str(output_path))

    document = _load_exported(output_path)
    record = document["results"][0]
    assert record["archid"] == "arch_0"
    assert record["metadata"]["dataset"] == "ptb"
    assert record["metadata"]["artifact"] == str(artifact)
    assert record["objective_values"]["accuracy"] == 0.42


def test_export_to_json_with_empty_results(tmp_path):
    results = StubSearchResults([], {})

    output_path = tmp_path / "results.json"
    export_search_results_to_json(results, str(output_path))

    assert _load_exported(output_path) == {"objectives": [], "results": []}


def test_export_to_json_creates_parent_directories(tmp_path, search_results):
    output_path = tmp_path / "nested" / "results.json"
    export_search_results_to_json(search_results, str(output_path))

    document = _load_exported(output_path)
    assert [record["archid"] for record in document["results"]] == ["arch_0", "arch_1", "arch_2"]


def test_search_results_to_json_dict_matches_exported_document(search_results):
    document = search_results_to_json_dict(search_results)

    assert document["objectives"] == ["accuracy", "latency"]
    assert document["results"][1]["archid"] == "arch_1"
    assert document["results"][1]["objective_values"] == {"accuracy": 0.5, "latency": 40.0}

    # The returned document must be directly JSON-serializable.
    assert json.loads(json.dumps(document)) == document
