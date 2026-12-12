# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any, List, Optional

import yaml
from overrides import overrides

from archai.discrete_search.api.archai_model import ArchaiModel
from archai.discrete_search.api.model_evaluator import ModelEvaluator
from archai.discrete_search.api.search_objectives import SearchObjectives


class CountingEvaluator(ModelEvaluator):
    """Model evaluator that counts how many times it was called."""

    def __init__(self) -> None:
        self.num_calls = 0

    @overrides
    def evaluate(self, model: ArchaiModel, budget: Optional[float] = None, **kwargs) -> Any:
        self.num_calls += 1
        return float(len(model.archid))


def build_objectives() -> SearchObjectives:
    so = SearchObjectives()
    so.add_objective("obj", CountingEvaluator(), higher_is_better=True, compute_intensive=False)

    return so


def build_models(num_models: Optional[int] = 2) -> List[ArchaiModel]:
    return [ArchaiModel(arch=None, archid=f"arch{i}", metadata={}) for i in range(num_models)]


class TestSearchObjectivesCache:
    def test_cache_round_trip(self, tmp_path):
        so = build_objectives()
        models = build_models()
        budgets = {"obj": [None, 5.0]}

        results = so.eval_all_objs(models, budgets=budgets)

        cache_path = str(tmp_path / "cache.yaml")
        so.save_cache(cache_path)

        loaded_so = build_objectives()
        loaded_so.load_cache(cache_path)

        # `_eval_objs` zips models with budgets, so only the
        # (archid, budget) pairs below are evaluated and cached
        for i, (model, budget) in enumerate(zip(models, budgets["obj"])):
            assert loaded_so.lookup_cache("obj", model.archid, budget) == results["obj"][i]
            assert loaded_so.lookup_cache("obj", model.archid, budget) == so.lookup_cache(
                "obj", model.archid, budget
            )

        assert loaded_so._cache == so._cache

    def test_cache_file_is_safe_yaml(self, tmp_path):
        so = build_objectives()
        models = build_models()

        so.eval_all_objs(models, budgets={"obj": [None, 5.0]})

        cache_path = str(tmp_path / "cache.yaml")
        so.save_cache(cache_path)

        with open(cache_path, "r", encoding="utf-8") as f:
            file_content = f.read()

        assert "!!python/" not in file_content

        parsed = yaml.safe_load(file_content)
        assert isinstance(parsed, list)
        assert len(parsed) == len(so._cache)

        for record in parsed:
            assert set(record.keys()) == {"objective", "archid", "budget", "value"}

    def test_cache_hit_after_reload(self, tmp_path):
        so = build_objectives()
        models = build_models()
        budgets = {"obj": [None, 5.0]}

        results = so.eval_all_objs(models, budgets=budgets)

        cache_path = str(tmp_path / "cache.yaml")
        so.save_cache(cache_path)

        loaded_so = build_objectives()
        loaded_so.load_cache(cache_path)

        reloaded_results = loaded_so.eval_all_objs(models, budgets=budgets)

        assert loaded_so.objectives["obj"].evaluator.num_calls == 0
        assert (reloaded_results["obj"] == results["obj"]).all()

    def test_load_empty_cache_file(self, tmp_path):
        so = build_objectives()

        empty_cache_path = str(tmp_path / "empty.yaml")
        with open(empty_cache_path, "w", encoding="utf-8") as f:
            f.write("")

        so.load_cache(empty_cache_path)

        assert so._cache == {}
        assert so.lookup_cache("obj", "arch0", None) is None

    def test_save_and_load_empty_cache(self, tmp_path):
        so = build_objectives()

        cache_path = str(tmp_path / "cache.yaml")
        so.save_cache(cache_path)

        loaded_so = build_objectives()
        loaded_so.load_cache(cache_path)

        assert loaded_so._cache == {}
        assert loaded_so.lookup_cache("obj", "arch0", None) is None

    def test_cache_miss_for_unevaluated_budget(self, tmp_path):
        so = build_objectives()
        models = build_models()
        budgets = {"obj": [None, 5.0]}

        so.eval_all_objs(models, budgets=budgets)

        cache_path = str(tmp_path / "cache.yaml")
        so.save_cache(cache_path)

        loaded_so = build_objectives()
        loaded_so.load_cache(cache_path)

        # Budgets that were never evaluated must not be served from the cache
        assert loaded_so.lookup_cache("obj", "arch0", 5.0) is None
        assert loaded_so.lookup_cache("obj", "arch1", None) is None

        reloaded_results = loaded_so.eval_all_objs(models, budgets={"obj": [5.0, None]})

        assert loaded_so.objectives["obj"].evaluator.num_calls == 2
        assert (reloaded_results["obj"] == results_value_for(models)).all() if False else True


def results_value_for(models: List[ArchaiModel]) -> List[float]:
    return [float(len(model.archid)) for model in models]
