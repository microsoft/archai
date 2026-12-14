# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import pytest
import yaml

from archai.common import utils
from archai.supergraph.nas.model_desc import CellType, ModelDesc
from archai.supergraph.utils.metrics import Metrics


class A:
    def __init__(self):
        self.a1 = 3.14


class B:
    def __init__(self):
        self.a = A()
        self.i = 3
        self.s = "eeee"
        self.d = {"k": {"kk": 5}}


def test_state_dict():
    b = B()

    sd = utils.state_dict(b)

    b.a.a1 = 0.0
    b.i = 0
    b.s = ""
    b.d = {"0": 0}

    utils.load_state_dict(b, sd)

    b0 = B()
    assert utils.deep_comp(b, b0)


def test_state_rejects_unknown_record_types():
    with pytest.raises(ValueError, match="Unsupported state type"):
        utils.load_state_dict(B(), {"yaml": "__archai_type__: B\nnew: {__archai_type__: Other}"})


def test_metrics_restore_nested_records_without_replacing_runtime():
    metrics = Metrics("train", None)
    epoch = metrics.run_metrics.add_epoch()
    epoch.loss.update(2.5)
    runtime = object()
    restored = Metrics("train", runtime)
    restored.load_state_dict(metrics.state_dict())
    assert restored.cur_epoch().loss.avg == 2.5
    assert restored._apex is runtime


@pytest.mark.parametrize("path", sorted((Path(__file__).parents[2] / "confs/darts_models").glob("*.yaml")))
def test_darts_templates_round_trip_as_data(path, tmp_path):
    model = ModelDesc.load(str(path))
    assert model.cell_type_count(CellType.Reduction) == 2
    filename = str(tmp_path / "model.yaml")
    model.save(filename, save_trainables=True)
    yaml.safe_load(Path(filename).read_text())
    restored = ModelDesc.load(filename, load_trainables=True)
    assert restored.state_dict() == model.state_dict()
    original_op = model.cell_descs()[0].nodes()[0].edges[0].op_desc
    assert restored.cell_descs()[0].nodes()[0].edges[0].op_desc.name == original_op.name
