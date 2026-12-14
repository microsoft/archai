# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os

import pytest
import yaml

from archai.common.config import Config


def test_config():
    # Asserts that it can load keys from a YAML file
    config_filepath = "config.yaml"
    with open(config_filepath, "w") as f:
        f.write("test_key: test_value")

    config = Config(config_filepath=config_filepath)
    assert config["test_key"] == "test_value"

    os.remove(config_filepath)


def test_included_yaml_is_data_only(tmp_path):
    (tmp_path / "defaults.yaml").write_text("value: !!python/tuple [1, 2]")
    config = tmp_path / "config.yaml"
    config.write_text("__include__: defaults.yaml")
    with pytest.raises(yaml.constructor.ConstructorError):
        Config(str(config))
