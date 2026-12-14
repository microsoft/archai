# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import yaml
from glob import glob
from shutil import copyfile
from archai.common.config import Config
from archai.common.store import ArchaiStore
from azure.core.exceptions import ResourceNotFoundError
from azure.ai.ml.entities import AzureBlobDatastore
import archai.common.azureml_helper as aml_helper
from archai.discrete_search.api.archai_model import ArchaiModel


def configure_store(aml_config: Config, blob_container_name: str = None) -> ArchaiStore:
    if blob_container_name is None:
        blob_container_name = aml_config.get('blob_container_name', 'models')
    experiment_name = aml_config.get('experiment_name', 'facesynthetics')
    partition_key = aml_config.get('partition_key', 'main')
    return ArchaiStore(aml_config['storage_account_name'], credential=aml_helper.job_credential(),
                       blob_container_name=blob_container_name, table_name=experiment_name, partition_key=partition_key)


def save_job_config(config, path):
    fields = ('storage_account_name', 'blob_container_name', 'experiment_name', 'partition_key',
              'subscription_id', 'resource_group', 'workspace_name', 'timeout', 'training_cluster',
              'environment_name', 'datastore_path', 'results_path')
    aml = config['aml'].to_dict()
    job = {'aml': {key: aml[key] for key in fields if key in aml},
           'search': config['search'].to_dict(), 'training': config['training'].to_dict()}
    with open(path, 'w') as f:
        yaml.safe_dump(job, f, sort_keys=False)


def register_datastore(ml_client, data_store_name, blob_container_name, storage_account_name, experiment_name):
    try:
        model_store = ml_client.datastores.get(data_store_name)
        if model_store.container_name != blob_container_name or model_store.account_name != storage_account_name:
            raise ValueError(f'Datastore {data_store_name} points to a different account or container')
    except ResourceNotFoundError:
        model_store = AzureBlobDatastore(
            name=data_store_name,
            description="Datastore pointing to a blob container.",
            account_name=storage_account_name,
            container_name=blob_container_name,
        )
        ml_client.create_or_update(model_store)
    return f'azureml://datastores/{data_store_name}/paths/{experiment_name}'


def create_cluster(ml_client, config, key):
    section = config[key]
    compute_name = section['name']
    size = section['size']
    location = section['location']
    max_instances = section.get('max_instances', 1)
    aml_helper.create_compute_cluster(ml_client, compute_name, size=size, location=location, max_instances=max_instances)
    return compute_name


def copy_code_folder(src_dir, target_dir):
    """ Copies the code folder into a separate folder.  This is needed otherwise the pipeline will fail with
    UserError: The code snapshot was modified in blob storage, which could indicate tampering.
    If this was unintended, you can create a new snapshot for the run. To do so, edit any
    content in the local source directory and resubmit the run.
    """
    os.makedirs(target_dir, exist_ok=True)
    for path in glob(os.path.join(src_dir, '*.py')):
        file = os.path.basename(path)
        print(f"copying source file : {file} to {target_dir}")
        copyfile(path, os.path.join(target_dir, file))
    for name in os.listdir(src_dir):
        path = os.path.join(src_dir, name)
        if os.path.isdir(path):
            copy_code_folder(path, os.path.join(target_dir, name))


def get_valid_arch_id(arch: ArchaiModel):
    # bug in azure ml sdk requires blob store folder names not begin with digits, so we prefix with 'id_'
    return f'id_{arch.archid}'
