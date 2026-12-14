# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
import shlex
from archai.common.azureml_helper import WORKSPACE_FIELDS
from azure.ai.ml import command
from azure.ai.ml import Input, Output
from azure.ai.ml.entities import UserIdentityConfiguration


def workspace_args(config):
    return shlex.join(['--workspace', *(config[key] for key in WORKSPACE_FIELDS)])


def make_train_model_command(output_path, code_dir, environment_name, id,
                             storage_account_name,
                             archid, training_epochs, save_models):
    """ This is a parametrized command for training a given model architecture.
    We will stamp these out to create a distributed training pipeline, with one
    command per model architecture that we need to train. """

    fixed_args = shlex.join(['--name', id, '--storage_account_name', storage_account_name,
                             '--model_params', archid, '--epochs', str(training_epochs)])

    if save_models:
        fixed_args += ' --save_models'

    # training is not deterministic, so we set is_deterministic=False which disables pipeline caching.
    # https://azureml-pipelines-doc-1p.azurewebsites.net/how_tos/ml_professionals/debugging/reuse_issue_debugging.html

    return command(
        name=f'train_{id}',
        display_name=f'train {id}',
        is_deterministic=False,
        inputs={
            "data": Input(type="uri_folder")
        },
        outputs={
            "results": Output(type="uri_folder", path=output_path, mode="rw_mount")
        },

        # The source folder of the component
        code=code_dir,
        environment=environment_name,
        identity=UserIdentityConfiguration(),
        command="""python3 train.py \
                --data_dir "${{inputs.data}}" \
                --output "${{outputs.results}}" """ + fixed_args
    )


def make_monitor_command(config, code_dir, results_uri, environment_name, metrics=(), timeout=3600):
    """ This command waits up to some timeout for all the given training jobs to complete
     and returns the validation accuracy results """

    fixed_args = workspace_args(config) + ' ' + shlex.join(['--timeout', str(timeout), '--metrics', ','.join(metrics)])

    # this node depends on training and is therefore also not deterministic, so we set is_deterministic=False
    # which disables pipeline caching.
    # https://azureml-pipelines-doc-1p.azurewebsites.net/how_tos/ml_professionals/debugging/reuse_issue_debugging.html

    # the --model_path input path here points to the folder that contains the "models.json" file listing
    # all the training jobs we are waiting on, it uses this to look up the status of those training jobs
    # in the ArchaiStore. It also writes an updated "models.json"
    # with the final validation accuracies reported by the training to the output results folder.
    return command(
        name="wait",
        display_name="Wait for training to complete",
        description="Waits for all distributed training jobs to complete.",
        is_deterministic=False,
        inputs={
            "models": Input(type="uri_folder"),
            "training_results": Input(type="uri_folder")
        },
        outputs={
            "results": Output(type="uri_folder", path=results_uri, mode="rw_mount")
        },
        code=code_dir,
        identity=UserIdentityConfiguration(),
        command="""python3 -m archai.common.monitor \
            --model_path "${{inputs.models}}" \
            --output "${{outputs.results}}" """ + fixed_args,
        environment=environment_name,
    )


def make_training_pipeline_command(description, config, code_dir, compute_cluster_name,
                                   datastore_uri, results_uri, experiment_name,
                                   environment_name, training_epochs, save_models):
    """ This command create an entirely new Azure ML pipeline for each parallel training run
    where it trains each of the models found in the "models.json" file in the given input
    models folder.  The training_pipeline.py script uses the above make_train_model_command
    for each model found. """

    fixed_args = workspace_args(config) + ' ' + shlex.join([
        '--description', description, '--compute_cluster_name', compute_cluster_name,
        '--experiment_name', experiment_name, '--environment_name', environment_name,
        '--datastore_uri', datastore_uri, '--results_uri', results_uri, '--epochs', str(training_epochs)
    ])
    if save_models:
        fixed_args += ' --save_models'

    # training is not deterministic, so we set is_deterministic=False which disables pipeline caching.
    # https://azureml-pipelines-doc-1p.azurewebsites.net/how_tos/ml_professionals/debugging/reuse_issue_debugging.html

    return command(
        name="training",
        display_name=f'Start {description}',
        description="Starts a separate pipeline to do parallel partial training of a given set of models.",
        is_deterministic=False,
        inputs={
            "models": Input(type="uri_folder", path=results_uri),
            "data": Input(type="uri_folder")
        },
        outputs={
            "results": Output(type="uri_folder", path=results_uri, mode="rw_mount")
        },
        code=code_dir,
        identity=UserIdentityConfiguration(),
        command="""python3 training_pipeline.py \
            --output_path "${{outputs.results}}" \
            --models_path "${{inputs.models}}"  """ + fixed_args,
        environment=environment_name,
    )
