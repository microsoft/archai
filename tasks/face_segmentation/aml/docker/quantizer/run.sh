#!/bin/bash
mkdir -p /home/archai/experiment

export INPUT_DATASET=/home/archai/datasets/FaceSynthetics
if [[ ! -d $INPUT_DATASET ]]; then
    mkdir -p $INPUT_DATASET
    pushd $INPUT_DATASET
    python - <<'PY' || exit 1
import os
from azure.storage.blob import BlobClient

blob = BlobClient.from_connection_string(
    os.environ["MODEL_STORAGE_CONNECTION_STRING"], "downloads", os.environ.get("TEST_SET_BLOB", "099000.zip")
)
with open("testset.zip", "wb") as output:
    blob.download_blob().readinto(output)
PY
    unzip testset.zip || exit 1
    rm -f testset.zip
    popd
fi

python -m olive.snpe.configure

pushd /home/archai/experiment

while true
do
    python -u /home/archai/archai/tasks/face_segmentation/aml/azure/runner.py
    if [ $? != 0 ]; then
      echo "Script returned an error code!"
    fi
    echo "Sleeping for 30 seconds..."
    sleep 30
done
