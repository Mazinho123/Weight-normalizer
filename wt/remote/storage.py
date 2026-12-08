"""Private, workspace-scoped S3 objects on an operator-owned bucket."""

import hashlib
import math
import re
import shutil
from pathlib import Path

import boto3
import requests
from botocore.config import Config
from huggingface_hub import HfApi, hf_hub_url

from wt.planner.rules import QUANT_RATIOS

ROOT = "wt-workspaces/"
GIB = 1024**3
WEIGHT = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")
AUXILIARY = {
    "config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
    "generation_config.json", "model.safetensors.index.json", "chat_template.jinja",
}


def s3_client():
    return boto3.client("s3", config=Config(signature_version="s3v4"))


def resolve_source(repo, revision):
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False, timeout=20)
    if info.private or info.gated:
        raise ValueError("Choose a public, ungated model.")
    files = {}
    for item in info.siblings:
        if item.rfilename in AUXILIARY or WEIGHT.fullmatch(item.rfilename):
            if item.size is None or item.size < 0:
                raise ValueError("The Hub is missing file sizes for this revision.")
            files[item.rfilename] = item.size
    if "config.json" not in files or not any(WEIGHT.fullmatch(name) for name in files):
        raise ValueError("Expected a root config.json and standard SafeTensors model weights.")
    if not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("Could not resolve an immutable Hub revision.")
    return {"repo": repo, "revision": info.sha, "files": files}


def source_prefix(workspace, source):
    return f"{ROOT}{workspace}/sources/{source['repo']}/{source['revision']}/"


def artifact_key(workspace, job):
    return f"{ROOT}{workspace}/builds/{job}/model.gguf"


def objects(s3, bucket, prefix):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        yield from page.get("Contents", [])


def estimate(s3, bucket, workspace, source, quant):
    prefix = source_prefix(workspace["id"], source)
    stored = {obj["Key"]: obj["Size"] for obj in objects(s3, bucket, ROOT + workspace["id"] + "/")}
    files = source["files"]
    source_bytes = sum(files.values())
    missing = sum(size for name, size in files.items() if stored.get(prefix + name) != size)
    weights = sum(size for name, size in files.items() if WEIGHT.fullmatch(name))
    output = math.ceil(weights * QUANT_RATIOS[quant])
    return {
        "source_bytes": source_bytes, "new_source_bytes": missing,
        "estimated_output_bytes": output,
        "estimated_scratch_bytes": source_bytes + weights + output,
        "stored_bytes": sum(stored.values()), "quota_bytes": workspace["quota_bytes"],
    }


def require_capacity(plan, scratch):
    if plan["stored_bytes"] + plan["new_source_bytes"] + plan["estimated_output_bytes"] > plan["quota_bytes"]:
        raise ValueError("The source and estimated output exceed the remaining workspace storage.")
    if plan["estimated_scratch_bytes"] > shutil.disk_usage(scratch).free:
        raise ValueError("The worker has insufficient free scratch disk.")


def stage_source(s3, bucket, workspace, source, directory):
    directory.mkdir()
    prefix = source_prefix(workspace, source)
    cached = {obj["Key"]: obj["Size"] for obj in objects(s3, bucket, prefix)}
    for name, expected in source["files"].items():
        target = directory / name
        key = prefix + name
        if cached.get(key) == expected:
            s3.download_file(bucket, key, str(target))
            continue
        url = hf_hub_url(source["repo"], name, revision=source["revision"])
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with target.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    if out.tell() + len(chunk) > expected:
                        raise ValueError("Source is larger than its pinned metadata.")
                    out.write(chunk)
        if target.stat().st_size != expected:
            raise ValueError("Incomplete download of " + name)
        s3.upload_file(str(target), bucket, key)


def checksum(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def abort_uploads(s3, bucket, workspace):
    prefix = ROOT + workspace + "/"
    for page in s3.get_paginator("list_multipart_uploads").paginate(Bucket=bucket, Prefix=prefix):
        for upload in page.get("Uploads", []):
            s3.abort_multipart_upload(Bucket=bucket, Key=upload["Key"], UploadId=upload["UploadId"])


def purge(s3, bucket, workspace):
    prefix = ROOT + workspace + "/"
    abort_uploads(s3, bucket, workspace)
    # Start each page at the prefix, so removal cannot invalidate continuation tokens.
    while True:
        page = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
        if not keys:
            return
        result = s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
        if result.get("Errors"):
            raise RuntimeError("S3 could not delete all workspace objects.")

