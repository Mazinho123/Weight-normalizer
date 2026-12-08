"""Exercise two remote quantizations against a disposable S3 emulator and a real worker."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import boto3


def docker(*args, **kwargs):
    return subprocess.check_output(["docker", *args], encoding="utf-8", errors="replace", **kwargs).strip()


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_until(probe, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = probe()
        except OSError:
            value = False
        if value:
            return value
        time.sleep(1)
    raise TimeoutError("Timed out waiting for service or build.")


def reachable(url):
    with urlopen(url, timeout=3) as response:
        return response.status == 200


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="wt-workspace-demo")
    parser.add_argument("--repo", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args = parser.parse_args()
    suffix = uuid4().hex
    storage = "wt-demo-s3-" + suffix
    api = "wt-demo-worker-" + suffix
    port = local_port()
    s3_url = f"http://127.0.0.1:{port}"
    bucket = "wt-demo"
    token = secrets.token_urlsafe(32)
    # Never inherit real AWS credentials into the disposable operator.
    env = {**os.environ, "WT_MEMBER_TOKENS": json.dumps({"demo": token}), "WT_BUCKET": bucket,
           "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
           "AWS_DEFAULT_REGION": "us-east-1", "AWS_ENDPOINT_URL_S3": s3_url}
    member = {**os.environ, "WT_REMOTE_TOKEN": token}

    def cli(*cmd):
        return subprocess.check_output([sys.executable, "-m", "wt", *cmd], env=member, text=True)

    try:
        docker("run", "-d", "--name", storage, "-e", f"MOTO_PORT={port}",
               "-p", f"127.0.0.1:{port}:{port}", "-p", "127.0.0.1::8090", "motoserver/moto:5.2.2")
        wait_until(lambda: reachable(s3_url))
        s3 = boto3.client("s3", region_name="us-east-1", endpoint_url=s3_url,
                          aws_access_key_id="testing", aws_secret_access_key="testing")
        s3.create_bucket(Bucket=bucket)
        flags = []
        for key in ("WT_MEMBER_TOKENS", "WT_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                    "AWS_DEFAULT_REGION", "AWS_ENDPOINT_URL_S3"):
            flags.extend(["-e", key])
        docker("run", "-d", "--init", "--name", api, "--network", "container:" + storage,
               *flags, args.image, env=env)
        api_port = docker("port", storage, "8090/tcp").rsplit(":", 1)[1]
        member["WT_REMOTE_URL"] = f"http://127.0.0.1:{api_port}"
        wait_until(lambda: reachable(member["WT_REMOTE_URL"] + "/openapi.json"))
        wid = json.loads(cli("workspace", "create", "--hours", "1", "--storage-gib", "4"))["id"]
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as directory:
            revision = "main"
            for quant in ("Q4_K_M", "Q8_0"):
                cmd = ("build", "hf://" + args.repo, "--workspace", wid, "--quant", quant)
                preview = json.loads(cli(*cmd, "--revision", revision, "--estimate-only"))
                revision = preview["revision"]
                if quant == "Q8_0" and preview["new_source_bytes"] != 0:
                    raise RuntimeError("Second build did not reuse the source.")
                job = json.loads(cli(*cmd, "--revision", revision))["job"]

                def finished():
                    jobs = json.loads(cli("status", wid))["jobs"]
                    current = next(j for j in jobs if j["id"] == job)
                    if current["status"] == "failed":
                        raise RuntimeError(current["detail"])
                    return current if current["status"] == "ready" else None

                result = wait_until(finished, timeout=1800)
                print(quant, "source bytes fetched from Hub:", preview["new_source_bytes"],
                      "GGUF bytes:", result["size"], "worker scratch file bytes:", result["scratch_bytes"],
                      flush=True)
                if quant == "Q4_K_M":
                    target = Path(directory) / "fetched.gguf"
                    cli("fetch", wid, "--job", job, "-o", str(target))
                    with target.open("rb") as stream:
                        assert stream.read(4) == b"GGUF"
                    # Run the member's downloaded file through the actual runtime.
                    docker("run", "--rm", "--network", "none", "--entrypoint", "/app/llama-completion",
                           "-v", f"{target}:/demo.gguf:ro", args.image, "-m", "/demo.gguf",
                           "-p", "Hello", "-n", "1", "-c", "256", "-ngl", "0", "-no-cnv",
                           stderr=subprocess.DEVNULL, timeout=120)
        cli("workspace", "release", wid)
        wait_until(lambda: s3.list_objects_v2(Bucket=bucket)["KeyCount"] == 0)
        print(f"Fetched GGUF runs locally. Booking cleaned. Elapsed: {time.monotonic() - start:.1f}s.")
    except Exception:
        subprocess.run(["docker", "logs", "--tail", "35", api], check=False)
        raise
    finally:
        for container in (api, storage):
            subprocess.run(["docker", "rm", "-f", "-v", container], capture_output=True)


if __name__ == "__main__":
    main()

