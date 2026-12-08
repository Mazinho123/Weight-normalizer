# Shared model build workspaces

A member books temporary storage, submits a public Hugging Face model ID and chooses a quantization. The worker downloads a pinned revision, runs llama.cpp and publishes the GGUF to private S3 storage. Closing the member CLI has no effect on a queued build. Only a requested final artifact is downloaded to the member's machine.

## Try the whole flow without AWS

From the repository root, with Python and Linux containers in Docker available, run:

```bash
python -m pip install -e ".[operator]"
docker build -f deploy/workspace.Dockerfile -t wt-workspace-demo .
python scripts/demo-workspace.py
```

The demo runs a disposable Moto S3 emulator and the real worker on loopback. It converts SmolLM2-135M-Instruct to Q4_K_M and Q8_0, checks that the second build reuses its source, fetches and verifies one artifact, generates a token in a separate offline container, releases the workspace and checks that its objects are gone. It prints source-transfer, artifact and worker scratch-file sizes. The elapsed time includes both builds, polling, the download and the inference check. Allow several GB of Docker disk space for the images. No AWS account or GPU is needed for the demo.

### Example run

The pinned CPU image built both variants of SmolLM2-135M-Instruct using Docker Desktop and the S3 emulator. File sizes below use decimal MB. Scratch covers the staged source, FP16 intermediate and finished GGUF together.

| Build | Source fetched from Hugging Face | Worker scratch files | Finished GGUF |
| --- | ---: | ---: | ---: |
| Q4_K_M | 272.44 MB | 648.78 MB | 105.45 MB |
| Q8_0 | 0 MB | 688.13 MB | 144.81 MB |

The member downloaded the Q4_K_M file and ran it in a separate container with networking disabled. Both builds, the download, inference and workspace cleanup took 174.7 seconds in this run.

## Deploy a shared worker

The deployment uses one Linux container, one persistent Docker volume for SQLite and scratch files, and one private S3 bucket. One build runs at a time. Public, ungated models with a root config.json and standard model.safetensors or numbered SafeTensors shards are supported where the selected llama.cpp converter supports the architecture and tokenizer.

1. Supply a dedicated, private, **never-versioned** general-purpose bucket. Enable S3 Block Public Access. The worker uses the prefix `wt-workspaces/`. Use a separate bucket or deployment for each operator. Store the queue and scratch volume on a disk sized for the source files, FP16 intermediate and GGUF together.
2. Give the operator role `s3:GetBucketVersioning`, `s3:ListBucket` and `s3:ListBucketMultipartUploads` on that bucket. Grant `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject` and `s3:AbortMultipartUpload` on `arn:aws:s3:::YOUR-BUCKET/wt-workspaces/*`. The worker uses the boto3 credential chain. Compose passes through AWS access key, secret and session token variables when exported. Members only need the service URL and their individual token.
3. Configure the operator environment. The commands below use a POSIX shell. Generate one token per member and give each person their own entry through a private channel. Keep member names stable across token rotations because they identify workspace owners.

```bash
export WT_BUCKET=your-private-scratch-bucket
export AWS_DEFAULT_REGION=us-east-1
export WT_MEMBER_TOKENS=$(python -c 'import json,secrets; print(json.dumps({"alice":secrets.token_urlsafe(32)}))')
docker compose up --build -d
docker compose logs -f workspace
```

Compose binds the API to port 8090 on loopback. For a lab deployment, expose it behind an HTTPS reverse proxy or use an SSH tunnel such as `ssh -L 8090:127.0.0.1:8090 operator-host`. The operator needs outbound access to the Hub and S3. Members need network access to the API and the S3 download endpoint. The default llama.cpp image is pinned by digest. Set `LLAMA_IMAGE` to test another full image.

| Operator setting | Default | Effect |
| --- | --- | --- |
| WT_MAX_WORKSPACES | 8 | Maximum simultaneous bookings across the deployment, including bookings awaiting cleanup |
| WT_MAX_STORAGE_GIB | 32 | Largest S3 allowance a member can reserve per booking |
| WT_MAX_HOURS | 48 | Maximum booking lifetime |
| WT_MAX_JOB_SECONDS | 3600 | Runtime limit per build from worker start, including transfers |
| WT_PORT | 8090 | Local host port for the API |

The operator pays for actual storage, requests, transfers and worker compute. A booking sets an application quota. Scratch space on the worker is estimated separately, and the final output size is checked before upload. Restrict the shared service to members you trust with this compute budget.

## Use as a member

Install the ordinary CLI with `python -m pip install .` from the repository. On Windows use `python -m wt` in place of `wt`. Set `WT_REMOTE_URL` to the operator's HTTPS URL or the local SSH tunnel, and `WT_REMOTE_TOKEN` to your member token.

```bash
wt workspace create --hours 24 --storage-gib 10
# Copy "id" from the booking.
wid=YOUR_WORKSPACE_ID
wt build hf://TinyLlama/TinyLlama-1.1B-Chat-v1.0 --workspace "$wid" --quant Q4_K_M --estimate-only
wt build hf://TinyLlama/TinyLlama-1.1B-Chat-v1.0 --workspace "$wid" --quant Q4_K_M
wt status "$wid"
# When the job is ready, copy its id from status.
wt fetch "$wid" --job YOUR_BUILD_ID --output tinyllama-q4.gguf
wt serve tinyllama-q4.gguf
wt workspace release "$wid"
```

The preview uses metadata and reports missing source bytes, estimated scratch usage, estimated output size and occupied S3 bytes. Use `--revision COMMIT_SHA` from the preview to build exactly that revision. Select a quantization for the device that will run the result. Submitting the same source revision and quantization twice returns the existing active or ready build. Submit another quantization after the first finishes. The pinned source is reused inside the booking. Each job has its own output and checksum.

## Expiry and recovery

The API checks membership and expiry on every workspace operation. Download URLs last up to five minutes and are capped at the remaining lease. A release immediately closes API access. Previously issued links may work until their object is removed or the link expires.

The operator stops expired or timed-out jobs, clears job scratch, removes workspace objects and aborts outstanding multipart uploads during cleanup. When S3 is unavailable, cleanup retries. The SQLite volume must persist across operator restarts. Queued jobs survive. Interrupted running jobs are marked failed and can be resubmitted. Completed source files in S3 can be reused. If the operator is offline, cleanup resumes when it returns.

Configure a bucket lifecycle backstop scoped to `wt-workspaces/` for abandoned deployments. Set object expiration longer than the maximum permitted booking lifetime and add an abort-incomplete-multipart rule. For the default 48-hour booking limit, seven days is a reasonable backstop. Operator cleanup usually runs within seconds of release or expiry. S3 lifecycle expiration is asynchronous. [Amazon S3 expiration behavior](https://docs.aws.amazon.com/AmazonS3/latest/userguide/lifecycle-expire-general-considerations.html)

## Run regression tests

```bash
python -m pip install -e ".[operator,dev]" "moto[s3]>=5" httpx
python -m pytest
```

