#!/usr/bin/env python3
"""Download the revision-pinned TCE evaluator checkpoints and mark provenance ready."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parents[1]
MODELS={
    "qwen": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "internvl": ("OpenGVLab/InternVL3_5-8B", "9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79"),
}

def download(name: str) -> None:
    model_id, revision=MODELS[name]
    base=ROOT/'models'/'evaluators'/name
    checkpoint=base/'checkpoint'; metadata=base/'checkpoint.json'
    checkpoint.mkdir(parents=True,exist_ok=True)
    print(f"[{name}] {model_id} @ {revision}")
    snapshot_download(repo_id=model_id, revision=revision, local_dir=checkpoint)
    payload=json.loads(metadata.read_text())
    payload['downloaded']=True
    payload['revision']=revision
    metadata.write_text(json.dumps(payload,indent=2)+"\n")
    print(f"[{name}] ready: {checkpoint}")

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--model', choices=['all',*MODELS], default='all')
    args=p.parse_args()
    names=MODELS if args.model=='all' else (args.model,)
    for name in names: download(name)
    return 0

if __name__=='__main__': raise SystemExit(main())
