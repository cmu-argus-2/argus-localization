"""Workstation fingerprints (PyTorch) of a test set's photos -> DATA/ws_query_vecs.npy,
so e2e_match.py can run the full flow on the workstation (same model as the Jetson engine).

Run from the argus-localization repo root, with e2e_prepare.py next to this script:
    CUDA_VISIBLE_DEVICES=1 ~/venv-export/bin/python ~/orbit_day1/code/embed_queries.py --data ~/orbit_day1
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e_prepare import load_retriever, preprocess  # noqa: E402

CKPT = "/mnt/sdc1/astroloc/reference_db/astroloc_train/checkpoints_faithful_lora_v2/final.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", default=CKPT)
    args = ap.parse_args()
    queries = json.load(open(os.path.join(args.data, "queries.json")))
    model = load_retriever(args.checkpoint, device="cuda").model.eval()
    vecs = []
    with torch.no_grad():
        for q in queries:
            img = Image.open(os.path.join(args.data, "queries", q["file"])).convert("RGB")
            x = torch.from_numpy(preprocess(img)[None]).cuda()
            vecs.append(model(x).float().cpu().numpy()[0])
    np.save(os.path.join(args.data, "ws_query_vecs.npy"), np.stack(vecs))
    print(f"{len(vecs)} fingerprints -> {args.data}/ws_query_vecs.npy")


if __name__ == "__main__":
    main()
