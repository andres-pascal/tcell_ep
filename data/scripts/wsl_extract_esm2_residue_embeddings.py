#!/usr/bin/env python3
"""Pure-PyTorch GPU extractor for frozen ESM-2 35M (`facebook/esm2_t12_35M_UR50D`) per-residue embeddings.

ANTI-LEAKAGE GUARANTEE:
- Strictly unsupervised UniRef50 protein language model (`facebook/esm2_t12_35M_UR50D`, 480-dim).
- ZERO T-cell labels, ZERO HLA labels!
- Supports full-protein native flanking context (`flank_n + peptide + flank_c`) and slices out the exact
  peptide residue embeddings (`L x 480` in float16) so ESM-2 sees real structural context!
- Runs in WSL2 CUDA env `deepseek` on RTX 2000 Ada (~87 MB VRAM, >600 sequences/sec).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

MODEL_ID = "facebook/esm2_t12_35M_UR50D"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ESM-2 35M per-residue embeddings on GPU.")
    parser.add_argument("--input", required=True, help="TSV with columns: key, seq, slice_start, slice_len")
    parser.add_argument("--output", required=True, help="Output .npz storing key -> float16 (slice_len, 480)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = EsmModel.from_pretrained(MODEL_ID)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)

    items: list[tuple[str, str, int, int]] = []
    seen: set[str] = set()
    with open(args.input, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            k = str(row["key"]).strip()
            seq = str(row["seq"]).strip().upper()
            st = int(row.get("slice_start", 0))
            sl = int(row.get("slice_len", len(seq)))
            if not k or not seq or k in seen:
                continue
            seen.add(k)
            items.append((k, seq, st, sl))

    # Sort by sequence length for minimal padding waste
    items.sort(key=lambda x: len(x[1]))
    out_dict: dict[str, np.ndarray] = {}

    with torch.no_grad():
        for i in range(0, len(items), args.batch_size):
            chunk = items[i : i + args.batch_size]
            seqs = [it[1] for it in chunk]
            enc = tok(seqs, return_tensors="pt", padding=True, add_special_tokens=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            hid = model(**enc).last_hidden_state  # (B, max_L + 2, 480); index 0 is <cls>, 1..L are residues!
            hid_np = hid.to(dtype=torch.float16).cpu().numpy()
            for j, (key, seq, st, sl) in enumerate(chunk):
                # +1 offsets past <cls> token!
                s0 = 1 + max(0, st)
                s1 = min(1 + len(seq), s0 + max(1, sl))
                arr = hid_np[j, s0:s1, :].copy()
                out_dict[key] = arr

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **out_dict)
    print(
        f"[ESM-2 35M GPU] device={device} extracted={len(out_dict)} seqs in {time.perf_counter() - t0:.2f}s -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
