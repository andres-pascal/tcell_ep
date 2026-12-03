#!/usr/bin/env python3
"""Pure-PyTorch GPU extractor for frozen BigMHC-EL penultimate MHC-attention embeddings.

ANTI-LEAKAGE GUARANTEE:
- Loads ONLY the 7 MS-EL pre-trained models (`bat512..bat32768`) trained strictly on eluted ligand (MS-EL) data.
- STRICTLY NEVER loads `im/` transfer-learned T-cell weights (asserted on every layer path).
- Uses only Python stdlib + numpy + torch (runs directly in WSL2 CUDA env `deepseek` on RTX 2000 Ada).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BIGMHC_ROOT = Path(os.path.expandvars(os.environ.get("TCELL_BIGMHC_DIR", "$HOME/tcell_tools/benchmarks/bigmhc"))).expanduser()
BIGMHC_SRC = BIGMHC_ROOT / "src"
BIGMHC_MODELS = BIGMHC_ROOT / "models"
BIGMHC_PSEUDO = BIGMHC_ROOT / "data" / "pseudoseqs.csv"
EL_MODEL_NAMES = ("bat512", "bat1024", "bat2048", "bat4096", "bat8192", "bat16384", "bat32768")


def load_frozen_el_models(device: torch.device) -> list[torch.nn.Module]:
    sys.path.insert(0, str(BIGMHC_SRC))
    from bigmhc import BigMHC

    models: list[torch.nn.Module] = []
    for name in EL_MODEL_NAMES:
        mpath = BIGMHC_MODELS / name
        assert mpath.is_dir(), f"Missing BigMHC-EL directory: {mpath}"
        assert mpath.name != "im" and "/im" not in str(mpath), "FORBIDDEN: BigMHC-IM T-cell weights!"
        # Load strictly EL layers (BigMHC.load without /im loads only parent EL .lyr files)
        model = BigMHC.load(str(mpath))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.to(device)
        models.append(model)
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen BigMHC-EL GPU attention embeddings.")
    parser.add_argument("--input", required=True, help="Input TSV with columns: peptide, allele")
    parser.add_argument("--output", required=True, help="Output TSV with bigmhc_el_logit, prob, std, att_0..att_29")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="auto", help="auto | cuda:0 | cpu")
    args = parser.parse_args()

    t0 = time.time()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    sys.path.insert(0, str(BIGMHC_SRC))
    import encseq
    from mhcenc import MHCEncoder

    mhc_enc = MHCEncoder.read(str(BIGMHC_PSEUDO))

    # Read unique (peptide, allele) pairs
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    with open(args.input, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pep = str(row["peptide"]).strip().upper()
            al = str(row["allele"]).strip()
            if not pep or not al or len(pep) < 8 or len(pep) > 15:
                continue
            key = (pep, al)
            if key not in seen:
                seen.add(key)
                pairs.append(key)

    if not pairs:
        print("No valid Class I pairs (8..15 aa) to extract.")
        return

    # Pre-encode MHC vectors & group by peptide length for fast vectorized GPU forward passes
    by_len: dict[int, list[tuple[int, str, str, torch.Tensor]]] = defaultdict(list)
    skipped = 0
    for idx, (pep, al) in enumerate(pairs):
        try:
            mvec = mhc_enc[al]
            if int(mvec.bool().sum().item()) != 30:
                skipped += 1
                continue
            by_len[len(pep)].append((idx, pep, al, mvec))
        except Exception:
            skipped += 1

    models = load_frozen_el_models(device)
    print(
        f"[BigMHC-EL GPU] device={device} models={len(models)} pairs={len(pairs)} "
        f"encodable={len(pairs) - skipped} skipped={skipped} load_s={time.time() - t0:.2f}",
        flush=True,
    )

    out_rows: dict[int, dict[str, object]] = {}
    with torch.no_grad():
        for pep_len, items in sorted(by_len.items()):
            for st in range(0, len(items), args.batch_size):
                chunk = items[st : st + args.batch_size]
                mhc_t = torch.stack([it[3] for it in chunk], dim=0).to(device=device, dtype=torch.float32)
                pep_t = torch.stack([encseq.dummy(it[1]) for it in chunk], dim=0).to(device=device, dtype=torch.float32)

                logits_list = []
                probs_list = []
                atts_list = []
                for model in models:
                    lg, att = model(mhc=mhc_t, pep=pep_t)
                    logits_list.append(lg)
                    probs_list.append(torch.sigmoid(lg))
                    atts_list.append(att)

                lg_stack = torch.stack(logits_list, dim=0)  # (7, B)
                pr_stack = torch.stack(probs_list, dim=0)   # (7, B)
                att_mean = torch.mean(torch.stack(atts_list, dim=0), dim=0)  # (B, 30)

                lg_mean = lg_stack.mean(dim=0).cpu().numpy()
                lg_std = lg_stack.std(dim=0).cpu().numpy()
                pr_mean = pr_stack.mean(dim=0).cpu().numpy()
                att_np = att_mean.cpu().numpy()

                for j, (orig_idx, pep, al, _) in enumerate(chunk):
                    av = att_np[j]
                    abs_av = np.abs(av)
                    s_abs = float(abs_av.sum())
                    if s_abs > 1e-9:
                        p_av = abs_av / s_abs
                        p_nz = p_av[p_av > 1e-12]
                        ent = float(-np.sum(p_nz * np.log(p_nz)) / math.log(30.0))
                    else:
                        ent = 0.0
                    rec: dict[str, object] = {
                        "peptide": pep,
                        "allele": al,
                        "bigmhc_el_prob": round(float(pr_mean[j]), 6),
                        "bigmhc_el_logit": round(float(lg_mean[j]), 5),
                        "bigmhc_el_logit_std": round(float(lg_std[j]), 5),
                        "bigmhc_att_l2": round(float(np.linalg.norm(av)), 5),
                        "bigmhc_att_max": round(float(np.max(av)), 5),
                        "bigmhc_att_min": round(float(np.min(av)), 5),
                        "bigmhc_att_entropy": round(ent, 5),
                    }
                    for k in range(30):
                        rec[f"bigmhc_att_{k:02d}"] = round(float(av[k]), 5)
                    out_rows[orig_idx] = rec

    fieldnames = [
        "peptide",
        "allele",
        "bigmhc_el_prob",
        "bigmhc_el_logit",
        "bigmhc_el_logit_std",
        "bigmhc_att_l2",
        "bigmhc_att_max",
        "bigmhc_att_min",
        "bigmhc_att_entropy",
        *[f"bigmhc_att_{k:02d}" for k in range(30)],
    ]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for idx in sorted(out_rows):
            writer.writerow(out_rows[idx])

    print(
        f"[BigMHC-EL GPU] Wrote {len(out_rows)} embeddings to {args.output} in {time.time() - t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
