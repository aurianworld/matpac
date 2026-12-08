#!/usr/bin/env python
"""Export the student encoder of a MATPAC++ fairseq checkpoint (training env: fairseq + torch, no transformers).

    python scripts/export_encoder.py --checkpoint runs/<cfg>/checkpoint/checkpoint_50000.pt --out-dir export/A/step_50000 \
        [--verify-npy logmel/iamd/iamd-00000/iamd_00002827.npy] [--teacher]

Writes in --out-dir:
  encoder_student.pt   plain state dict with the released key names (cls_token, pos_embed, patch_embed.*,
                       student_encoder.*), float32 -- the same format as matpac_plus_music_6s_2048_enconly.pt
  export_meta.json     encoder dims, n_t, lms_mean / lms_std, num_updates, source checkpoint
  verify_input.npy     (with --verify-npy) a normalised [1, 80, n_t] log-mel crop
  verify_ref.npy       the fairseq model's per-layer features on that crop, [1, depth, 1 + patches, embed_dim]
scripts/to_hf.py (an env with transformers + timm 0.4.12) then builds the HF folder and checks it against verify_ref.
Run it from a directory that does not contain the fairseq clone (the clone's top level shadows the package).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

STUDENT_PREFIXES = ("cls_token", "pos_embed", "patch_embed.", "student_encoder.")


def resolve(cfg_node, key, default=None):
    from omegaconf import OmegaConf
    try:
        return OmegaConf.to_container(cfg_node, resolve=True)[key]
    except Exception:  # noqa: BLE001
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--user-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--teacher", action="store_true", help="export the EMA teacher blocks instead of the student's")
    ap.add_argument("--verify-npy", default=None, help="unnormalised log-mel .npy used for the reference features")
    ap.add_argument("--verify-frames", type=int, default=None, help="crop length in frames (default: n_t)")
    args = ap.parse_args()
    t0 = time.time()

    from fairseq import checkpoint_utils, tasks, utils as fs_utils
    fs_utils.import_user_module(argparse.Namespace(user_dir=args.user_dir))

    state = checkpoint_utils.load_checkpoint_to_cpu(args.checkpoint)
    cfg = state["cfg"]
    sd = state["model"]
    print(f"loaded {args.checkpoint} in {time.time() - t0:.0f}s: {len(sd)} tensors, "
          f"state keys {sorted(state.keys())}", flush=True)

    enc = resolve(cfg.model, "encoder", {}) or {}
    meta = {
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "encoder": "teacher_ema" if args.teacher else "student",
        "embed_dim": int(enc.get("embed_dim", 768)),
        "depth": int(enc.get("depth", 12)),
        "num_heads": int(enc.get("num_heads", 12)),
        "mlp_ratio": int(enc.get("mlp_ratio", 4)),
        "n_freq": int(resolve(cfg.model, "n_freq", 80)),
        "n_t": int(resolve(cfg.model, "n_t", None) or resolve(cfg.task, "max_sample_size", 608)),
        "patch_size": int(resolve(cfg.task, "patch_size", 16)),
        "sample_rate": int(resolve(cfg.task, "sample_rate", 16000)),
        "lms_mean": float(resolve(cfg.task, "lms_mean")),
        "lms_std": float(resolve(cfg.task, "lms_std")),
        "manifest_dir": resolve(cfg.task, "data"),
    }
    try:
        meta["num_updates"] = int(state["optimizer_history"][-1]["num_updates"])
    except Exception:  # noqa: BLE001
        meta["num_updates"] = None
    try:
        meta["epoch"] = int(state["extra_state"]["train_iterator"]["epoch"])
    except Exception:  # noqa: BLE001
        meta["epoch"] = None

    # 1. the encoder-only state dict, released key names, float32
    export = {}
    for k, v in sd.items():
        if k.startswith(STUDENT_PREFIXES) and not (args.teacher and k.startswith("student_encoder.")):
            export[k] = v.detach().float().clone()
    if args.teacher:
        ema = sd["_ema"]  # fp32 params of the EMA encoder_layers module: blocks.*, norm.*
        for k, v in ema.items():
            export["student_encoder." + k] = v.detach().float().clone()
    n_blocks = len({k.split(".")[2] for k in export if k.startswith("student_encoder.blocks.")})
    assert n_blocks == meta["depth"], (n_blocks, meta["depth"])
    assert export["pos_embed"].shape[1] == 1 + (meta["n_freq"] // meta["patch_size"]) * (meta["n_t"] // meta["patch_size"])
    n_params = sum(v.numel() for v in export.values())
    meta["n_params_encoder"] = int(n_params)
    dtypes = {str(v.dtype) for v in sd.values() if torch.is_tensor(v)}
    print(f"export: {len(export)} tensors, {n_params / 1e6:.1f} M params (checkpoint dtypes {sorted(dtypes)})", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(export, os.path.join(args.out_dir, "encoder_student.pt"))

    # 2. reference features from the full fairseq model (student path = extract_features(use_teacher=False))
    if args.verify_npy:
        task = tasks.setup_task(cfg.task)
        model = task.build_model(cfg.model)
        model.load_state_dict(dict(sd), strict=True, model_cfg=cfg.model)
        model = model.float().eval()
        n_t = args.verify_frames or meta["n_t"]
        lms = np.load(args.verify_npy).astype(np.float32)
        assert lms.shape[0] == meta["n_freq"] and lms.shape[1] >= n_t, lms.shape
        x = (lms[:, :n_t] - meta["lms_mean"]) / meta["lms_std"]
        x = torch.from_numpy(x)[None]  # [1, 80, n_t]
        with torch.no_grad():
            _, layers = model.extract_features(x, use_teacher=args.teacher)
        np.save(os.path.join(args.out_dir, "verify_input.npy"), x.numpy())
        np.save(os.path.join(args.out_dir, "verify_ref.npy"), layers.float().numpy())
        meta["verify_npy"] = os.path.abspath(args.verify_npy)
        print(f"reference features {tuple(layers.shape)} from {args.verify_npy} "
              f"(mean {layers.mean():.4f}, std {layers.std():.4f})", flush=True)

    with open(os.path.join(args.out_dir, "export_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
