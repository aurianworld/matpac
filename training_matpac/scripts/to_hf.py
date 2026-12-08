#!/usr/bin/env python
"""Turn scripts/export_encoder.py output into a self-contained Hugging Face `trust_remote_code` folder.

    python scripts/to_hf.py --export-dir export/A/step_50000 [--name matpac_A_step50000] [--out-dir export/A/step_50000/hf]
           [--compare-repo auriankelen/matpac_music]   (sanity test of the conversion on the released weights)

Needs an env with transformers, timm 0.4.12, safetensors, torchaudio, einops (e.g. ~/dimsim_test/.venv). The folder loads
with AutoModel.from_pretrained(path, trust_remote_code=True) exactly like auriankelen/matpac_music, and MARBLE / EVAR
wrappers take it as `pre_trained_folder` / `weight_file`. Checks: strict key match (only the log-mel buffers come from the
code), reload from disk, per-layer features against verify_ref.npy, and a waveform forward.
"""
import argparse
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_FILES = ["configuration_matpac.py", "modeling_matpac.py", "preprocessor_config.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="default: <export-dir>/hf")
    ap.add_argument("--name", default=None)
    ap.add_argument("--template-dir", default=str(Path.home() / "dimsim_test" / "hf_matpac_music"),
                    help="folder with configuration_matpac.py, modeling_matpac.py, preprocessor_config.json")
    ap.add_argument("--tolerance", type=float, default=2e-3, help="max |HF - fairseq| allowed on verify_ref")
    ap.add_argument("--compare-repo", default=None, help="HF repo / folder whose outputs must match (same weights)")
    args = ap.parse_args()
    t0 = time.time()
    export_dir = Path(args.export_dir)
    out = Path(args.out_dir) if args.out_dir else export_dir / "hf"
    tdir = Path(args.template_dir).resolve()
    name = args.name or export_dir.name

    sys.path.insert(0, str(tdir.parent))
    cfg_mod = importlib.import_module(f"{tdir.name}.configuration_matpac")
    mdl_mod = importlib.import_module(f"{tdir.name}.modeling_matpac")
    MatpacConfig, MatpacModel = cfg_mod.MatpacConfig, mdl_mod.MatpacModel

    meta = json.load(open(export_dir / "export_meta.json"))
    config = MatpacConfig(
        embed_dim=meta["embed_dim"], depth=meta["depth"], num_heads=meta["num_heads"], mlp_ratio=meta["mlp_ratio"],
        n_freq=meta["n_freq"], n_t=meta["n_t"], patch_size=meta["patch_size"], sample_rate=meta["sample_rate"],
        lms_mean=meta["lms_mean"], lms_std=meta["lms_std"],
        inference_type="precise", pull_time_dimension=True, concat_freq=True, as_class_head=False,
    )
    config.auto_map = {"AutoConfig": "configuration_matpac.MatpacConfig", "AutoModel": "modeling_matpac.MatpacModel"}
    config.architectures = ["MatpacModel"]
    model = MatpacModel(config)
    sd = torch.load(export_dir / "encoder_student.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith("log_mel.")]
    assert not unexpected and not bad_missing, f"unexpected {unexpected}, missing {bad_missing}"
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for fn in REPO_FILES:
        shutil.copy(tdir / fn, out / fn)
    readme = [
        f"# {name}", "",
        "MATPAC++ student encoder exported from a fairseq checkpoint (scripts/export_encoder.py + scripts/to_hf.py).", "",
        f"- source checkpoint: `{meta['source_checkpoint']}`",
        f"- num_updates: {meta.get('num_updates')} (epoch {meta.get('epoch')}), encoder: {meta.get('encoder')}",
        f"- encoder: {meta['depth']} x {meta['embed_dim']}, {meta['num_heads']} heads, {meta['n_params_encoder'] / 1e6:.1f} M params",
        f"- log-mel normalisation: mean {meta['lms_mean']:.4f}, std {meta['lms_std']:.4f} (training manifests {meta.get('manifest_dir')})",
        f"- input window: {meta['n_t']} frames ({meta['n_t'] / 100:.2f} s), {meta['n_freq']} mel bins, patch {meta['patch_size']}", "",
        "```python", "from transformers import AutoModel",
        f"model = AutoModel.from_pretrained('{out}', trust_remote_code=True)", "```",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n")
    print(f"saved {out} ({len(sd)} tensors; missing-from-weights {missing})", flush=True)

    # reload from disk the way the evaluations do
    from transformers import AutoModel
    m2 = AutoModel.from_pretrained(str(out), trust_remote_code=True).eval()
    fb = m2.log_mel.MelSpectrogram.mel_scale.fb
    assert fb.device.type == "cpu" and float(fb.abs().sum()) > 0, "mel filterbank buffer not materialised"
    for k, v in sd.items():
        assert torch.equal(m2.state_dict()[k], v), f"reloaded tensor differs: {k}"
    assert m2.config.lms_mean == meta["lms_mean"] and m2.config.depth == meta["depth"]
    print("reload check: all exported tensors identical, config consistent", flush=True)

    if (export_dir / "verify_ref.npy").exists():
        x = torch.from_numpy(np.load(export_dir / "verify_input.npy"))
        ref = np.load(export_dir / "verify_ref.npy")
        with torch.no_grad():
            _, layers = m2.extract_features(x)
        layers = layers.float().numpy()
        assert layers.shape == ref.shape, (layers.shape, ref.shape)
        per_layer = np.abs(layers - ref).reshape(layers.shape[1], -1).max(1)
        scale = np.abs(ref).mean()
        print("per-layer max |HF - fairseq|: " + " ".join(f"{d:.2e}" for d in per_layer) + f" (mean |ref| {scale:.3f})")
        assert per_layer.max() < args.tolerance, f"features differ from the fairseq model: {per_layer.max():.3e}"
        print(f"verify check passed (max diff {per_layer.max():.2e} < {args.tolerance})", flush=True)

    # waveform forward: shapes and finiteness, precise and fast
    wav = torch.randn(2, 10 * meta["sample_rate"]) * 0.1
    with torch.no_grad():
        o = m2(wav, inference_type="precise", pull_time_dimension=False)
        of = m2(wav, inference_type="fast", pull_time_dimension=True)
    fbins = meta["n_freq"] // meta["patch_size"]
    assert o.last_hidden_state.shape[-1] == fbins * meta["embed_dim"] and len(o.hidden_states) == meta["depth"]
    assert torch.isfinite(o.last_hidden_state).all() and torch.isfinite(of.last_hidden_state).all()
    print(f"forward check: precise {tuple(o.last_hidden_state.shape)}, fast pooled {tuple(of.last_hidden_state.shape)}")

    if args.compare_repo:
        ref_model = AutoModel.from_pretrained(args.compare_repo, trust_remote_code=True).eval()
        with torch.no_grad():
            r = ref_model(wav, inference_type="precise", pull_time_dimension=False)
        d = (r.last_hidden_state - o.last_hidden_state).abs().max().item()
        print(f"compare with {args.compare_repo}: max |diff| {d:.3e}")
        assert d < 1e-4, "outputs differ from the reference repo"

    json.dump({**meta, "hf_dir": str(out), "name": name}, open(out / "export_meta.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
