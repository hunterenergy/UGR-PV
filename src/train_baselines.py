"""Fit both configurations of the five external models for seen and held sites.

Run python src/train_baselines.py after preparing the data. This stage is independent
of the language models. Use src/replay_baselines.py to evaluate the saved weights.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import torch
from torch import nn
import xgboost as xgb

from baseline_models import (
    CONFIG,
    LABELS,
    NETS,
    ROOT,
    SEEDS,
    TREES,
    digest,
    fold_indices,
    fold_name,
    net,
    source_fingerprint,
    tree_features,
)
from load_data import load_region


def fit_net(key, cfg, seed, train, cal, raw, power, weather, obs, mu, sd):
    torch.manual_seed(seed)
    model = net(key, cfg, weather.shape[-1]).to(raw.device)
    patch = key == "SmallPatch"
    pv = key == "TimeXer_PV"

    def predict(indices):
        if patch:
            return model(raw[indices])
        return model(power[indices], weather[indices])

    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001 if patch or pv else 0.002, weight_decay=0.01, fused=raw.is_cuda
    )
    # obs contains the train and calibration labels in that order.
    target = obs if patch else (obs - mu) / sd
    best, selected = np.inf, 0
    epochs = cfg["pv_epochs"] if pv else cfg["epochs"]
    for epoch in range(1, epochs + 1):
        model.train()
        for j in torch.randperm(len(train)).split(64):
            indices = train[j.numpy()].tolist()
            loss = nn.functional.mse_loss(predict(indices), target[j.tolist()])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not patch:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        # Only TimeXer-PV selects a checkpoint by MSE on source-site C.
        if pv:
            model.eval()
            with torch.no_grad():
                error = nn.functional.mse_loss(predict(cal.tolist()), target[len(train) :]).item()
            if not np.isfinite(error):
                raise FloatingPointError("Nonfinite validation error")
            if error >= best:
                if epoch - selected >= 6:
                    break
                continue
            best = error
        if pv or epoch == epochs:
            selected = epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(weights=state, best_epoch=selected)


def fit(data, held, seed, device):
    train, cal, _ = fold_indices(data, held)
    x, w = data.x, data.w
    mu, sd = float(x[train].mean()), float(x[train].std())
    wm = w[train].mean((0, 1))
    ws = np.maximum(w[train].std((0, 1)), 1e-7)
    raw = torch.as_tensor(x, device=device)
    power = (raw - mu) / sd
    weather = torch.as_tensor(((w - wm) / ws).clip(-6, 6), device=device)
    obs = torch.as_tensor(data.y[np.r_[train, cal]], device=device)
    params = dict(norm=dict(mu=mu, sd=sd, wm=torch.from_numpy(wm), ws=torch.from_numpy(ws)))
    design = tree_features(data, train)
    for label, cfg in CONFIG.items():
        prefix = LABELS[label] + "_"
        tree = xgb.XGBRegressor(**TREES, learning_rate=cfg["eta"], random_state=seed)
        tree.fit(design, data.y[train].ravel())
        params[prefix + "XGBoost"] = bytes(tree.get_booster().save_raw(raw_format="ubj"))
        for key in NETS:
            params[prefix + key] = fit_net(
                key, cfg, seed, train, cal, raw, power, weather, obs, mu, sd
            )
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--weights-root", type=Path, default=ROOT / "baseline_weights")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--overwrite", action="store_true", help="Refit even when a checkpoint exists"
    )
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu or auto.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    software = dict(torch=str(torch.__version__), xgboost=xgb.__version__, numpy=np.__version__)
    code = {
        name: digest(ROOT / "src" / name)
        for name in ("train_baselines.py", "baseline_models.py", "load_data.py")
    }
    for region in args.regions:
        data = load_region(region, args.data_dir)
        for held in range(len(data.names) + 1):
            fold = fold_name(held)
            for seed in SEEDS[region]:
                folder = args.weights_root / region / fold / str(seed)
                folder.mkdir(exist_ok=True, parents=True)
                file = folder / "weights.pt"
                manifest = folder / "manifest.json"
                spec = dict(
                    region=region,
                    fold=fold,
                    seed=seed,
                    config=CONFIG,
                    trees=TREES,
                    device=device,
                    software=software,
                    code=code,
                    source=source_fingerprint(data, held),
                )
                if file.exists() and not args.overwrite:
                    if not manifest.exists() or json.loads(manifest.read_text("utf8")) != dict(
                        spec=spec, sha256=digest(file)
                    ):
                        raise ValueError(
                            f"Checkpoint mismatch at {folder}. Choose another --weights-root or --overwrite."
                        )
                    print(region, fold, seed, "verified", flush=True)
                    continue
                weights = fit(data, held, seed, device)
                temp = file.with_suffix(".tmp")
                torch.save(weights, temp)
                temp.replace(file)
                manifest.write_text(
                    json.dumps(dict(spec=spec, sha256=digest(file)), indent=2), "utf8"
                )
                print(region, fold, seed, "saved", flush=True)


if __name__ == "__main__":
    main()
