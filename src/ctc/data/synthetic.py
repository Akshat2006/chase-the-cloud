"""Synthetic cloud-sequence generator (brief Section 5).

Produces Tb (K) sequences of advected, growing/decaying multi-core "cloud" blobs with
known ground truth: the wind field, logged convective-initiation (CI) events, a missing-scan
mask, and a 2-satellite interleave flag with a known calibration bias.

Each sequence has n_context + n_lead frames. ``tb_true`` is the clean field; ``tb_obs`` is what
a model sees (pixel noise, sat-1 bias, NaN on dropped frames).

CLI:  python -m ctc.data.synthetic --config configs/data/synthetic.yaml --out data/synthetic
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from ctc.utils.repro import load_yaml


@dataclass
class Blob:
    y: float
    x: float
    amp: float          # max depression (K)
    sigma: float        # base size (px)
    lifetime: int
    age: float
    cores: np.ndarray   # (n, 3): dy, dx (in sigma units), weight
    elong: float
    theta: float
    born: bool = False  # True for CI births (not present at t=0)
    birth_t: int = -1
    ci_t: int = -1
    ci_yx: tuple[float, float] = (np.nan, np.nan)

    def envelope(self) -> float:
        """Life cycle: smooth rise to peak at 40% of lifetime, slower decay."""
        a = self.age / self.lifetime
        if a <= 0 or a >= 1:
            return 0.0
        peak = 0.4
        return float(np.sin(0.5 * np.pi * a / peak) ** 2) if a < peak else float(
            np.cos(0.5 * np.pi * (a - peak) / (1 - peak)) ** 2)


@dataclass
class SyntheticSequence:
    tb_true: np.ndarray       # (T, H, W) float32, K
    tb_obs: np.ndarray        # (T, H, W) float32, K, NaN where missing
    valid: np.ndarray         # (T,) bool
    sat: np.ndarray           # (T,) int8
    wind: np.ndarray          # (2, H, W) float32, (u=x, v=y) px/step
    births: np.ndarray        # (N, 5) float: birth_t, ci_t, ci_y, ci_x, amp  (ci_t=-1 if never)
    meta: dict = field(default_factory=dict)


def _smooth_field(rng, h, w, sigma, margin):
    f = rng.standard_normal((h + 2 * margin, w + 2 * margin))
    f = ndimage.gaussian_filter(f, sigma, mode="wrap")
    f /= f.std() + 1e-8
    return f


def make_wind(rng, cfg, h, w, margin):
    """Smooth random wind = uniform mean flow + smooth turbulent part (px/step)."""
    wc = cfg["wind"]
    speed = rng.uniform(*wc["mean_speed_px"])
    ang = rng.uniform(0, 2 * np.pi)
    u = speed * np.cos(ang) + wc["turbulent_speed_px"] * _smooth_field(rng, h, w, wc["smoothing_px"], margin)
    v = speed * np.sin(ang) + wc["turbulent_speed_px"] * _smooth_field(rng, h, w, wc["smoothing_px"], margin)
    return u.astype(np.float32), v.astype(np.float32)   # on the padded grid


def _sample(arr, y, x, margin):
    """Bilinear sample of a padded-grid field at domain coords (y, x)."""
    return float(ndimage.map_coordinates(arr, [[y + margin], [x + margin]], order=1, mode="nearest")[0])


def _new_blob(rng, cfg, y, x, age, born=False, t=-1):
    c = cfg["clouds"]
    n = int(rng.integers(c["n_cores"][0], c["n_cores"][1] + 1))
    cores = np.zeros((n, 3))
    cores[0] = (0.0, 0.0, 1.0)
    for i in range(1, n):
        cores[i] = (rng.normal(0, 1.0), rng.normal(0, 1.0), rng.uniform(0.5, 0.9))
    return Blob(
        y=y, x=x, amp=rng.uniform(*c["amplitude_k"]), sigma=rng.uniform(*c["sigma_px"]),
        lifetime=int(rng.integers(c["lifetime_steps"][0], c["lifetime_steps"][1] + 1)),
        age=age, cores=cores, elong=rng.uniform(*c["elongation"]), theta=rng.uniform(0, np.pi),
        born=born, birth_t=t,
    )


def _render_blob(b: Blob, yy, xx) -> np.ndarray:
    """Depression field (K, >=0) of one blob, evaluated only inside its bounding box."""
    out = np.zeros_like(yy)
    env = b.envelope()
    if env <= 0:
        return out
    s = b.sigma * (0.6 + 0.4 * env)          # grows with intensity
    h, w = yy.shape
    ext = 4.0 * s * b.elong + 2.5 * s * np.abs(b.cores[:, :2]).max()
    y0, y1 = max(0, int(b.y - ext)), min(h, int(b.y + ext) + 1)
    x0, x1 = max(0, int(b.x - ext)), min(w, int(b.x + ext) + 1)
    if y0 >= y1 or x0 >= x1:
        return out
    sy, sx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
    ct, st = np.cos(b.theta), np.sin(b.theta)
    box = np.zeros_like(sy)
    for dy, dx, wgt in b.cores:
        ry, rx = sy - (b.y + dy * s), sx - (b.x + dx * s)
        a = (rx * ct + ry * st) / (s * b.elong)
        bb = (-rx * st + ry * ct) / s
        box = np.maximum(box, wgt * np.exp(-0.5 * (a * a + bb * bb)))
    out[y0:y1, x0:x1] = b.amp * env * box
    return out


def make_observed(tb_true, valid, sat, bias) -> np.ndarray:
    """Observed frames: sat-1 calibration bias applied, NaN where the scan is missing."""
    bias = bias or {"offset_k": 0.0, "scale": 1.0}
    obs = tb_true.astype(np.float32).copy()
    s1 = sat == 1
    obs[s1] = np.clip(obs[s1] * bias["scale"] + bias["offset_k"], 180.0, 320.0)
    obs[~valid] = np.nan
    return obs


def generate_sequence(cfg: dict, rng: np.random.Generator) -> SyntheticSequence:
    h, w = cfg["height"], cfg["width"]
    T = cfg["n_context"] + cfg["n_lead"]
    m = cfg["clouds"]["spawn_margin_px"]
    thr = cfg["ci"]["threshold_k"]
    min_area = cfg["ci"]["min_area_px"]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    bg = np.float32(rng.uniform(*cfg["clear_sky_tb"]))
    bg_field = bg + 1.0 * _smooth_field(rng, h, w, 16, 0)[:h, :w].astype(np.float32)
    u, v = make_wind(rng, cfg, h, w, m)

    blobs: list[Blob] = []
    for _ in range(int(rng.integers(*cfg["clouds"]["n_initial"]))):
        b = _new_blob(rng, cfg, rng.uniform(-m, h + m), rng.uniform(-m, w + m), 0.0)
        b.age = rng.uniform(0, b.lifetime)
        blobs.append(b)

    tb_true = np.empty((T, h, w), np.float32)
    bc = cfg["births"]
    born_log: list[Blob] = []
    for t in range(T):
        dep_all = np.zeros((h, w), np.float32)
        renders = []
        for b in blobs:
            d = _render_blob(b, yy, xx)
            renders.append(d)
            dep_all = np.maximum(dep_all, d)
        tb = bg_field - dep_all
        tb_true[t] = tb

        # log CI: first frame a born blob's own cold region (< thr) reaches min_area
        for b, d in zip(blobs, renders):
            if b.born and b.ci_t < 0:
                own_cold = (bg_field - d) < thr
                if own_cold.sum() >= min_area:
                    cy, cx = ndimage.center_of_mass(own_cold)
                    b.ci_t, b.ci_yx = t, (float(cy), float(cx))

        # births for the next step, in clear-ish air away from edges
        for _ in range(rng.poisson(bc["rate_per_step"])):
            e = bc["edge_margin_px"]
            for _try in range(20):
                by, bx = rng.uniform(e, h - e), rng.uniform(e, w - e)
                if dep_all[int(by), int(bx)] < bc["max_existing_depression_k"]:
                    nb = _new_blob(rng, cfg, by, bx, 0.0, born=True, t=t + 1)
                    nb.lifetime = int(rng.integers(bc["lifetime_steps"][0], bc["lifetime_steps"][1] + 1))
                    nb.sigma = rng.uniform(*bc["sigma_px"])
                    if rng.random() < 0.7:          # most births become deep convection
                        nb.amp = max(nb.amp, 70.0)
                    blobs.append(nb)
                    born_log.append(nb)
                    break

        # advect + age
        for b in blobs:
            du, dv = _sample(u, b.y, b.x, m), _sample(v, b.y, b.x, m)
            b.x += du
            b.y += dv
            b.age += 1.0
        blobs = [b for b in blobs if b.age < b.lifetime]

    # truth = what the reference satellite (sat 0) would measure, incl. sensor noise, so that
    # forecast and truth spectra are comparable; observed = truth + sat-1 bias + dropout
    tb_true = tb_true + rng.normal(0, cfg["pixel_noise_k"], tb_true.shape).astype(np.float32)
    tb_true = np.clip(tb_true, 180.0, 320.0).astype(np.float32)
    sat = (np.arange(T) % 2).astype(np.int8) if cfg.get("interleave", False) else np.zeros(T, np.int8)
    valid = rng.random(T) >= cfg["dropout_prob"]
    valid[cfg["n_context"] - 1] = True     # last context frame always present
    tb_obs = make_observed(tb_true, valid, sat, cfg.get("sat1_bias"))

    births = np.array(
        [[b.birth_t, b.ci_t, b.ci_yx[0], b.ci_yx[1], b.amp] for b in born_log],
        dtype=np.float32,
    ).reshape(-1, 5)

    wind = np.stack([u[m:m + h, m:m + w], v[m:m + h, m:m + w]]).astype(np.float32)
    return SyntheticSequence(tb_true, tb_obs, valid, sat, wind, births,
                             meta={"bg_tb": float(bg)})


def generate_split(cfg: dict, split: str, n: int | None = None) -> list[SyntheticSequence]:
    sc = cfg["splits"][split]
    rng = np.random.default_rng(sc["seed"])
    return [generate_sequence(cfg, rng) for _ in range(n or sc["n"])]


TB_OFFSET, TB_SCALE = 180.0, 100.0   # uint16 storage: 0.01 K precision over [180, 320] K


def save_split(seqs: list[SyntheticSequence], path: Path, bias: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = max(1, max(len(s.births) for s in seqs))
    births = np.full((len(seqs), nb, 5), np.nan, np.float32)
    for i, s in enumerate(seqs):
        births[i, : len(s.births)] = s.births
    tb_q = np.stack([np.round((s.tb_true - TB_OFFSET) * TB_SCALE).astype(np.uint16) for s in seqs])
    bias = bias or {"offset_k": 0.0, "scale": 1.0}
    np.savez_compressed(
        path, tb_true_q=tb_q,
        valid=np.stack([s.valid for s in seqs]), sat=np.stack([s.sat for s in seqs]),
        wind=np.stack([s.wind for s in seqs]).astype(np.float16), births=births,
        bias=np.array([bias["offset_k"], bias["scale"]], np.float64),
    )


def load_split(path: Path) -> list[SyntheticSequence]:
    z = np.load(path)
    bias = {"offset_k": float(z["bias"][0]), "scale": float(z["bias"][1])}
    out = []
    for i in range(z["tb_true_q"].shape[0]):
        b = z["births"][i]
        b = b[~np.isnan(b[:, 0])]
        tb = z["tb_true_q"][i].astype(np.float32) / TB_SCALE + TB_OFFSET
        out.append(SyntheticSequence(tb, make_observed(tb, z["valid"][i], z["sat"][i], bias),
                                     z["valid"][i], z["sat"][i], z["wind"][i].astype(np.float32), b))
    return out


def save_preview_gif(seq: SyntheticSequence, path: Path, n_context: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    frames = []
    for t in range(seq.tb_obs.shape[0]):
        fig, ax = plt.subplots(figsize=(3.2, 3.4), dpi=80)
        ax.imshow(seq.tb_true[t], cmap="gray", vmin=190, vmax=300)
        ax.contour(seq.tb_true[t] < 235, levels=[0.5], colors="r", linewidths=0.6)
        for bt, ct, cy, cx, _ in seq.births:
            if ct == t:
                ax.plot(cx, cy, "c+", ms=10, mew=2)
        tag = "ctx" if t < n_context else f"+{(t - n_context + 1) * 15}m"
        miss = "" if seq.valid[t] else " [missing]"
        ax.set_title(f"t={t} {tag} sat{seq.sat[t]}{miss}", fontsize=8)
        ax.axis("off")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=300, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/synthetic.yaml")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = Path(args.out)
    for split in args.splits.split(","):
        seqs = generate_split(cfg, split)
        save_split(seqs, out / f"{split}.npz", cfg.get("sat1_bias"))
        nb = sum(int((s.births[:, 1] >= cfg["n_context"]).sum()) for s in seqs)
        print(f"{split}: {len(seqs)} sequences -> {out / (split + '.npz')}  (CI events in lead window: {nb})", flush=True)
    save_preview_gif(generate_split(cfg, "test", 1)[0], out / "preview.gif", cfg["n_context"])
    print(f"preview: {out / 'preview.gif'}")


if __name__ == "__main__":
    main()
