from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _series(m, key):
    pl = m["per_lead"]
    return [r["lead_min"] for r in pl], [r.get(key, np.nan) for r in pl]


def plot_compare(results: dict[str, dict], out: Path, keys=("mae", "rmse", "crps", "csi_235", "fss_235_30km", "psd_hf_ratio")):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, key in zip(axes.ravel(), keys):
        for name, m in results.items():
            x, y = _series(m, key)
            ax.plot(x, y, marker="o", ms=3, label=name)
        ax.set_title(key)
        ax.set_xlabel("lead (min)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_run(m: dict, out_dir: Path):
    # spectra at 60 and 180 min
    if "psd" in m:
        fig, ax = plt.subplots(figsize=(5, 4))
        pf, po = np.array(m["psd"]["forecast"]), np.array(m["psd"]["observed"])
        k = np.arange(1, pf.shape[1])
        for l, c in [(3, "C0"), (pf.shape[0] - 1, "C3")]:
            ax.loglog(k, po[l, 1:], c, lw=1, ls="--", label=f"obs +{(l + 1) * 15}m")
            ax.loglog(k, pf[l, 1:], c, lw=1.5, label=f"fc +{(l + 1) * 15}m")
        ax.set_xlabel("wavenumber")
        ax.set_ylabel("power")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "psd.png", dpi=110)
        plt.close(fig)
    rel = m["reliability"]
    fig, ax = plt.subplots(figsize=(4, 4))
    cnt = np.array(rel["bin_count"])
    mp, of = np.array(rel["mean_prob"]), np.array(rel["obs_freq"])
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(mp[cnt > 0], of[cnt > 0], "o-")
    ax.set_xlabel("forecast P(Tb<235 K)")
    ax.set_ylabel("observed frequency")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=110)
    plt.close(fig)
    if "rank_histogram" in m:
        fig, ax = plt.subplots(figsize=(4, 3))
        r = np.array(m["rank_histogram"], float)
        ax.bar(np.arange(len(r)), r / r.sum())
        ax.axhline(1 / len(r), color="k", ls=":")
        ax.set_title("rank histogram")
        fig.tight_layout()
        fig.savefig(out_dir / "rank_hist.png", dpi=110)
        plt.close(fig)
