"""
OrthoCartridges CLI (`scripts/cartridge_cli.py`) — Inspect, Verify Orthogonality, and
Apply Exact Output-Subspace Gram-Schmidt Projection to 10 MB Weight-Space Skill Cartridges.

Examples:
  uv run python scripts/cartridge_cli.py inspect checkpoints/cartridge_chronoforge.pt
  uv run python scripts/cartridge_cli.py ortho-check checkpoints/cartridge_chronoforge.pt checkpoints/cartridge_vectraflow.pt checkpoints/cartridge_glyphloom.pt checkpoints/cartridge_quantaflux.pt
  uv run python scripts/cartridge_cli.py orthogonalize --out-dir checkpoints/ortho checkpoints/cartridge_chronoforge.pt checkpoints/cartridge_vectraflow.pt
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "online_ttt"))
from n_cartridge_scaling import orthogonalize_cartridges_gs_svd, pairwise_cosine_matrix  # noqa: E402


def cmd_inspect(args: argparse.Namespace) -> None:
    for p_str in args.cartridges:
        p = Path(p_str)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        w = ckpt["weights"]
        n_params = sum(a.numel() + b.numel() for a, b in w)
        rank = w[0][0].size(0)
        norms = [float((b.float() @ a.float()).norm().item()) for a, b in w]
        print(f"Cartridge: {p.name}")
        print(f"  Name:        {ckpt.get('name', p.stem)}")
        print(f"  File size:   {p.stat().st_size / 1e6:.2f} MB (BF16)")
        print(f"  Matrices:    {len(w)} wrapped projections (rank={rank}, scale={ckpt.get('scale', 2.0)})")
        print(f"  Fast params: {n_params / 1e6:.2f}M")
        print(f"  Mean ||ΔW||: {sum(norms)/len(norms):.4f} (min={min(norms):.4f}, max={max(norms):.4f})")
        for extra in ("teacher", "zero_human", "roundtrip_verified_count", "language"):
            if extra in ckpt:
                print(f"  {extra:12s}: {ckpt[extra]}")


def cmd_ortho_check(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.cartridges]
    names = [p.stem.replace("cartridge_", "") for p in paths]
    carts = [torch.load(p, map_location="cpu", weights_only=False)["weights"] for p in paths]
    t0 = time.perf_counter()
    mean_m, max_m = pairwise_cosine_matrix(carts)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n=== Natural Subspace Orthogonality Matrix (mean |cos| across {len(carts[0])} matrices, {ms:.1f} ms CPU) ===")
    print("              " + "  ".join(f"{n:>13s}" for n in names))
    for i, ni in enumerate(names):
        print(f"{ni:>12s}  " + "  ".join(f"{mean_m[i][j]:13.5f}" for j in range(len(names))))
    off = [mean_m[i][j] for i in range(len(names)) for j in range(i + 1, len(names))]
    off_max = [max_m[i][j] for i in range(len(names)) for j in range(i + 1, len(names))]
    if off:
        avg_c = sum(off) / len(off)
        print(f"\nSummary: mean pairwise |cos| = {avg_c:.5f} ({100*(1-avg_c):.2f}% naturally orthogonal) | max matrix |cos| = {max(off_max):.5f}")


def cmd_orthogonalize(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.cartridges]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    carts = [c["weights"] for c in ckpts]
    before_m, _ = pairwise_cosine_matrix(carts)
    t0 = time.perf_counter()
    ortho_carts = orthogonalize_cartridges_gs_svd(carts)
    ms = (time.perf_counter() - t0) * 1000.0
    after_m, _ = pairwise_cosine_matrix(ortho_carts)
    b_off = [before_m[i][j] for i in range(len(carts)) for j in range(i + 1, len(carts))]
    a_off = [after_m[i][j] for i in range(len(carts)) for j in range(i + 1, len(carts))]
    print(f"Exact Output-Subspace Gram-Schmidt complete in {ms:.1f} ms CPU:")
    print(f"  Mean pairwise |cos|: {sum(b_off)/len(b_off):.5f} -> {sum(a_off)/len(a_off):.6f}!")
    for p, ckpt, ow in zip(paths, ckpts, ortho_carts):
        out_p = out_dir / f"{p.stem}_ortho.pt"
        new_ckpt = dict(ckpt)
        new_ckpt["weights"] = ow
        new_ckpt["orthogonalized"] = True
        torch.save(new_ckpt, out_p)
        print(f"  Saved -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="OrthoCartridges CLI — Inspect & Orthogonalize 10 MB Weight-Space Skill Cartridges")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect metadata & parameter norms of 10 MB cartridge(s)")
    p_ins.add_argument("cartridges", nargs="+")
    p_ins.set_defaults(func=cmd_inspect)

    p_oc = sub.add_parser("ortho-check", help="Compute exact N×N pairwise |cos(ΔW_i, ΔW_j)| matrix on CPU")
    p_oc.add_argument("cartridges", nargs="+")
    p_oc.set_defaults(func=cmd_ortho_check)

    p_og = sub.add_parser("orthogonalize", help="Apply Exact Output-Subspace Gram-Schmidt Projection & save")
    p_og.add_argument("cartridges", nargs="+")
    p_og.add_argument("--out-dir", required=True)
    p_og.set_defaults(func=cmd_orthogonalize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
