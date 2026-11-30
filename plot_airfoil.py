"""
Airfoil geometry tool: plots an airfoil from a Selig-format .dat file and outputs the
spar heights needed by the WP4.2 stiffness solver.

Selig format: name line, then x/c y/c pairs running TE -> upper surface -> LE ->
lower surface -> TE.

Outputs
-------
1. Figure
   Top panel:    airfoil shape (true aspect ratio), mean camber line, spars labelled with
                 their height, and the rear-spar limits set by the Fowler flap and aileron
                 chords (shaded = no-go region for the rear spar).
   Bottom panel: thickness t(x)/c and camber, with the spar heights marked.
2. Console table: x/c, h/c, h/t_max, upper/lower surface y/c at each spar,
   and h in metres when a chord is given.
3. CSV file (--csv): the same table, for the report or other scripts.
4. Importable functions: airfoil_geometry() and spar_heights() return everything as
   Python data, e.g. for the stiffness solver:

       from plot_airfoil import spar_heights
       sp = spar_heights("rae2822.dat", [0.20, 0.60])
       h_fs_factor, h_rs_factor = sp[0]["h_tmax"], sp[1]["h_tmax"]

Spar height definition: the vertical distance between the upper and lower surface at
the spar's x/c (h = y_upper - y_lower). This matches the trapezoidal wing box
idealisation in the WP4 reader (Fig. 1).

Usage:
    python plot_airfoil.py                                   # rae2822.dat, spars 0.20 / 0.60
    python plot_airfoil.py rae2822.dat --spars 0.15 0.40 0.60
    python plot_airfoil.py rae2822.dat --chord 5.95 --csv spar_heights.csv --save airfoil.png
"""

import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------------------------ geometry
def read_selig(path):
    """Return (name, x, y) from a Selig-format airfoil file."""
    with open(path) as f:
        name = f.readline().strip()
        data = np.loadtxt(f)
    return name, data[:, 0], data[:, 1]


def split_surfaces(x, y):
    """Split at the leading edge (minimum x). Both surfaces are returned with x ascending."""
    i_le = int(np.argmin(x))
    xu, yu = x[: i_le + 1][::-1], y[: i_le + 1][::-1]   # upper: TE->LE in file, reversed
    xl, yl = x[i_le:], y[i_le:]                          # lower: LE->TE in file
    return (xu, yu), (xl, yl)


def airfoil_geometry(path, n=400):
    """Read an airfoil and return its geometry as a dict.

    Thickness and camber are evaluated on a cosine-spaced grid (dense near LE and TE),
    with linear interpolation between the data points of each surface.
    """
    name, x, y = read_selig(path)
    upper, lower = split_surfaces(x, y)
    xc = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    yu = np.interp(xc, *upper)
    yl = np.interp(xc, *lower)
    t = yu - yl
    camber = 0.5 * (yu + yl)
    i_t, i_c = int(np.argmax(t)), int(np.argmax(camber))
    return dict(name=name, x=x, y=y, upper=upper, lower=lower,
                xc=xc, yu=yu, yl=yl, t=t, camber=camber,
                t_max=float(t[i_t]), x_tmax=float(xc[i_t]),
                camber_max=float(camber[i_c]), x_camber_max=float(xc[i_c]))


def spar_heights(geom_or_path, spars, chord=None):
    """Spar heights at the given x/c positions.

    Returns a list of dicts, one per spar:
        x_c      spar position x/c [-]
        y_upper  upper surface y/c at the spar [-]
        y_lower  lower surface y/c at the spar [-]
        h_c      spar height h/c [-]
        h_tmax   spar height as a fraction of t_max [-]  (= h_*_factor in the stiffness solver)
        h_m      spar height [m]  (only if chord [m] is given)
    """
    g = airfoil_geometry(geom_or_path) if isinstance(geom_or_path, str) else geom_or_path
    out = []
    for xs in spars:
        yu = float(np.interp(xs, *g["upper"]))
        yl = float(np.interp(xs, *g["lower"]))
        h = yu - yl
        row = dict(x_c=xs, y_upper=yu, y_lower=yl, h_c=h, h_tmax=h / g["t_max"])
        if chord is not None:
            row["h_m"] = h * chord
        out.append(row)
    return out


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Visualise a Selig-format airfoil and output spar heights.")
    ap.add_argument("file", nargs="?", default="rae2822.dat")
    ap.add_argument("--spars", type=float, nargs="*", default=[0.20, 0.60],
                    help="spar positions x/c (default: 0.20 0.60); pass none to skip")
    ap.add_argument("--flap-chord", type=float, default=0.40,
                    help="Fowler flap chord ratio c_f/c (WP3 Table 5.2: 0.40)")
    ap.add_argument("--aileron-chord", type=float, default=0.30,
                    help="aileron chord ratio c_a/c (WP3 Table 5.2: 0.30)")
    ap.add_argument("--clearance", type=float, default=0.0,
                    help="extra x/c gap between rear spar and flap/aileron cove (default 0)")
    ap.add_argument("--chord", type=float, default=None,
                    help="local chord [m] to also give spar heights in metres (e.g. root 5.95, tip 1.74)")
    ap.add_argument("--csv", default=None, help="write the spar height table to this CSV file")
    ap.add_argument("--save", default=None, help="save figure to this file instead of showing it")
    args = ap.parse_args()

    g = airfoil_geometry(args.file)
    spars = spar_heights(g, args.spars or [], chord=args.chord)

    # Rear spar must sit ahead of the trailing-edge devices. A straight rear spar has to
    # clear both, so the most forward limit (normally the flap) is the binding one.
    limits = [
        (1.0 - args.flap_chord - args.clearance, f"Flap limit (c_f/c = {args.flap_chord:.2f})", "#8E44AD"),
        (1.0 - args.aileron_chord - args.clearance, f"Aileron limit (c_a/c = {args.aileron_chord:.2f})", "#16A085"),
    ]
    x_rs_max = min(xl for xl, _, _ in limits)

    # ---- console output ----
    print(f"{g['name']}  ({len(g['x'])} points)")
    print(f"  max thickness t/c = {g['t_max']:.4f} at x/c = {g['x_tmax']:.3f}")
    print(f"  max camber        = {g['camber_max']:.4f} at x/c = {g['x_camber_max']:.3f}")
    print(f"  rear spar limit:  x/c <= {x_rs_max:.3f}")
    if spars:
        hdr = f"  {'x/c':>6s} {'y_up/c':>8s} {'y_lo/c':>8s} {'h/c':>7s} {'h/t_max':>8s}"
        if args.chord is not None:
            hdr += f" {'h [m]':>7s}   (c = {args.chord:g} m)"
        print("\n  Spar heights")
        print(hdr)
        for s in spars:
            line = (f"  {s['x_c']:6.3f} {s['y_upper']:8.4f} {s['y_lower']:8.4f} "
                    f"{s['h_c']:7.4f} {s['h_tmax']:8.3f}")
            if args.chord is not None:
                line += f" {s['h_m']:7.4f}"
            print(line)
        if len(spars) >= 2:
            print(f"  box width (front to rear spar): {spars[-1]['x_c'] - spars[0]['x_c']:.3f} c")
        for s in spars:
            if s["x_c"] > x_rs_max:
                print(f"  WARNING: spar at x/c = {s['x_c']:.3f} lies inside the flap/aileron region")

    if args.csv and spars:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(spars[0].keys()))
            w.writeheader()
            w.writerows(spars)
        print(f"  saved {args.csv}")

    # ---- figure ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True,
                                   gridspec_kw={"height_ratios": [1.3, 1]})

    # shape
    ax1.fill(g["x"], g["y"], color="#cfe0f3", zorder=1)
    ax1.plot(g["x"], g["y"], color="#0055A4", lw=1.6, zorder=3, label="Surface")
    ax1.plot(g["x"], g["y"], "o", ms=2.2, color="#0055A4", alpha=0.5, zorder=3, label="Data points")
    ax1.plot(g["xc"], g["camber"], "--", color="#C0392B", lw=1.2, zorder=2, label="Mean camber line")
    ax1.plot([0, 1], [0, 0], color="gray", lw=0.7, zorder=2, label="Chord line")
    for xl, lab, col in limits:
        for ax in (ax1, ax2):
            ax.axvline(xl, color=col, ls="--", lw=1.4, zorder=5, label=lab if ax is ax1 else None)
            ax.axvspan(xl, 1.0, color=col, alpha=0.08, zorder=0)
    for k, s in enumerate(spars):
        ax1.plot([s["x_c"]] * 2, [s["y_lower"], s["y_upper"]],
                 color="#E67E22", lw=2.6, zorder=6, label="Spars" if k == 0 else None)
        txt = f"{s['x_c']:.0%}: h/c = {s['h_c']:.4f} ({s['h_tmax']:.3f} t_max)"
        if args.chord is not None:
            txt += f", {s['h_m']*1e3:.0f} mm"
        ax1.annotate(txt, (s["x_c"], s["y_upper"]), textcoords="offset points",
                     xytext=(0, 6), ha="center", fontsize=7.5, color="#B35900", zorder=7,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax1.set_aspect("equal")
    ax1.set_ylim(min(g["y"]) - 0.015, max(g["y"]) + 0.03)
    ax1.set_ylabel("y/c [-]")
    ax1.set_title(f"{g['name']}:  t/c = {g['t_max']:.1%} at x/c = {g['x_tmax']:.2f}",
                  fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8, ncol=4, frameon=False)
    ax1.grid(True, ls=":", alpha=0.6)

    # distributions
    ax2.plot(g["xc"], g["t"], color="#0055A4", lw=1.6, label="Thickness t/c")
    ax2.plot(g["xc"], g["camber"], color="#C0392B", lw=1.6, label="Camber")
    ax2.plot(g["x_tmax"], g["t_max"], "o", color="#0055A4")
    ax2.annotate(f"t_max/c = {g['t_max']:.4f}", (g["x_tmax"], g["t_max"]),
                 textcoords="offset points", xytext=(8, -12), fontsize=8)
    for k, s in enumerate(spars):
        ax2.axvline(s["x_c"], color="#E67E22", ls=":", lw=1.0)
        ax2.plot(s["x_c"], s["h_c"], "s", color="#E67E22", ms=6, zorder=6,
                 label="Spar height h/c" if k == 0 else None)
        ax2.annotate(f"{s['h_c']:.4f}", (s["x_c"], s["h_c"]), textcoords="offset points",
                     xytext=(7, 4), fontsize=8, color="#B35900")
    ax2.set_xlabel("x/c [-]")
    ax2.set_ylabel("[-]")
    ax2.set_xlim(-0.02, 1.02)
    ax2.legend(fontsize=8, frameon=False, loc="upper left")
    ax2.grid(True, ls=":", alpha=0.6)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=200, bbox_inches="tight")
        print(f"  saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
