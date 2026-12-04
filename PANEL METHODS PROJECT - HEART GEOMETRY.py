import subprocess
from pathlib import Path as SysPath

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path

from COMPUTE_IJ_SPM import COMPUTE_IJ_SPM
from COMPUTE_KL_VPM import COMPUTE_KL_VPM
from STREAMLINE_SPM import STREAMLINE_SPM
from STREAMLINE_VPM import STREAMLINE_VPM

BASE_DIR = SysPath(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

V_INF, ALPHA_DEG, RHO, CHORD = 1.0, 0.0, 1.225, 1.0
N_SPM, N_VPM_HALF = 160, 20
VPM_STUDY = (10, 20, 30, 40, 60, 80)
CUSP_RADIUS = 0.04
GRID_NX, GRID_NY = 130, 110
QUIVER_STEP = 9
CP_VECTOR_SCALE, CP_VECTOR_MAX = 0.05, 0.22
SHOW_FIGURES = True


# ------------------------------------------------------------------ geometry
def heart_upper_half(n_half, dense=8000):
    t = np.linspace(0.0, np.pi, dense)
    x_raw = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    y_raw = 16 * np.sin(t) ** 3

    scale = x_raw.max() - x_raw.min()
    x = (x_raw - x_raw.min()) / scale
    y = y_raw / scale

    dist = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    s = np.linspace(0.0, dist[-1], n_half + 1)
    return np.interp(s, dist, x), np.interp(s, dist, y)


def make_heart(n_panels):
    n_half = n_panels // 2
    xh, yh = heart_upper_half(n_half)
    XB = np.concatenate((xh, xh[-2::-1]))
    YB = np.concatenate((-yh, yh[-2::-1]))
    return XB, YB


def cleft_point():
    xh, _ = heart_upper_half(2)
    return float(xh[0]), 0.0


def away_from_cusp(XC, YC):
    cx, cy = cleft_point()
    return np.hypot(XC - cx, YC - cy) > CUSP_RADIUS


def make_panels(XB, YB, alpha_deg=ALPHA_DEG):
    XC = 0.5 * (XB[:-1] + XB[1:])
    YC = 0.5 * (YB[:-1] + YB[1:])
    dx, dy = XB[1:] - XB[:-1], YB[1:] - YB[:-1]
    S = np.hypot(dx, dy)
    phi = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    delta = np.mod(phi + np.pi / 2.0, 2.0 * np.pi)
    beta = np.mod(delta - np.deg2rad(alpha_deg), 2.0 * np.pi)
    return XC, YC, S, phi, delta, beta


def arc_length_from_tip(XB, YB):
    n_half = (len(XB) - 1) // 2
    seg = np.hypot(np.diff(XB), np.diff(YB))
    s_pts = np.concatenate(([0.0], np.cumsum(seg)))
    s_tip = s_pts[n_half]
    s_signed = np.where(np.arange(len(s_pts)) <= n_half,
                         -(s_tip - s_pts) / s_tip, (s_pts - s_tip) / s_tip)
    return s_signed, 0.5 * (s_signed[:-1] + s_signed[1:])


# --------------------------------------------------------- source panel method
def solve_source_panel(XB, YB):
    XC, YC, S, phi, delta, beta = make_panels(XB, YB)
    n = len(XC)

    I, J = COMPUTE_IJ_SPM(XC, YC, XB, YB, phi, S)
    A = I + np.pi * np.eye(n)
    b = -2.0 * np.pi * V_INF * np.cos(beta)
    lam = np.linalg.solve(A, b)

    Vt = V_INF * np.sin(beta) + (J @ lam) / (2.0 * np.pi)
    Cp = 1.0 - (Vt / V_INF) ** 2

    alpha = np.deg2rad(ALPHA_DEG)
    CN = -Cp * S * np.sin(beta)
    CA = -Cp * S * np.cos(beta)
    CL = np.sum(CN) * np.cos(alpha) - np.sum(CA) * np.sin(alpha)
    CD = np.sum(CN) * np.sin(alpha) + np.sum(CA) * np.cos(alpha)

    keep = away_from_cusp(XC, YC)
    CD_no_cusp = np.sum(CA[keep])

    return {
        "XB": XB, "YB": YB, "XC": XC, "YC": YC, "S": S, "phi": phi, "delta": delta,
        "lambda": lam, "Cp": Cp, "CL": CL, "CD": CD, "CD_no_cusp": CD_no_cusp,
        "n_cusp_panels": int((~keep).sum()), "source_sum": np.sum(lam * S),
        "bc_residual": np.max(np.abs(A @ lam - b)), "cond": np.linalg.cond(A),
    }


# --------------------------------------------------------- vortex panel method
def solve_vortex_panel_upper_half(n_half=N_VPM_HALF):
    n_half = int(n_half)
    n_full = 2 * n_half

    XB, YB = make_heart(n_full)
    XC, YC, S, phi, delta, beta = make_panels(XB, YB)
    K, L = COMPUTE_KL_VPM(XC, YC, XB, YB, phi, S)

    upper = np.arange(n_half, n_full)
    A_half = np.zeros((n_half, n_half))
    for row, i in enumerate(upper):
        for k in range(n_half):
            A_half[row, k] = K[i, n_half - 1 - k] - K[i, n_half + k]

    b_half = -2.0 * np.pi * V_INF * np.cos(beta[upper])
    gamma_upper = np.linalg.solve(A_half, b_half)

    gamma_full = np.empty(n_full)
    gamma_full[n_half:] = gamma_upper
    gamma_full[:n_half] = -gamma_upper[::-1]

    Vt = V_INF * np.sin(beta) - (L @ gamma_full) / (2.0 * np.pi) + gamma_full / 2.0
    Cp = 1.0 - (Vt / V_INF) ** 2

    circulation = np.sum(gamma_full * S)
    CL_kj = 2.0 * circulation / (V_INF * CHORD)

    return {
        "n_half": n_half, "n_full": n_full, "XB": XB, "YB": YB, "XC": XC, "YC": YC,
        "S": S, "phi": phi, "delta": delta, "gamma_full": gamma_full, "Cp": Cp,
        "XC_upper": XC[upper], "YC_upper": YC[upper], "Cp_upper": Cp[upper],
        "delta_upper": delta[upper], "circulation": circulation, "CL_kj": CL_kj,
        "bc_residual": np.max(np.abs(A_half @ gamma_upper - b_half)),
        "cond": np.linalg.cond(A_half),
    }


# ------------------------------------------------------------------ flow field
def make_grid():
    x = np.linspace(-0.40, 1.50, GRID_NX)
    y = np.linspace(-0.85, 0.85, GRID_NY)
    return np.meshgrid(x, y)


def inside_body(XX, YY, XB, YB):
    poly = Path(np.column_stack((XB, YB)))
    pts = np.column_stack((XX.ravel(), YY.ravel()))
    return poly.contains_points(pts).reshape(XX.shape)


def field_from_velocity(U, V):
    speed = np.sqrt(U ** 2 + V ** 2)
    Cp = 1.0 - (speed / V_INF) ** 2
    dp = 0.5 * RHO * V_INF ** 2 * Cp
    return speed, Cp, dp


def source_flow_field(spm):
    XX, YY = make_grid()
    U, V = np.full_like(XX, np.nan), np.full_like(YY, np.nan)
    solid = inside_body(XX, YY, spm["XB"], spm["YB"])
    alpha = np.deg2rad(ALPHA_DEG)

    for r in range(XX.shape[0]):
        for c in range(XX.shape[1]):
            if solid[r, c]:
                continue
            Mx, My = STREAMLINE_SPM(XX[r, c], YY[r, c], spm["XB"], spm["YB"], spm["phi"], spm["S"])
            U[r, c] = V_INF * np.cos(alpha) + np.sum(spm["lambda"] * Mx) / (2.0 * np.pi)
            V[r, c] = V_INF * np.sin(alpha) + np.sum(spm["lambda"] * My) / (2.0 * np.pi)

    speed, Cp, dp = field_from_velocity(U, V)
    return {"XX": XX, "YY": YY, "U": U, "V": V, "speed": speed, "Cp": Cp, "dp": dp}


def vortex_flow_field(vpm):
    XX, YY = make_grid()
    U, V = np.full_like(XX, np.nan), np.full_like(YY, np.nan)
    solid = inside_body(XX, YY, vpm["XB"], vpm["YB"])
    alpha = np.deg2rad(ALPHA_DEG)

    for r in range(XX.shape[0]):
        for c in range(XX.shape[1]):
            if solid[r, c]:
                continue
            Nx, Ny = STREAMLINE_VPM(XX[r, c], YY[r, c], vpm["XB"], vpm["YB"], vpm["phi"], vpm["S"])
            U[r, c] = V_INF * np.cos(alpha) - np.sum(vpm["gamma_full"] * Nx) / (2.0 * np.pi)
            V[r, c] = V_INF * np.sin(alpha) - np.sum(vpm["gamma_full"] * Ny) / (2.0 * np.pi)

    speed, Cp, dp = field_from_velocity(U, V)
    return {"XX": XX, "YY": YY, "U": U, "V": V, "speed": speed, "Cp": Cp, "dp": dp}


# ----------------------------------------------------------------------- xfoil
def write_dat_file(XB, YB, filename="heart_210011205.dat"):
    path = BASE_DIR / filename
    with open(path, "w") as f:
        f.write("HEART_210011205\n")
        for x, y in zip(XB[::-1], YB[::-1]):
            f.write(f"{x:.10f}  {y:.10f}\n")
    return path


def run_xfoil(dat_path):
    exe = BASE_DIR / "xfoil.exe"
    cp_file = BASE_DIR / "xfoil_cp_210011205.txt"

    if not exe.exists():
        print("  XFOIL skipped: xfoil.exe not found.")
        return None
    if cp_file.exists():
        cp_file.unlink()

    commands = (f"LOAD {dat_path.name}\n"
                "PANE\n"
                "OPER\n"
                f"ALFA {ALPHA_DEG}\n"
                f"CPWR {cp_file.name}\n"
                "\nQUIT\n")

    try:
        subprocess.run([str(exe)], input=commands, text=True,
                        capture_output=True, cwd=BASE_DIR, timeout=90)
    except Exception as exc:
        print(f"  XFOIL skipped: {exc}")
        return None

    if not cp_file.exists():
        print("  XFOIL ran but produced no Cp file.")
        return None

    x, y, cp = [], [], []
    with open(cp_file) as f:
        for line in f.readlines()[3:]:
            if len(line) < 27:
                continue
            try:
                xv, yv, cv = float(line[0:10]), float(line[10:19]), float(line[19:28])
            except ValueError:
                continue
            x.append(xv); y.append(yv); cp.append(cv)

    if len(x) < 10:
        print("  XFOIL Cp file could not be interpreted.")
        return None

    print(f"  XFOIL finished: {len(x)} surface points read.")
    return {"x": np.array(x), "y": np.array(y), "Cp": np.array(cp)}


def xfoil_on_surface(xfoil):
    if xfoil is None:
        return None, None
    x, y, cp = xfoil["x"][::-1], xfoil["y"][::-1], xfoil["Cp"][::-1]
    s, _ = arc_length_from_tip(x, y)
    return s, cp


def cp_rmse(s_model, cp_model, xfoil, keep=None):
    s_ref, cp_ref = xfoil_on_surface(xfoil)
    if s_ref is None or len(s_ref) < 2:
        return np.nan

    sm, cm = np.asarray(s_model, float), np.asarray(cp_model, float)
    if keep is not None:
        sm, cm = sm[keep], cm[keep]
    if len(sm) == 0:
        return np.nan

    order = np.argsort(s_ref)
    cp_target = np.interp(sm, s_ref[order], cp_ref[order])
    return float(np.sqrt(np.mean((cm - cp_target) ** 2)))


# --------------------------------------------------------------------- plots
def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    print(f"  saved  outputs/{filename}")


def draw_body(ax, XB, YB, color="0.85"):
    ax.fill(XB, YB, color, edgecolor="black", linewidth=1.3, zorder=4)


def plot_geometry(spm, vpm):
    cx, cy = cleft_point()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    ax1.plot(spm["XB"], spm["YB"], "k.-", ms=3, lw=1.0, label="panel boundary points")
    ax1.plot(spm["XC"], spm["YC"], "rx", ms=3, label="control points")
    ax1.plot(0.0, 0.0, "go", ms=8, label="sharp tip (front)")
    ax1.plot(cx, cy, "mo", ms=8, label="cusp / cleft (rear)")
    ax1.set_title(f"Heart geometry - complete body\n{len(spm['XC'])} source panels")
    ax1.legend(loc="lower right", fontsize=8)

    n = vpm["n_half"]
    ax2.plot(vpm["XB"], vpm["YB"], "0.7", lw=1.0, label="full body (reference)")
    ax2.plot(vpm["XB"][n:], vpm["YB"][n:], "b.-", ms=5, lw=1.6, label="solved UPPER half")
    ax2.plot(vpm["XC_upper"], vpm["YC_upper"], "rx", ms=4, label="control points")
    ax2.axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax2.set_title(f"Vortex panel method - upper half only\n{n} panels (symmetry used)")
    ax2.legend(loc="lower right", fontsize=8)

    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
        ax.grid(alpha=0.3)

    save_figure(fig, "01_geometry.png")


def plot_flow_field(name, field, XB, YB, f_stream, f_cp, upper_only=False):
    XX, YY, U, V = field["XX"], field["YY"], field["U"], field["V"]
    cbar_shrink = 0.60 if upper_only else 1.0
    Us, Vs = np.nan_to_num(U), np.nan_to_num(V)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_aspect("equal")
    sp = ax.contourf(XX, YY, field["speed"], levels=40, cmap="viridis")
    fig.colorbar(sp, ax=ax, shrink=cbar_shrink, label=r"velocity magnitude  $|V|/V_\infty$")

    seed_y = np.linspace(YY.min() * 0.95, YY.max() * 0.95, 30)
    seeds = np.column_stack((np.full_like(seed_y, XX.min() + 0.01), seed_y))
    ax.streamplot(XX, YY, Us, Vs, color="white", linewidth=0.8, density=3.0,
                  arrowsize=0.8, start_points=seeds)

    s = QUIVER_STEP
    ax.quiver(XX[::s, ::s], YY[::s, ::s], U[::s, ::s], V[::s, ::s],
              color="black", scale=28, width=0.0022, zorder=5)

    draw_body(ax, XB, YB)
    ax.set_title(f"{name}: streamlines and velocity field  "
                 rf"($V_\infty$ = {V_INF:.1f} m/s, $\alpha$ = {ALPHA_DEG:.0f}$^\circ$)")
    ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    if upper_only:
        ax.set_ylim(-0.06, YY.max())
    save_figure(fig, f_stream)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_aspect("equal")
    cp_plot = np.clip(field["Cp"], -3.0, 1.0)
    cf = ax.contourf(XX, YY, cp_plot, levels=np.linspace(-3.0, 1.0, 41), cmap="coolwarm_r")
    fig.colorbar(cf, ax=ax, shrink=cbar_shrink, label=r"pressure coefficient  $C_p$")
    ax.contour(XX, YY, cp_plot, levels=10, colors="black", linewidths=0.4, alpha=0.5)

    draw_body(ax, XB, YB, color="0.35")
    q = 0.5 * RHO * V_INF ** 2
    ax.set_title(f"{name}: pressure field   " rf"($p-p_\infty = {q:.3f}\,C_p$ Pa)")
    ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    if upper_only:
        ax.set_ylim(-0.06, YY.max())
    save_figure(fig, f_cp)


def plot_surface_cp(spm, vpm, xfoil):
    s_ref, cp_ref = xfoil_on_surface(xfoil)
    _, s_spm = arc_length_from_tip(spm["XB"], spm["YB"])
    n = len(spm["XC"]) // 2

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(s_spm[n:], spm["Cp"][n:], "b-", lw=1.6, label="SPM upper surface")
    ax.plot(-s_spm[:n], spm["Cp"][:n], "g--", lw=1.3, label="SPM lower surface")
    if s_ref is not None:
        up = s_ref >= 0.0
        ax.plot(s_ref[up], cp_ref[up], "r-", lw=2.0, alpha=0.7, label="XFOIL upper surface")

    keep = away_from_cusp(spm["XC"], spm["YC"])
    ax.set_ylim(1.15, min(spm["Cp"][keep].min(), -1.0) * 1.25)
    ax.axvline(1.0, color="m", ls=":", lw=1.5)
    ax.annotate("cusp: Cp spike is singular and runs off-scale",
                xy=(0.99, ax.get_ylim()[1] * 0.80), color="m", fontsize=8.5, ha="right", va="center")
    ax.set_xlabel("arc length from the sharp tip   (0 = tip,  1 = cusp)")
    ax.set_ylabel(r"$C_p$")
    ax.set_title("Surface pressure distribution - Source Panel Method vs XFOIL")
    ax.grid(alpha=0.3); ax.legend()
    save_figure(fig, "06_spm_surface_cp_vs_xfoil.png")

    _, s_vpm = arc_length_from_tip(vpm["XB"], vpm["YB"])
    s_vpm_up = s_vpm[vpm["n_half"]:]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(s_vpm_up, vpm["Cp_upper"], "bs-", ms=4, lw=1.5, label=f"VPM upper half ({vpm['n_half']} panels)")
    ax.plot(s_spm[n:], spm["Cp"][n:], "0.5", ls=":", lw=1.5, label="SPM upper surface")
    if s_ref is not None:
        up = s_ref >= 0.0
        ax.plot(s_ref[up], cp_ref[up], "r-", lw=2.0, alpha=0.7, label="XFOIL upper surface")

    keep_v = away_from_cusp(vpm["XC_upper"], vpm["YC_upper"])
    keep_s = away_from_cusp(spm["XC"][n:], spm["YC"][n:])
    ax.set_ylim(1.15, min(vpm["Cp_upper"][keep_v].min(), spm["Cp"][n:][keep_s].min(), -1.0) * 1.25)
    ax.axvline(1.0, color="m", ls=":", lw=1.5)
    ax.annotate("cusp", xy=(0.99, ax.get_ylim()[1] * 0.85), color="m", fontsize=9, ha="right", va="center")
    ax.set_xlabel("arc length from the sharp tip   (0 = tip,  1 = cusp)")
    ax.set_ylabel(r"$C_p$")
    ax.set_title("Surface pressure distribution - Vortex Panel Method (upper half) vs XFOIL")
    ax.grid(alpha=0.3); ax.legend()
    save_figure(fig, "07_vpm_surface_cp_vs_xfoil.png")


def draw_cp_vectors(ax, XC, YC, delta, Cp, arrows=False, min_length=0.0):
    for i in range(len(Cp)):
        true_length = abs(Cp[i]) * CP_VECTOR_SCALE
        length = min(max(true_length, min_length), CP_VECTOR_MAX)
        style = ":" if not np.isclose(length, true_length) else "-"
        x0, y0 = XC[i], YC[i]
        x1, y1 = x0 + length * np.cos(delta[i]), y0 + length * np.sin(delta[i])
        col = "red" if Cp[i] < 0.0 else "blue"

        if arrows:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, linestyle=style,
                                        shrinkA=0, shrinkB=0, mutation_scale=11), zorder=6)
        else:
            ax.plot([x0, x1], [y0, y1], color=col, lw=1.2, ls=style, zorder=6)


def plot_cp_vectors(spm, vpm):
    legend = [Line2D([0], [0], color="blue", lw=2, label=r"$C_p \geq 0$  (pressure)"),
              Line2D([0], [0], color="red", lw=2, label=r"$C_p < 0$  (suction)"),
              Line2D([0], [0], color="0.4", lw=1.5, ls=":", label="dotted = drawing limit only")]

    fig, ax = plt.subplots(figsize=(9, 7))
    draw_body(ax, spm["XB"], spm["YB"], color="0.90")
    draw_cp_vectors(ax, spm["XC"], spm["YC"], spm["delta"], spm["Cp"])
    ax.set_aspect("equal"); ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    ax.set_title(r"$C_p$ vector plot - Source Panel Method (complete body)")
    ax.legend(handles=legend, loc="upper left", fontsize=9)
    save_figure(fig, "08_spm_cp_vectors.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_body(ax, vpm["XB"], vpm["YB"], color="0.93")
    draw_cp_vectors(ax, vpm["XC_upper"], vpm["YC_upper"], vpm["delta_upper"], vpm["Cp_upper"],
                    arrows=True, min_length=0.020)
    ax.plot(vpm["XC_upper"], vpm["YC_upper"], "ko", ms=3, zorder=7)
    ax.axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax.set_ylim(-0.10, 0.95)
    ax.set_aspect("equal"); ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    ax.set_title(r"$C_p$ vector plot - Vortex Panel Method (upper half only)")
    ax.legend(handles=legend, loc="upper left", fontsize=9)
    save_figure(fig, "09_vpm_cp_vectors.png")


# --------------------------------------------------------------------- summary
def cusp_convergence_study():
    rows = []
    for n in (80, 120, 160, 240):
        XB, YB = make_heart(n)
        s = solve_source_panel(XB, YB)
        keep = away_from_cusp(s["XC"], s["YC"])
        rows.append((n, s["Cp"].min(), s["Cp"][keep].min(), s["source_sum"], s["CD_no_cusp"]))
    return rows


def panel_sensitivity_table(xfoil):
    rows = []
    for n in VPM_STUDY:
        v = solve_vortex_panel_upper_half(n)
        _, s_v = arc_length_from_tip(v["XB"], v["YB"])
        s_up = s_v[v["n_half"]:]
        keep = away_from_cusp(v["XC_upper"], v["YC_upper"])
        rows.append((n, v["cond"], v["Cp_upper"][keep].min(),
                     cp_rmse(s_up, v["Cp_upper"], xfoil, keep=keep)))
    return rows


def build_summary(spm, vpm, spm_field, xfoil, vpm_rows, cusp_rows):
    L = []
    add = L.append
    cx, _ = cleft_point()
    keep_spm = away_from_cusp(spm["XC"], spm["YC"])

    add("=" * 72)
    add(" PANEL METHODS PROJECT - RESULTS SUMMARY")
    add(" Student ID : 210011205      Geometry : HEART")
    add("=" * 72)
    add(f"\nFLOW CONDITIONS\n  V_inf = {V_INF:.3f} m/s   alpha = {ALPHA_DEG:.1f} deg   rho = {RHO:.3f} kg/m^3")
    add(f"\nGEOMETRY\n  sharp tip at x/c = 0.000   cusp at x/c = {cx:.4f}   max half-thickness = {np.max(np.abs(spm['YB'])):.4f} c\n")

    add("-" * 72)
    add("STEP 3 - SOURCE PANEL METHOD (complete body)")
    add("-" * 72)
    add(f"  panels = {len(spm['XC'])}   cond(A) = {spm['cond']:.2f}   BC residual = {spm['bc_residual']:.3e}")
    add(f"  sum(lambda*S) = {spm['source_sum']:.3e}   (0 for a closed body)")
    add(f"  Cp_max = {spm['Cp'].max():.4f}   Cp_min (no cusp) = {spm['Cp'][keep_spm].min():.4f}   Cp_min (with cusp) = {spm['Cp'].min():.4f}")
    add(f"  CL = {spm['CL']:.6f}   CD = {spm['CD']:.6f}   CD (no cusp panels) = {spm['CD_no_cusp']:.6f}")
    dp = spm_field["dp"]
    add(f"  pressure field: max {np.nanmax(dp):+.4f} Pa, min {np.nanmin(dp):+.4f} Pa\n")

    add("-" * 72)
    add("STEP 4 - VORTEX PANEL METHOD (upper half only)")
    add("-" * 72)
    keep_vpm = away_from_cusp(vpm["XC_upper"], vpm["YC_upper"])
    add(f"  panels = {vpm['n_half']}   cond(A) = {vpm['cond']:.2f}   BC residual = {vpm['bc_residual']:.3e}")
    add(f"  Gamma = {vpm['circulation']:.3e}   CL (Kutta-Joukowski) = {vpm['CL_kj']:.3e}")
    add(f"  Cp_min (no cusp) = {vpm['Cp_upper'][keep_vpm].min():.4f}\n")

    add("-" * 72)
    add("STEP 7 - COMPARISON AGAINST XFOIL")
    add("-" * 72)
    if xfoil is None:
        add("  XFOIL data not available.")
    else:
        _, s_spm = arc_length_from_tip(spm["XB"], spm["YB"])
        _, s_vpm = arc_length_from_tip(vpm["XB"], vpm["YB"])
        s_vpm_up = s_vpm[vpm["n_half"]:]
        add(f"  XFOIL points = {len(xfoil['x'])}")
        add(f"  SPM Cp RMSE (no cusp) = {cp_rmse(s_spm, spm['Cp'], xfoil, keep=keep_spm):.4f}")
        add(f"  SPM Cp RMSE (whole surface) = {cp_rmse(s_spm, spm['Cp'], xfoil):.4f}")
        add(f"  VPM Cp RMSE (no cusp) = {cp_rmse(s_vpm_up, vpm['Cp_upper'], xfoil, keep=keep_vpm):.4f}")
    add("")

    add("-" * 72)
    add("CUSP CONVERGENCE STUDY (source panel method)")
    add("-" * 72)
    add("  panels   Cp_min(all)   Cp_min(no cusp)   sum(lam*S)   CD(no cusp)")
    for n, cp_all, cp_far, bal, cd_far in cusp_rows:
        add(f"  {n:6d}   {cp_all:10.2f}   {cp_far:14.4f}   {bal:10.2e}   {cd_far:10.4f}")
    add("")

    add("-" * 72)
    add(f"VPM PANEL-COUNT SENSITIVITY (N_VPM_HALF = {N_VPM_HALF})")
    add("-" * 72)
    add("  n_half   cond(A)   Cp_min   RMSE vs XFOIL")
    for n, cond, cpmin, rmse in vpm_rows:
        rmse_txt = "n/a" if not np.isfinite(rmse) else f"{rmse:.4f}"
        add(f"  {n:5d}   {cond:8.1f}   {cpmin:7.4f}   {rmse_txt}")
    add("=" * 72)
    return L


# --------------------------------------------------------------------- main
def main():
    print("PANEL METHODS PROJECT - HEART - ID 210011205")
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\n[STEP 2] geometry")
    XB, YB = make_heart(N_SPM)

    print("[STEP 3] source panel method")
    spm = solve_source_panel(XB, YB)

    print("[STEP 4] vortex panel method")
    vpm = solve_vortex_panel_upper_half(N_VPM_HALF)

    print("[STEP 5/6] flow field")
    spm_field = source_flow_field(spm)
    vpm_field = vortex_flow_field(vpm)

    print("[STEP 7] xfoil")
    dat_path = write_dat_file(XB, YB)
    xfoil = run_xfoil(dat_path)

    print("[PLOTS]")
    plot_geometry(spm, vpm)
    plot_flow_field("Source Panel Method", spm_field, spm["XB"], spm["YB"],
                     "02_spm_streamlines_velocity.png", "03_spm_pressure_field.png")
    plot_flow_field("Vortex Panel Method (upper half)", vpm_field, vpm["XB"], vpm["YB"],
                     "04_vpm_streamlines_velocity.png", "05_vpm_pressure_field.png", upper_only=True)
    plot_surface_cp(spm, vpm, xfoil)
    plot_cp_vectors(spm, vpm)

    print("[STEP 9] convergence studies")
    cusp_rows = cusp_convergence_study()
    vpm_rows = panel_sensitivity_table(xfoil)

    text = "\n".join(build_summary(spm, vpm, spm_field, xfoil, vpm_rows, cusp_rows))
    print("\n" + text)
    with open(OUTPUT_DIR / "results_210011205.txt", "w") as f:
        f.write(text + "\n")

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
