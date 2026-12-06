import numpy as np
import pyvista as pv

Tf = np.diag([1.0, -1.0, -1.0])        # NED (z down) -> z-up for rendering (its own inverse)
BG_TOP, BG_BOT = "#0b1020", "#1c2b4a"
C_QUAD, C_LOAD, C_REF = "#f71212", "#10f15b", "#f4dc0a"


def M4(R=np.eye(3), p=np.zeros(3)):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
    return M


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def render(t, Y, pL_ref, l, save="demo.mp4", fps=30, speed=1.0, scale=1.8, trail=150):
    """t: (n,), Y: sol.y (27 x n), pL_ref: (n,3) load reference, l: cable length.
    save=None opens an interactive window instead of writing a video."""
    pL = Y[0:3].T
    pQ = pL - l * Y[6:9].T
    Rs = Y[12:21].T.reshape(-1, 3, 3)
    PL, PQ, PLr = pL @ Tf.T, pQ @ Tf.T, pL_ref @ Tf.T
    Rv = np.einsum("ij,kjl,lm->kim", Tf, Rs, Tf)
    err = np.linalg.norm(pL - pL_ref, axis=1)

    # ---- drone meshes (body frame, z-up) ----
    s = scale
    d = 0.14 * s / np.sqrt(2)
    tips = d * np.array([[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]])
    frame = pv.Cylinder(radius=0.05 * s, height=0.03 * s, direction=(0, 0, 1))
    for a, b in [(0, 1), (2, 3)]:
        frame = frame.merge(pv.Line(tips[a], tips[b]).tube(radius=0.007 * s))
    for tip in tips:
        frame = frame.merge(pv.Cylinder(center=tip, radius=0.014 * s, height=0.03 * s,
                                        direction=(0, 0, 1)))
    nose = pv.Cone(center=[0.07 * s, 0, 0.0], direction=(1, 0, 0), height=0.05 * s, radius=0.016 * s)
    r, w, h = 0.075 * s, 0.008 * s, 0.002 * s
    blades = pv.Box((-r, r, -w, w, -h, h)).merge(pv.Box((-w, w, -r, r, -h, h)))

    # ---- scene ----
    pl = pv.Plotter(off_screen=save is not None, window_size=(1920, 1080))
    pl.set_background(BG_BOT, top=BG_TOP)
    pl.enable_anti_aliasing("ssaa")
    try:
        pl.enable_shadows()
    except Exception:
        pass
    pl.add_mesh(pv.Plane(center=(0, 0, 0), i_size=5, j_size=5, i_resolution=20, j_resolution=20),
                color="#101828", show_edges=True, edge_color="#2a3a5c", opacity=0.9)

    # reference path + its projection on the floor
    pl.add_mesh(pv.Spline(PLr[::5], 400).tube(radius=0.006), color=C_REF, opacity=0.6)
    fl = PLr[::5].copy(); fl[:, 2] = 0.003
    pl.add_mesh(pv.Spline(fl, 400).tube(radius=0.004), color="white", opacity=0.15)

    # moving parts
    a_frame = pl.add_mesh(frame, color="#2b2f3a", metallic=0.6, smooth_shading=True)
    a_nose = pl.add_mesh(nose, color="#ff9f1c")
    a_rot = [pl.add_mesh(blades, color=C_QUAD, opacity=0.5) for _ in range(4)]
    a_load = pl.add_mesh(pv.Sphere(radius=0.05, theta_resolution=40, phi_resolution=40),
                         color=C_LOAD, smooth_shading=True, specular=0.9)
    a_sh_Q = pl.add_mesh(pv.Disc(outer=0.09), color="black", opacity=0.35)
    a_sh_L = pl.add_mesh(pv.Disc(outer=0.05), color="black", opacity=0.35)

    cable = pv.Line((0, 0, 0), (0, 0, 1))
    pl.add_mesh(cable, color="#cfd8e3", line_width=4, render_lines_as_tubes=True)

    def make_trail(color):
        m = pv.lines_from_points(np.zeros((trail, 3)))
        m["fade"] = np.linspace(0, 1, trail)
        pl.add_mesh(m, scalars="fade", cmap=[BG_BOT, color], show_scalar_bar=False,
                    line_width=4, render_lines_as_tubes=True)
        return m
    trQ, trL = make_trail(C_QUAD), make_trail(C_LOAD)

    def set_trail(m, P, k):
        pts = P[max(0, k - trail + 1):k + 1]
        m.points = np.vstack([np.repeat(pts[:1], trail - len(pts), axis=0), pts])

    # ---- animate ----
    dt = t[1] - t[0]
    step = max(1, round(speed / (fps * dt)))
    spin, dirs = np.zeros(4), np.array([1, -1, -1, 1])

    if save:
        pl.open_movie(save, framerate=fps, quality=9)
    else:
        pl.show(auto_close=False, interactive_update=True)

    for n, k in enumerate(range(0, len(t), step)):
        M = M4(Rv[k], PQ[k])
        a_frame.user_matrix = M
        a_nose.user_matrix = M
        spin += dirs * 80 * step * dt * 10
        for i in range(4):
            a_rot[i].user_matrix = M @ M4(rotz(spin[i]), tips[i] + [0, 0, 0.02 * s])
        a_load.user_matrix = M4(np.eye(3), PL[k])
        a_sh_Q.user_matrix = M4(np.eye(3), [PQ[k, 0], PQ[k, 1], 0.004])
        a_sh_L.user_matrix = M4(np.eye(3), [PL[k, 0], PL[k, 1], 0.004])
        cable.points = np.array([PQ[k], PL[k]])
        set_trail(trQ, PQ, k)
        set_trail(trL, PL, k)

        # camera: slow orbit that follows the flight
        az = np.deg2rad(-50 + 0.25 * n)
        focus = 0.5 * (PQ[k] + PL[k])
        pl.camera.position = focus + np.array([3.0 * np.cos(az), 3.0 * np.sin(az), 1.2])
        pl.camera.focal_point = focus
        pl.camera.up = (0, 0, 1)
        pl.add_text(f"t = {t[k]:5.2f} s    load error = {err[k]*100:5.1f} cm",
                    position="upper_left", font_size=14, color="white", name="hud")

        if save:
            pl.write_frame()
        else:
            pl.update()
    pl.close()