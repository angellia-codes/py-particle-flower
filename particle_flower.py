import argparse
import shutil
import subprocess
import sys
import time
 
import numpy as np
from PIL import Image
 
CYCLE = 18.0          # seconds for one life cycle
 
# ----------------------------- helpers -----------------------------
 
 
def ss(a, b, x):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)
 
 
def lerp(a, b, t):
    return a + (b - a) * t
 
 
def phases(t):
    """All animation drivers as a function of time inside the cycle."""
    return dict(
        grow=ss(0.3, 4.2, t),                               # stem + leaves
        bloom=ss(3.8, 6.8, t),                              # petals open
        sphere=ss(5.2, 7.4, t) * (1 - ss(10.6, 12.2, t)),   # geometry halo
        wilt=ss(11.0, 14.0, t),                             # droop + fade colour
        crumble=ss(14.2, 16.6, t),                          # fall to dust
        fade=1 - ss(16.4, 17.6, t),
    )
 
 
# ----------------------------- the flower -----------------------------
BLUE = np.array([0.14, 0.24, 1.00])
CYAN = np.array([0.30, 0.60, 1.00])
MAGENTA = np.array([0.80, 0.22, 1.00])
VIOLET = np.array([0.72, 0.58, 1.00])
GOLD = np.array([1.00, 0.85, 0.55])
GREY = np.array([0.60, 0.60, 0.66])
LAVENDER = np.array([0.55, 0.45, 0.90])
 
# petal layers: (count, length, width, open angle, bud angle, azimuth offset)
LAYERS = [(8, 1.00, 0.38, 80, 16, 0.0),
          (8, 0.80, 0.33, 56, 10, np.pi / 8),
          (6, 0.55, 0.24, 30, 5, 0.0)]
 
 
class Flower:
    def __init__(self, seed=1):
        rng = self.rng = np.random.default_rng(seed)
        # stem
        n = 5000
        self.st_s = rng.random(n)
        self.st_o = rng.normal(0, 1, (n, 2))
        # leaves: (stem position, azimuth, length)
        self.leaves = [(0.08, 0.3, 0.85), (0.14, np.pi + 0.5, 0.80),
                       (0.22, 1.9, 0.66), (0.30, -1.3, 0.55)]
        lu, lv, lid = [], [], []
        for k in range(len(self.leaves)):
            m = 2600
            u = rng.random(m) ** 0.8
            v = rng.uniform(-1, 1, m)
            # midrib + side veins get extra points (the "vein" look)
            vein = rng.random(m)
            mid = vein < 0.25
            v[mid] = rng.normal(0, 0.04, mid.sum())
            side = (vein >= 0.25) & (vein < 0.55)
            j = rng.integers(1, 7, side.sum()) / 7.0
            f = rng.random(side.sum())
            u[side] = j * 0.85 + f * 0.18
            v[side] = np.sign(rng.uniform(-1, 1, side.sum())) * f * 0.9
            lu.append(u); lv.append(v); lid.append(np.full(m, k))
        self.lf_u, self.lf_v = np.concatenate(lu), np.concatenate(lv)
        self.lf_id = np.concatenate(lid)
        self.lf_vein = np.abs(self.lf_v) < 0.06
        # petals
        pu, pv, pphi, play = [], [], [], []
        for li, (cnt, L, W, *_rest, off) in enumerate(LAYERS):
            for k in range(cnt):
                m = 2000 - 350 * li
                u = rng.random(m) ** 0.7
                v = rng.uniform(-1, 1, m)
                edge = rng.random(m) < 0.3          # crisp outline
                v[edge] = np.sign(v[edge]) * rng.uniform(0.9, 1.0, edge.sum())
                pu.append(u); pv.append(v)
                pphi.append(np.full(m, 2 * np.pi * k / cnt + off))
                play.append(np.full(m, li))
        self.pt_u, self.pt_v = np.concatenate(pu), np.concatenate(pv)
        self.pt_phi, self.pt_layer = np.concatenate(pphi), np.concatenate(play)
        # pistil / glowing centre
        m = 1400
        d = rng.normal(0, 1, (m, 3))
        d /= np.linalg.norm(d, axis=1)[:, None]
        self.ctr = d * (rng.random(m) ** 0.5)[:, None] * np.array([0.13, 0.09, 0.13])
        # geometric sphere
        self.gc_n = 7
        self.gc_t = rng.uniform(0, 2 * np.pi, (self.gc_n, 700))
        nrm = rng.normal(0, 1, (self.gc_n, 3))
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        e1 = np.cross(nrm, [0, 1, 0.3])
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        self.gc_e1, self.gc_e2 = e1, np.cross(nrm, e1)
        self.gc_w = rng.uniform(0.25, 0.7, self.gc_n)
        self.fol_t = rng.uniform(0, 2 * np.pi, (7, 650))      # flower-of-life
        self.ring_t = rng.uniform(0, 2 * np.pi, 1800)
        sp = rng.normal(0, 1, (700, 3))
        sp /= np.linalg.norm(sp, axis=1)[:, None]
        self.spark = sp * (rng.random(700) ** 0.35)[:, None]
        # ground (dust disc)
        m = 16000
        r = 3.4 * np.sqrt(rng.random(m)) * rng.uniform(0.6, 1.0, m)
        a = rng.uniform(0, 2 * np.pi, m)
        self.gr = np.stack([r * np.cos(a),
                            0.10 * np.exp(-r ** 2 / 3) * rng.random(m)
                            + rng.normal(0, 0.015, m),
                            0.9 * r * np.sin(a)], 1)
        self.gr_a = rng.uniform(0.15, 0.6, m) * np.exp(-(r / 3.0) ** 2)
        # per-particle randoms for twinkle / crumble (sized generously)
        self.N_MAX = 60000
        self.tw_f = rng.uniform(1.5, 5.0, self.N_MAX)
        self.tw_p = rng.uniform(0, 2 * np.pi, self.N_MAX)
        self.cr_d = rng.uniform(0, 0.55, self.N_MAX)
        self.cr_v = rng.normal(0, 1, (self.N_MAX, 3)) * [0.35, 0.0, 0.35]
 
    # ---- stem centre-line: bends further as the flower wilts ----
    def stem_curve(self, grow, wilt, t):
        s = np.linspace(0, 1, 129)
        H = 2.25 * grow + 0.01
        a = 0.05 * s + wilt * 2.2 * s ** 2.0 \
            + 0.035 * np.sin(1.2 * t) * s * (1 - wilt)
        am = 0.5 * (a[1:] + a[:-1])
        ds = H / 128
        x = np.concatenate([[0], np.cumsum(np.sin(am)) * ds])
        y = np.concatenate([[0], np.cumsum(np.cos(am)) * ds])
        return s, x, y, a
 
    def frame(self, t, beta=0.0):
        # beta: world direction the stem droops toward (kept camera-relative)
        cb, sb = np.cos(beta), np.sin(beta)
        By = np.array([[cb, 0, -sb], [0, 1, 0], [sb, 0, cb]])
        ph = phases(t)
        g, b, w = ph["grow"], ph["bloom"], ph["wilt"]
        P, C, A = [], [], []
        s, cx, cy, ca = self.stem_curve(g, w, t)
 
        # stem
        si = self.st_s
        x, y, a = np.interp(si, s, cx), np.interp(si, s, cy), np.interp(si, s, ca)
        rad = 0.032 * (1.1 - 0.5 * si)
        ox, oz = self.st_o[:, 0] * rad, self.st_o[:, 1] * rad
        P.append(np.stack([x + ox * np.cos(a), y - ox * np.sin(a), oz], 1) @ By.T)
        col = lerp(BLUE, GREY, w * 0.9)
        C.append(np.broadcast_to(col, (len(si), 3)))
        A.append(np.full(len(si), 0.95) * ss(0.0, 0.08, g))
 
        # leaves
        lg = ss(0.15, 0.85, g)
        for k, (sl, phi, L) in enumerate(self.leaves):
            m = self.lf_id == k
            u, v = self.lf_u[m], self.lf_v[m]
            bx, by = np.interp(sl, s, cx), np.interp(sl, s, cy)
            bx, bz = bx * cb, bx * sb
            alpha = np.radians(lerp(12, 62 + 6 * k, lg)) + w * 0.9
            d = np.array([np.sin(alpha) * np.cos(phi), np.cos(alpha),
                          np.sin(alpha) * np.sin(phi)])
            t0 = np.array([-np.sin(phi), 0, np.cos(phi)])
            tv = np.cos(0.9) * t0 + np.sin(0.9) * np.cross(d, t0)   # roll blade
            Ls = L * lg
            width = 0.48 * Ls * np.sin(np.pi * u ** 0.75)
            p = (np.array([bx, by, bz]) + (u * Ls)[:, None] * d
                 + (v * width)[:, None] * tv
                 - ((u ** 2) * Ls * (0.25 + 0.5 * w))[:, None] * [0, 1, 0]
                 + ((v ** 2) * width * 0.3)[:, None] * [0, 1, 0])
            p[:, 1] = np.maximum(p[:, 1], 0.02)          # stay above ground
            P.append(p)
            vein = self.lf_vein[m]
            c = np.where(vein[:, None], CYAN * 1.2, BLUE)
            C.append(lerp(c, GREY, w * 0.9))
            A.append(np.where(vein, 1.0, 0.55) * ss(0.0, 0.1, lg))
 
        # head frame: origin at stem tip, "up" along the tip tangent
        tip = np.array([cx[-1], cy[-1], 0.0])
        a1 = ca[-1]
        R = By @ np.array([[np.cos(a1), np.sin(a1), 0],
                           [-np.sin(a1), np.cos(a1), 0], [0, 0, 1]])
        tip = By @ tip
        hs = ss(0.45, 1.0, g) * (1 - 0.15 * w)
        b_eff = b * (1 - 0.7 * w)
 
        # petals (3-D lotus)
        u, v, phi, lay = self.pt_u, self.pt_v, self.pt_phi, self.pt_layer
        Ls = np.array([l[1] for l in LAYERS])[lay] * (0.55 + 0.45 * b)
        Ws = np.array([l[2] for l in LAYERS])[lay] * (0.6 + 0.4 * b)
        th = np.radians(lerp(np.array([l[4] for l in LAYERS])[lay],
                             np.array([l[3] for l in LAYERS])[lay], b_eff))
        th += 0.06 * np.sin(1.5 * t + phi) * b_eff        # breathing
        d = np.stack([np.sin(th) * np.cos(phi), np.cos(th),
                      np.sin(th) * np.sin(phi)], 1)
        tv = np.stack([-np.sin(phi), np.zeros_like(phi), np.cos(phi)], 1)
        nv = np.cross(d, tv)
        width = Ws * np.sin(np.pi * np.clip(u, 0, 1) ** 0.8) * (1 - 0.25 * u)
        local = ((u * Ls)[:, None] * d + (v * width)[:, None] * tv
                 + ((v ** 2) * width * 0.45 + (u ** 2) * Ls * 0.18)[:, None] * nv)
        P.append(tip + (local * hs) @ R.T)
        tmix = np.clip(u * 1.2 - 0.1 * lay, 0, 1)[:, None]
        c = lerp(MAGENTA, BLUE, tmix)
        C.append(lerp(c, LAVENDER, w * 0.8))
        A.append(np.full(len(u), 0.75 * (0.35 + 0.65 * b)) * (hs > 0.01))   # closed bud = dense, so dimmer
 
        # glowing centre
        P.append(tip + ((self.ctr + [0, 0.06, 0]) * hs * (0.4 + 0.6 * b)) @ R.T)
        C.append(np.broadcast_to(lerp(GOLD, LAVENDER, w), (len(self.ctr), 3)))
        A.append(np.full(len(self.ctr), 0.45 * b_eff + 0.1) * (hs > 0.01))
 
        # sacred-geometry sphere around the bloom
        sp = ph["sphere"]
        if sp > 0.001:
            ctr = tip + np.array([0, 0.18, 0]) @ R.T * hs
            Rs = 1.30 * (0.5 + 0.5 * b) * (0.85 + 0.15 * sp)
            pts, cols, amps = [], [], []
            for k in range(self.gc_n):                     # rotating great circles
                tt = self.gc_t[k] + self.gc_w[k] * t
                pk = (np.cos(tt)[:, None] * self.gc_e1[k]
                      + np.sin(tt)[:, None] * self.gc_e2[k])
                pts.append(pk * Rs); amps.append(np.full(len(tt), 0.30))
            # flat, camera-facing patterns (silhouette + flower of life)
            face = []
            rt = self.ring_t
            face.append(np.stack([np.cos(rt), np.sin(rt)], 1) * Rs)
            spin = 0.15 * t
            for k in range(6):
                c0 = 0.5 * Rs * np.array([np.cos(spin + k * np.pi / 3),
                                          np.sin(spin + k * np.pi / 3)])
                tt = self.fol_t[k]
                face.append(c0 + 0.5 * Rs * np.stack([np.cos(tt), np.sin(tt)], 1))
            tt = self.fol_t[6]
            face.append(0.5 * Rs * np.stack([np.cos(tt), np.sin(tt)], 1))
            face = np.concatenate(face)
            self._face = (face, ctr)                       # resolved in render
            amps_face = np.full(len(face), 0.45)
            amps_face[:len(rt)] = 0.8
            pts.append(self.spark * Rs * 0.95)
            amps.append(np.full(len(self.spark), 0.9))
            pts = np.concatenate(pts) + ctr
            P.append(pts)
            C.append(np.broadcast_to(VIOLET, (len(pts), 3)))
            A.append(np.concatenate(amps) * sp * 0.55)
            self._face_amp = amps_face * sp * 0.55
        else:
            self._face = None
 
        P = np.concatenate(P)
        C = np.concatenate(C).astype(np.float32)
        A = np.concatenate(A).astype(np.float32)
        n = len(P)
        # twinkle
        A *= 0.7 + 0.3 * np.sin(t * self.tw_f[:n] + self.tw_p[:n])
        # crumble: particles detach, drift and settle on the ground as dust
        c = ph["crumble"]
        if c > 0:
            ci = np.clip((c - self.cr_d[:n]) / 0.45, 0, 1)
            e = ci * ci
            P = P.copy()
            P[:, 1] = lerp(P[:, 1], 0.03 * self.tw_f[:n] / 5, e)
            P += self.cr_v[:n] * ci[:, None]
            C = lerp(C, GREY.astype(np.float32), ci[:, None] * 0.6)
            A *= 1 - 0.55 * ci
        A *= ph["fade"]
        return P, C, A, ph
 
 
# ----------------------------- renderer -----------------------------
class Renderer:
    def __init__(self, scale=1.0):
        q = lambda v: int(round(v * scale / 4)) * 4
        self.W, self.H = q(1080), q(1920)
        self.f = 2350 * self.W / 1080
        self.cx, self.cy = self.W / 2, self.H * 0.50
        self.D = 6.6
        self.target = np.array([0.0, 1.55, 0.0])
        self.pitch = np.radians(9)
        self.smooth = scale >= 0.9      # bilinear splats for video, 1-tap live
        # brightness per point scales with pixel area -> same look at any size
        self.gain = 0.30 * (self.W / 540) ** 2
        self.dot = max(1, int(round(scale)))       # dot radius in px
        yy = np.linspace(-1, 1, self.H)[:, None]
        xx = np.linspace(-1, 1, self.W)[None, :]
        vig = np.exp(-(xx ** 2 * 0.6 + (yy + 0.1) ** 2 * 0.9))
        self.bg = (vig[..., None] * np.array([0.010, 0.012, 0.035])).astype(np.float32)
 
    def project(self, P, yaw):
        p = P - self.target
        cyw, syw = np.cos(yaw), np.sin(yaw)
        x = p[:, 0] * cyw + p[:, 2] * syw
        z = -p[:, 0] * syw + p[:, 2] * cyw
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        y = p[:, 1] * cp - z * sp
        z = p[:, 1] * sp + z * cp
        depth = self.D + z
        return self.cx + self.f * x / depth, self.cy - self.f * y / depth, depth
 
    def splat(self, sx, sy, C, A, buf):
        W, H = self.W, self.H
        ok = (sx >= 0) & (sx < W - 1) & (sy >= 0) & (sy < H - 1) & (A > 0.002)
        sx, sy, C, A = sx[ok], sy[ok], C[ok], A[ok]
        x0, y0 = sx.astype(np.int64), sy.astype(np.int64)
        if not self.smooth:
            idx = y0 * W + x0
            for c in range(3):
                buf[c] += np.bincount(idx, weights=C[:, c] * A, minlength=W * H)
            return
        fx, fy = sx - x0, sy - y0
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                            (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            idx = (y0 + dy) * W + (x0 + dx)
            for c in range(3):
                buf[c] += np.bincount(idx, weights=C[:, c] * A * wgt,
                                      minlength=W * H)
 
    @staticmethod
    def blur(img, r, passes=3):
        # box passes (3 ~ gaussian), separable, via cumulative sums
        for _ in range(passes):
            for ax in (0, 1):
                pad = [(0, 0)] * 3
                pad[ax] = (r + 1, r)
                cs = np.cumsum(np.pad(img, pad, mode="edge"), axis=ax)
                n = img.shape[ax]
                img = (np.take(cs, range(2 * r + 1, 2 * r + 1 + n), axis=ax)
                       - np.take(cs, range(0, n), axis=ax)) / (2 * r + 1)
        return img
 
    def glow(self, img, k, r):
        H, W = img.shape[:2]
        small = img.reshape(H // k, k, W // k, k, 3).mean((1, 3))
        small = self.blur(small, r)
        out = np.empty_like(img)
        for c in range(3):
            out[..., c] = np.asarray(Image.fromarray(small[..., c].astype(np.float32), "F")
                                     .resize((W, H), Image.BILINEAR))
        return out
 
    def render(self, flower, t, yaw):
        P, C, A, ph = flower.frame(t, yaw + 1.1)
        buf = np.zeros((3, self.W * self.H))
        sx, sy, depth = self.project(P, yaw)
        self.splat(sx, sy, C, A * (self.D / depth) ** 2 * self.gain * 1.0, buf)
        if flower._face is not None:                    # camera-facing rings
            face, ctr = flower._face
            ccx, ccy, cd = self.project(ctr[None], yaw)
            k = self.f / cd[0]
            fx = ccx[0] + face[:, 0] * k
            fy = ccy[0] - face[:, 1] * k
            fc = np.broadcast_to(VIOLET, (len(face), 3))
            self.splat(fx, fy, fc, flower._face_amp * self.gain, buf)
        # ground dust (always there, slow shimmer)
        g = flower.gr
        gx, gy, gd = self.project(g, yaw * 0.3)
        ga = flower.gr_a * (0.75 + 0.25 * np.sin(t * 2 + g[:, 0] * 7)) * self.gain
        self.splat(gx, gy, np.broadcast_to(GREY * 1.1, (len(g), 3)), ga * 0.9, buf)
        img = buf.T.reshape(self.H, self.W, 3).astype(np.float32)
        img = self.blur(img, self.dot, passes=1) * (2 * self.dot + 1) ** 2 / 2.2
        light = (img + 0.8 * self.glow(img, 2, 2) + 1.1 * self.glow(img, 4, 8))
        out = 1 - np.exp(-light * 1.3)
        out = out + self.bg * (1 - out)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)
 
 
# ----------------------------- run modes -----------------------------
def yaw_at(t):
    return 0.22 * t
 
 
def run_live(scale):
    import pygame
    R, fl = Renderer(scale), Flower()
    pygame.init()
    screen = pygame.display.set_mode((R.W, R.H))
    pygame.display.set_caption("Particle Flower")
    clock = pygame.time.Clock()
    t, paused, last = 0.0, False, time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    name = f"flower_{int(time.time())}.png"
                    Image.fromarray(frame).save(name)
                    print("saved", name)
        now = time.perf_counter()
        if not paused:
            t += now - last
        last = now
        frame = R.render(fl, t % CYCLE, yaw_at(t))
        screen.blit(pygame.image.frombuffer(frame.tobytes(), (R.W, R.H), "RGB"), (0, 0))
        pygame.display.flip()
        clock.tick(60)
 
 
def run_record(path, scale, fps, loops, reverse):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg") or sys.exit("ffmpeg not found: pip install imageio-ffmpeg")
    R, fl = Renderer(scale), Flower()
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{R.W}x{R.H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(CYCLE * loops * fps)
    for i in range(n):
        t = i / fps
        tc = (CYCLE - (t % CYCLE) - 1e-6) if reverse else t % CYCLE
        pipe.stdin.write(R.render(fl, tc, yaw_at(t)).tobytes())
        if i % fps == 0:
            print(f"\r{t:5.1f}s / {n / fps:.0f}s", end="", flush=True)
    pipe.stdin.close()
    pipe.wait()
    print(f"\nsaved {path}")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", metavar="OUT.mp4", help="render to video instead of a window")
    ap.add_argument("--scale", type=float, default=None,
                    help="resolution vs 1080x1920 (default 0.45 live, 1.0 record)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="play the cycle backwards")
    ap.add_argument("--still", type=float, help="save PNG at time t (s) and exit")
    a = ap.parse_args()
    if a.still is not None:
        R = Renderer(a.scale or 1.0)
        Image.fromarray(R.render(Flower(), a.still % CYCLE, yaw_at(a.still))) \
            .save(f"flower_{a.still:04.1f}s.png")
        return
    if a.record:
        run_record(a.record, a.scale or 1.0, a.fps, a.loops, a.reverse)
    else:
        run_live(a.scale or 0.45)
 
 
if __name__ == "__main__":
    main()