"""Videos of Dan's biped (standup_v5) walking with the learned gait on the TDE joint controller.
  walk_tde.mp4        : 15 s of nominal walking, speed command 0.2 m/s then 0.35 m/s
  knee_fault.mp4      : right knee keeps 25% of its torque from t=3 s; base TDE-NFTSM | PD | proposed, side by side
Usage: MUJOCO_GL=egl python3 make_videos.py [outdir]"""
import os, sys, json, subprocess, numpy as np
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('WNHZ', '15')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import mujoco
from PIL import Image, ImageDraw, ImageFont
from render_biped import render_model
import run_sd, rl_walk_env as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'videos')
os.makedirs(OUT, exist_ok=True)
FPS = 50
ORBIT = float(os.environ.get('ORBIT', 0))      # degrees of slow camera orbit in walk_tde.mp4 (0 = fixed)


def model():
    m = render_model(__import__('build_model').XML_PATH)
    for g in range(m.ngeom):
        if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_rgba[g, 3] = 0.0
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
            m.geom_rgba[g] = [0.22, 0.40, 0.64, 1] if nm == 'base_link' else (
                [0.15, 0.16, 0.18, 1] if nm.endswith('HY') or nm.endswith('HR') else [0.78, 0.80, 0.84, 1])
    return m


def font(sz):
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


class Cam:
    def __init__(self, m, w, h):
        self.m, self.d = m, mujoco.MjData(m)
        self.r = mujoco.Renderer(m, h, w); self.cam = mujoco.MjvCamera()
        self.look = None

    def frame(self, qpos, dist=1.6, az=90, el=-8):
        self.d.qpos[:] = qpos; mujoco.mj_forward(self.m, self.d)
        target = np.array([qpos[0], qpos[1], 0.38])
        self.look = target if self.look is None else self.look + 0.03 * (target - self.look)   # slow, smooth follow
        self.cam.lookat[:] = self.look; self.cam.distance = dist; self.cam.azimuth = az; self.cam.elevation = el
        self.r.update_scene(self.d, self.cam); return self.r.render()


def encode(frames, path):
    h, w, _ = frames[0].shape
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); p.wait(); print('wrote', path)


def label(img, lines, pos=(12, 10), sz=22, color=(20, 20, 20)):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im); y = pos[1]
    for txt, c in lines:
        dr.text((pos[0], y), txt, fill=c or color, font=font(sz)); y += sz + 6
    return np.array(im)


def walk_video():
    model_, venv = run_sd.policy()
    env = E.BipedWalk(seed=1, v_range=(0.2, 0.2), push=False, payload=(0, 0),
                      ctrl=dict(method='NFTSM', K1=10.0, k2=0.03))
    o, _ = env.reset(seed=1); env.cmd[:] = [0.2, 0, 0]; o = env._obs()
    m = model(); cam = Cam(m, 960, 720); frames = []; x0 = env.d.qpos[0]
    for k in range(750):
        if k == 400:
            env.cmd[0] = 0.35
        a, _ = model_.predict(venv.normalize_obs(env._obs()[None]), deterministic=True)
        o, r, term, tr, _ = env.step(a[0])
        az = 90 + ORBIT * np.sin(2 * np.pi * k / 750)          # ORBIT=0: fixed side view
        img = cam.frame(env.d.qpos, dist=1.9, az=az, el=-10)
        frames.append(label(img, [(f't = {env.t:4.1f} s', None),
                                  (f'speed command {env.cmd[0]:.2f} m/s', None),
                                  (f'distance {env.d.qpos[0] - x0:4.2f} m', None),
                                  ('joint controller: TDE-NFTSM (no PD)', (37, 125, 224))]))
        if term:
            print('fell at', k); break
    encode(frames, os.path.join(OUT, 'walk_tde.mp4'))


def fault_video(seed=8, rho=0.25, payload=2.0):
    W5 = np.array(json.load(open(os.path.join(HERE, __import__('build_model').POLICY)))['W']); W = np.vstack([W5, W5])
    f = dict(joint=3, kind='loe', rho=rho, phi=0.0, t=3.0)
    runs = [('TDE-NFTSM (base)', 'NFTSM', {}), ('PD', 'PD', {}),
            ('Proposed (base + safe RL residual)', 'RL', dict(W=W, kappa=('adaptive', 2.0, 8.0)))]
    logs = []
    for name, meth, kw in runs:
        o = run_sd.run(meth, fault=f, payload=payload, cmd=0.2, seed=seed, T=10.0, log=True, K1=10.0, **kw)
        logs.append((name, o)); print(name, 'fell' if o['fell'] else 'walked', o['t_fall'])
    m = model(); cams = [Cam(m, 480, 640) for _ in runs]; frames = []
    n = max(len(o['log']['qpos']) for _, o in logs)
    for k in range(min(n + 50, 500)):
        tiles = []
        for (name, o), cam in zip(logs, cams):
            Q = o['log']['qpos']; i = min(k, len(Q) - 1)
            img = cam.frame(Q[i], dist=1.6, az=90, el=-8)
            t = (k + 1) * 0.02
            lines = [(name, (37, 125, 224) if name.startswith('Proposed') else None), (f't = {min(t, 10):4.1f} s', None)]
            if t >= 3.0:
                lines.append(('FAULT: right knee at 25% torque', (200, 40, 40)))
            if o['fell'] and k >= len(Q) - 1:
                lines.append((f'FELL at {o["t_fall"]:.1f} s', (200, 40, 40)))
            tiles.append(label(img, lines, sz=18))
        sep = np.full((640, 4, 3), 255, np.uint8)
        frames.append(np.concatenate([tiles[0], sep, tiles[1], sep, tiles[2]], axis=1))
    encode(frames, os.path.join(OUT, 'knee_fault.mp4'))


if __name__ == '__main__':
    walk_video()
    fault_video()
