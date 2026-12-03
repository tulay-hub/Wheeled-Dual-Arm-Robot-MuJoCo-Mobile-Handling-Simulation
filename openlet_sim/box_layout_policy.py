"""Learn a calibrated RGB-D layout estimator and use it with shared-box IK."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from box_move import HANDLE_Z, HEIGHTS, HERE, TARGET_X, TARGET_Z, make_env

OUT = HERE / "outputs"
MODEL = OUT / "box_rgbd_layout.npz"


def bbox(points, axis=None):
    coords = points if axis is None else points @ axis
    middle = (np.quantile(coords, .005, axis=0)+np.quantile(coords, .995, axis=0)) / 2
    return middle if axis is None else middle @ axis.T


class LayoutCamera:
    def __init__(self, env, renderer):
        self.env = env
        self.renderer = renderer
        self.camera = env.model.camera("head").id
        h, w = renderer.height, renderer.width
        # 由垂直视场角换算像素焦距。坐标原点设在图像中心，v 向上，像素位置取各像素的中心。
        self.focal = (h/2) / np.tan(np.deg2rad(env.model.cam_fovy[self.camera])/2)
        self.u, self.v = np.meshgrid(np.arange(w)+.5-w/2, h/2-np.arange(h)-.5)

    def point_cloud(self):
        # 同一个场景和头部相机各渲染一次彩色、深度，共用像素编号，因此颜色能和三维点一一对应。
        r, env, idx = self.renderer, self.env, self.camera
        r.update_scene(env.data, camera="head")
        color = r.render().astype(np.float32)
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        # MuJoCo 相机朝局部 -Z 看。先按针孔模型将像素反投影，再用模拟器提供的相机外参转到世界坐标。
        local = np.stack((self.u*depth/self.focal, self.v*depth/self.focal, -depth), axis=-1)
        return local @ env.data.cam_xmat[idx].reshape(3, 3).T + env.data.cam_xpos[idx], color

    def features(self):
        xyz, color = self.point_cloud()
        red, green, blue = np.moveaxis(color, -1, 0)
        x, y, z = np.moveaxis(xyz, -1, 0)
        blue_box = (blue > green*1.12) & (blue-red > 28) & (blue > 80)
        green_box = (green > blue*1.07) & (green-red > 30) & (green > 85)
        workspace = (x > .29) & (x < .625) & (abs(y) < .28)
        estimates, angles = [], []
        for color_mask, level, height in ((blue_box, (.715,.824), HEIGHTS[0]),
                                          (green_box, (.833,.971), HEIGHTS[1])):
            points = xyz[color_mask & workspace & (z > level[0]) & (z < level[1])]
            if len(points) < 100:
                raise ValueError("Not enough visible RGB-D points on a crate.")
            top = np.quantile(points[:, 2], .96)
            surface = points[np.abs(points[:, 2]-top) < .0035, :2]
            if len(surface) < 30:
                raise ValueError("Could not isolate the top faces of the handles.")
            _, _, right = np.linalg.svd(surface-surface.mean(axis=0), full_matrices=False)
            lateral = right[0]*np.sign(right[0, 1])
            heading = np.arctan2(-lateral[0], lateral[1])
            longitudinal = np.array([lateral[1], -lateral[0]])
            center = bbox(surface, np.column_stack((longitudinal, lateral)))
            estimates.extend((*center, top-height-HANDLE_Z-.014))
            angles.append(heading)
        belt = (
            (green > red+9) & (green > blue+7) & (np.abs(z-TARGET_Z) < .004)
            & (x > .045) & (x < .35) & (np.abs(y) < .16)
        )
        belt_points = xyz[belt, :2]
        if len(belt_points) < 150:
            raise ValueError("The green belt is not visible.")
        return np.r_[estimates, angles, bbox(belt_points)]


def train(args):
    if args.model.exists():
        raise FileExistsError(args.model)
    env = make_env()
    raw, labels = [], []
    with mujoco.Renderer(env.model, 360, 480) as renderer:
        camera = LayoutCamera(env, renderer)
        for seed in range(args.samples):
            env.reset(seed+2000, stress=(seed % 2 == 1))
            actual = env.data.xpos[env.box_bodies]
            if np.max(np.linalg.norm(actual-env.sources, axis=1)) > .008:
                continue
            try:
                features = camera.features()
            except ValueError:
                continue
            if np.max(np.abs(np.rad2deg(features[6:8]-env.yaw))) > 10:
                continue
            raw.append(features)
            labels.append(np.r_[actual.ravel(), env.yaw, env.destinations[:, :2].mean(axis=0)])
    x, y = np.asarray(raw), np.asarray(labels)
    if len(x)<args.samples//2:
        raise RuntimeError(f"Only {len(x)} valid RGB-D calibration frames.")
    # Fit only the residuals from depth projection, with a weak ridge penalty.
    scale = np.maximum(x.std(axis=0), .003)
    offset = x.mean(axis=0)
    a = np.column_stack(((x-offset)/scale, np.ones(len(x))))
    reg = np.eye(a.shape[1])*.22
    reg[-1, -1] = 0.
    coefficients = np.linalg.solve(a.T@a+reg, a.T@(y-x))
    error = np.abs((x+a@coefficients)-y)
    np.savez(args.model, scale=scale, offset=offset, correction=coefficients)
    print(json.dumps({"calibration_frames":len(x),"attempted":args.samples,
                      "mean_position_error_m":float(error[:, :6].mean()),
                      "mean_angle_error_deg":float(np.rad2deg(error[:, 6:8].mean()))}), flush=True)


def evaluate(args):
    env = make_env()
    with np.load(args.model) as stats:
        scale, offset, coef = (stats[k] for k in ("scale","offset","correction"))
    results = []
    with mujoco.Renderer(env.model, 360, 480) as renderer:
        camera = LayoutCamera(env, renderer)
        for seed in range(args.start, args.start+args.episodes):
            env.reset(seed, stress=args.stress)
            row = {"seed":seed}
            try:
                values = camera.features()
                predicted = values + np.r_[(values-offset)/scale,1.]@coef
                source = predicted[:6].reshape(2,3)
                yaw = predicted[6:8]
                goal = np.column_stack((np.array(TARGET_X)+predicted[8]-np.mean(TARGET_X),
                                        np.repeat(predicted[9],2), np.repeat(TARGET_Z,2)))
                row["position_error_mm"] = (np.linalg.norm(source-env.sources, axis=1)*1e3).round(2).tolist()
                row["yaw_error_deg"] = np.rad2deg(yaw-env.yaw).round(2).tolist()
                for action in env.plan((source,yaw,goal)):
                    env.step(action)
            except (ValueError, RuntimeError) as error:
                row["error"] = str(error)
            row.update(env.result())
            results.append(row)
            print(json.dumps(row),flush=True)
    summary = {"episodes":len(results),"successes":sum(x["success"] for x in results),
               "placed":sum(x["placed"] for x in results),"mean_score":float(np.mean([x["score"] for x in results])),
               "results":results}
    args.json.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="results"}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit","eval"))
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--samples",type=int,default=240)
    parser.add_argument("--start",type=int,default=5000)
    parser.add_argument("--episodes",type=int,default=12)
    parser.add_argument("--stress",action="store_true")
    parser.add_argument("--json",type=Path,default=OUT/"box_rgbd_eval.json")
    args=parser.parse_args()
    (train if args.mode=="fit" else evaluate)(args)


if __name__=="__main__":
    main()
