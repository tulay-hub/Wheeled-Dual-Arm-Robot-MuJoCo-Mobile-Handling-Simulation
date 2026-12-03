"""L67 MuJoCo 查看器的相机画面、识别标注和动作状态。"""

from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CAMERAS = (("head", "头部 RGB-D"), ("wrist_left", "左腕相机"), ("wrist_right", "右腕相机"))
MARK_COLORS = ((81, 232, 163), (255, 193, 91))
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
TEXT_OUTLINE = (9, 17, 23, 255)


def annotate_detection(image, kind, groups, cross_pixel=None):
    """在识别当时的原图上绘制由算法选中的像素组。"""
    frame = Image.fromarray(image)
    draw = ImageDraw.Draw(frame)
    centers = []
    for pixels, color in zip(groups, MARK_COLORS):
        # NumPy 的像素索引是行列，Pillow 绘图使用横纵坐标。
        xy = pixels[:, ::-1]
        midpoint = np.mean(xy, axis=0)
        centers.append(midpoint)
        if kind == "cross":
            # 用同一批像素画出两个轴的屏幕投影。交点另外取三维识别结果的投影。
            centered = xy - midpoint
            _, _, axes = np.linalg.svd(centered, full_matrices=False)
            axis = axes[0]
            extent = np.quantile(centered @ axis, [.02, .98])
            line = [tuple(point) for point in midpoint + extent[:, None] * axis]
            draw.line(line, fill=(21, 33, 40), width=10)
            draw.line(line, fill=color, width=5)
        else:
            lower, upper = np.quantile(xy, [.01, .99], axis=0)
            x0, y0 = lower - 3
            x1, y1 = upper + 3
            draw.rectangle((x0, y0, x1, y1), outline=color, width=5)

    if kind == "cloth":
        draw.line([tuple(point) for point in centers], fill=(82, 208, 255), width=5)
    else:
        x, y = cross_pixel
        draw.ellipse((x-11, y-11, x+11, y+11), outline=(255, 252, 231), width=4)
        draw.ellipse((x-4, y-4, x+4, y+4), fill=(255, 252, 231))
    return frame


def text_layers(image, left, top):
    """用 RGB 小矩形绘制文字像素，透明区域留给查看器原画面。"""
    rgba = np.asarray(image)
    covered = rgba[:,:,3] >= 128
    # 将同列范围且连续的扫描行合并，减少 mjr_drawPixels 的提交次数。
    edges = np.diff(np.pad(covered, ((0,0),(1,1))), axis=1)
    active = {}
    layers = []

    def push(x0, x1, y0, y1):
        rect = mujoco.MjrRect(left+x0, top-y1, x1-x0, y1-y0)
        layers.append((rect, rgba[y0:y1,x0:x1,:3]))

    for y, row in enumerate(edges):
        spans = np.flatnonzero(row).reshape(-1,2)
        next_active = {}
        for x0,x1 in spans:
            extent = (int(x0),int(x1))
            next_active[extent] = active.pop(extent,y)
        for (x0,x1),y0 in active.items():
            push(x0,x1,y0,y)
        active = next_active
    for (x0,x1),y0 in active.items():
        push(x0,x1,y0,image.height)
    return layers


class FixtureViewerOverlay:
    def __init__(self, env, viewer, renderer):
        self.env = env
        self.viewer = viewer
        self.renderer = renderer
        self.font = ImageFont.truetype(str(FONT_PATH), 16, index=2) if FONT_PATH.is_file() else ImageFont.load_default()
        self.small_font = ImageFont.truetype(str(FONT_PATH), 13, index=2) if FONT_PATH.is_file() else self.font
        self.stage = "摆放工件和底座"
        self.next_action = "按 P 开始搬运"
        self.playback_speed = 1.
        self.last_detection = None
        self.annotated_head = None
        self.snapshot_until = 0.
        self.next_refresh = 0.

    def reset_detection(self):
        self.last_detection = None
        self.annotated_head = None
        self.snapshot_until = 0.

    def report(self, stage, next_action):
        self.stage = stage
        self.next_action = next_action
        self.next_refresh = 0.

    def set_speed(self, speed):
        self.playback_speed = speed
        self.next_refresh = 0.

    def record(self, kind, image, groups, xyz, yaw, cross_pixel=None):
        self.annotated_head = annotate_detection(image, kind, groups, cross_pixel)
        label = "黑十字交点" if kind == "cross" else "黑布定位"
        self.last_detection = label, np.asarray(xyz).copy(), yaw
        # 短暂显示识别帧，随后恢复直播，旧标注不会贴到后续相机画面上。
        self.snapshot_until = monotonic() + 2.8
        self.next_refresh = 0.

    def status_image(self, width):
        image = Image.new("RGBA", (width, 66), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.text((2, 0), f"{self.playback_speed:g}×  |  当前  {self.stage}     |     下一步  {self.next_action}",
                  font=self.font, fill=(233, 245, 250, 255), stroke_width=1, stroke_fill=TEXT_OUTLINE)
        x, y, yaw = self.env.actual_base()
        heading = np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))
        draw.text((2, 24), f"底盘世界坐标  X {x:+.3f} m   Y {y:+.3f} m   航向 {heading:+.1f}°",
                  font=self.small_font, fill=(166, 210, 226, 255), stroke_width=1, stroke_fill=TEXT_OUTLINE)
        detection = "最近识别  等待头部相机识别标记"
        if self.last_detection is not None:
            label, point, angle = self.last_detection
            dx, dy, dz = point
            bearing = np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))
            detection = f"最近识别  {label}   X {dx:+.3f} m   Y {dy:+.3f} m   Z {dz:.3f} m   朝向 {bearing:+.1f}°"
        draw.text((2, 43), detection, font=self.small_font, fill=(116, 232, 185, 255),
                  stroke_width=1, stroke_fill=TEXT_OUTLINE)
        return image

    def refresh(self):
        now = monotonic()
        if now < self.next_refresh or not self.viewer.is_running():
            return
        self.next_refresh = now + .15
        viewport = self.viewer.viewport
        if viewport is None or viewport.width < 420 or viewport.height < 300:
            return

        margin = 10
        width = viewport.width
        height = viewport.height
        banner = self.status_image(width - 2*margin)
        panels = text_layers(banner, viewport.left+margin, viewport.bottom+height-margin)
        available = (height - banner.height - 5*margin)//3 - 23
        card_width = min(250, width//4, available*4//3)
        if card_width < 84:
            self.viewer.set_images(panels)
            return
        image_height = card_width*3//4
        card_height = image_height+23
        right = viewport.left + width - card_width - margin
        y = viewport.bottom + height - banner.height - 2*margin - card_height

        for camera, label in CAMERAS:
            snapshot = camera == "head" and self.annotated_head is not None and now < self.snapshot_until
            if snapshot:
                image = self.annotated_head
                label += "  |  识别帧"
            else:
                self.renderer.update_scene(self.env.data, camera=camera)
                image = Image.fromarray(self.renderer.render())
                label += "  |  实时"
            card = Image.new("RGB", (card_width, card_height), (24, 37, 48))
            card.paste(image.resize((card_width, image_height), Image.Resampling.BILINEAR), (0, 23))
            draw = ImageDraw.Draw(card)
            draw.text((8, 2), label, font=self.small_font,
                      fill=(116, 232, 185) if snapshot else (231, 243, 248))
            panels.append((mujoco.MjrRect(right, y, card_width, card_height), np.asarray(card)))
            y -= card_height+margin
        self.viewer.set_images(panels)
