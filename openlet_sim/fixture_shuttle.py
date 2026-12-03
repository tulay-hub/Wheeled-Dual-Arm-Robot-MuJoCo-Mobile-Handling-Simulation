"""H7 shuttle of a Linkerbot-style upper fixture between two four-hole bases."""

import argparse
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from scipy.ndimage import label

from box_move import HERE, OPEN, frame_at, values
from fixture_sensor_io import BASE_STATE, FixtureSensorInputs, MujocoFixtureSensors, add_fixture_sensors
from fixture_viewer_overlay import FixtureViewerOverlay
from office_box_move import DOCKS, ARM_RAISE, HOME_POINT, TABLE_HEIGHT, TABLE_NEAR_EDGE, OfficeTransfer, angle_delta, build_office, rotation
from parts_pick import RATE

OUT = HERE / "outputs" / "fixture"
SCENE = OUT / "fixture_shuttle.xml"
PLAYBACK_SPEEDS = (.25,.5,.75,1.,1.25,1.5,2.,2.4,3.,4.,6.,8.)
# 工位编号 0 是前桌，1 是后桌。模型中长度用米，质量用千克，角度用弧度。
# 世界 X 沿两桌的前后方向。从通道驶向前桌是 +X，驶向后桌是 -X。
# 工件自身原点在四柱底端所在的平面，TOP_Z 是从该原点到白色板面的高度。
PANEL_X, PANEL_Y = .200, .260
TOP_Z = .126
RECESS = .003
CLOTH = .0008
CLOTH_X, CLOTH_Y, CLOTH_OFFSET = .045, .035, .100
BASE_X, BASE_Y, BASE_HEIGHT = .220, .350, .080
SEAT_HEIGHT = BASE_HEIGHT+.004
CROSS_WIDTH = .020
CROSS_THICKNESS = .0008
FIXTURE_X = .430
# 下方的左右按背面照片来认，数值是板边到黑柱轴线的距离。
LEFT_POST_MARGIN, RIGHT_POST_MARGIN = .030, .050
PIN_X = PANEL_X - LEFT_POST_MARGIN - RIGHT_POST_MARGIN
PIN_Y = .170
PIN_RADIUS, LEG_RADIUS = .0056, .0105
CUP_HEIGHT = .026
CUP_BORE = .0067
CUP_MOUTH = .021
CUP_OUTER = .023
SOCKETS = tuple((x, y) for x in (-PIN_X/2, PIN_X/2) for y in (-PIN_Y/2, PIN_Y/2))
# SOCKETS 以底座黑十字为中心，PINS 以上盘为中心。背面视角的左方是工件局部 X 正向。
# 放置时要将柱组中心对准四孔中心，因此要把这两个原点之间的偏移补进目标位姿。
PIN_CENTER_OFFSET = np.array([(RIGHT_POST_MARGIN - LEFT_POST_MARGIN) / 2, 0.])
PINS = tuple(tuple(np.asarray(socket) + PIN_CENTER_OFFSET) for socket in SOCKETS)
# 黑布表面低于白板，GRIP_Z 则用于把识别出的工件原点换成夹爪的侧托高度。
CLOTH_Z = TOP_Z - RECESS + CLOTH
GRIP_Z = .116
WORK_DOCK_X = TABLE_NEAR_EDGE - .110
MAX_WORK_DOCK_X = WORK_DOCK_X + .026
# span 是两个手腕中心之间距离的一半。进爪比闭合时张得更开，roll 用于从两侧包住白板。
GRASP_SPAN = .112
APPROACH_SPAN = .147
WRIST_ROLL = np.deg2rad(72.)
CARRY = np.array([.224, 0., 1.011])
CROSS_TOP = BASE_HEIGHT+CROSS_THICKNESS
SOURCE_OFFSET = np.array([.004,.006,0.])
FRONT_WRIST_LATERAL_CLEARANCE = .006
# 灰框的两个深度边界从各自靠通道的桌边量起。下方参数描述的是物体中心的范围。
STATION_DEPTHS = ((.115,.235), (.120,.200))
STATION_HALF_WIDTHS = (.360,.360)
SCAN_OFFSETS = (0.,-.22,.22,-.36,.36)
SIDE_SEED = np.array([-.63,.78,1.70,-1.32,-1.94,.42,-.72])
CLAMP = .0003
# L7 的局部质量修正量，单位为千克。
L7_MASS_BIAS = .020


def fixture_seat(index):
    # 默认工位由底盘停靠位换算。后桌原点的 Z 取孔底高度，前桌取桌面高度。
    dock = DOCKS[index]
    return np.r_[dock[:2]+rotation(dock[2]) @ [FIXTURE_X,0.], TABLE_HEIGHT+(SEAT_HEIGHT if index else 0.)]


def station_bounds(station):
    # 两桌朝向相反，统一返回世界平面坐标的最小值和最大值，便于直接做范围判断。
    side = 1 if station == 0 else -1
    low_x, high_x = sorted(side*(TABLE_NEAR_EDGE+np.asarray(STATION_DEPTHS[station])))
    center_y = DOCKS[station,1]
    half_y = STATION_HALF_WIDTHS[station]
    return np.array([[low_x,center_y-half_y],[high_x,center_y+half_y]])


def box(body, name, center, size, material, *, dynamic=False, mass=None, contact=True):
    # size 是 MJCF 半尺寸。contact 为 false 时，几何仍可被相机渲染，用于黑十字等标记。
    geom = ET.SubElement(body, "geom", type="box", name=name, pos=values(center), size=values(size),
                         material=material, contype="4" if dynamic else "2",
                         conaffinity="7" if dynamic else "5")
    if mass is not None:
        geom.set("mass", str(mass))
    if not contact:
        geom.attrib.update(contype="0", conaffinity="0")
    return geom


def cylinder(body, name, center, radius, height, material, *, mass):
    return ET.SubElement(body, "geom", name=name, type="cylinder", pos=values(center),
                         size=values((radius,height*.5)), material=material, mass=str(mass),
                         contype="4", conaffinity="7", friction="1.15 .018 .003", condim="4")


def add_ring_meshes(assets, prefix, inside_low, inside_high, outside, height, *, pieces=18,
                    start=0., sweep=2*np.pi, square_outer=False):
    # 每个扇区是独立凸网格。内圈半径可随高度变化，组合后可以形成漏斗、开口弧壁或定位槽。
    # 把整圈做成单一碰撞网格时，凸包会填住中心孔，定位销便无法插入。
    names = []
    for i in range(pieces):
        angles = start + np.arange(i, i+2)*sweep/pieces
        outer = outside / np.maximum(abs(np.cos(angles)), abs(np.sin(angles))) if square_outer else (outside, outside)
        points = []
        for inside,z in ((inside_low,0.),(inside_high,height)):
            for r,angle in ((inside,angles[0]),(outer[0],angles[0]),
                            (outer[1],angles[1]),(inside,angles[1])):
                points.extend((r*np.cos(angle),r*np.sin(angle),z))
        name = f"{prefix}_{i}"
        ET.SubElement(assets, "mesh", name=name, vertex=values(points))
        names.append(name)
    return names


def add_ring(body, label, center, meshes, *, material="fixture_white", mass=None):
    # 带质量的扇区随工件一起运动。底座扇区走固定工位的碰撞类别，由孔壁和销产生接触。
    for i, mesh in enumerate(meshes):
        item = ET.SubElement(body,"geom",type="mesh",name=f"{label}_{i}",mesh=mesh,
                             pos=values(center),material=material)
        if mass is not None:
            item.attrib.update(contype="4",conaffinity="7",mass=str(mass/len(meshes)))
        else:
            item.attrib.update(contype="2",conaffinity="5",friction=".95 .024 .002",condim="4")


def add_fixture_mounts(assets, tray):
    """Build the photo-based mounts using estimated printed PLA masses."""
    white = "fixture_white"
    # 7A 是与上盘边缘齐平的长支架，直边和圆头拼出 U 形槽。
    half_width = .028
    x = -PANEL_X/2 + half_width
    y_top, y_start = PANEL_Y/2, .010
    nose_y = y_top - half_width
    box(tray,"fixture_7a_bed",(x,(y_start+y_top)/2,TOP_Z+.020),
        (half_width,(y_top-y_start)/2,.020),white,dynamic=True,mass=.067)
    for side in (-1,1):
        box(tray,f"fixture_7a_rail_{side}",(x+side*(half_width-.003),(y_start+nose_y)/2,TOP_Z+.044),
            (.003,(nose_y-y_start)/2,.004),
            white,dynamic=True,mass=.003)
    nose = add_ring_meshes(assets,"fixture_7a_nose_mesh",.022,.022,half_width,.008,pieces=12,sweep=np.pi)
    add_ring(tray,"fixture_7a_nose",(x,nose_y,TOP_Z+.040),nose,mass=.003)
    opening = add_ring_meshes(assets,"fixture_7a_opening_mesh",.0065,.0065,.012,.003,
                              pieces=12,square_outer=True)
    add_ring(tray,"fixture_7a_opening",(x,nose_y-.005,TOP_Z+.040),opening,mass=.001)

    # L7 由多个凸切片拼成弧形托，曲面和凹槽都能参与接触。
    x, y = -.074, -.047
    box(tray,"fixture_l7_bed",(x,y,TOP_Z+.004),(.026,.037,.004),white,dynamic=True,mass=.008)
    offsets = np.linspace(-.037,.037,13)
    rise = 1-np.sqrt(1-(offsets/.040)**2)
    surface = TOP_Z+.010+.026*rise/rise[0]
    cradle_masses = np.full(len(offsets)-1, .013/(len(offsets)-1))
    cradle_masses[:2] += L7_MASS_BIAS/2
    for i,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):
        section = ((y+start,TOP_Z+.008),(y+end,TOP_Z+.008),
                   (y+end,surface[i+1]),(y+start,surface[i]))
        name = f"fixture_l7_cradle_{i}"
        vertices = [component for edge in (x-.026,x+.026) for yy,z in section for component in (edge,yy,z)]
        ET.SubElement(assets,"mesh",name=name,vertex=values(vertices))
        ET.SubElement(tray,"geom",type="mesh",name=name,mesh=name,material=white,
                      contype="4",conaffinity="7",mass=str(cradle_masses[i]))
    box(tray,"fixture_l7_stop",(x+.018,y,TOP_Z+.013),(.006,.004,.004),white,dynamic=True,mass=.002)

    # L6 由浅圆槽和四个独立卡扣定位。
    x, y = .062, .064
    pocket = add_ring_meshes(assets,"fixture_l6_piece",.019,.019,.023,.004)
    add_ring(tray,"fixture_l6_pocket",(x,y,TOP_Z),pocket,mass=.0025)
    for name,dx,dy,sx,sy in (("left",-.029,0.,.004,.008),("right",.029,0.,.004,.008),
                             ("top",0.,.029,.008,.004),("bottom",0.,-.029,.008,.004)):
        box(tray,f"fixture_l6_stop_{name}",(x+dx,y+dy,TOP_Z+.005),(.9*sx,.9*sy,.005),
            white,dynamic=True,mass=.000375)

    # 7B 方座上的圆托开口朝向低导向条。全组以导向条内端和板面交点为基准等比缩放。
    scale = .88
    anchor = np.array([.006,-.037,TOP_Z])
    center = anchor + scale*np.array([.071,0.,.016])
    box(tray,"fixture_7b_riser",center,scale*np.array([.034,.034,.016]),white,dynamic=True,mass=.026)
    rim = add_ring_meshes(assets,"fixture_7b_piece",.028*scale,.029*scale,.034*scale,.007*scale,pieces=20,
                          start=np.deg2rad(210),sweep=np.deg2rad(300),square_outer=True)
    add_ring(tray,"fixture_7b_pocket",center+[0.,0.,.016*scale],rim,mass=.005)
    guide = anchor + scale*np.array([.024,-.016,.004])
    box(tray,"fixture_7b_guide",guide,scale*np.array([.024,.006,.004]),white,dynamic=True,mass=.003)


def create_cloth_texture(path):
    coords = np.arange(192)
    warp = np.sin(coords*2*np.pi/6)
    weft = np.sin(coords*2*np.pi/7)
    sample = 28. + 5*warp[None, :] + 4*weft[:, None] + 6*weft[:, None]*warp[None, :]
    rng = np.random.default_rng(172)
    sample += rng.normal(0,1.8,sample.shape)
    rgb = np.clip(sample[...,None] + [0.,0.,1.5],0,255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def make_fixture(output=SCENE):
    # 复用办公室场景里的桌子、底盘和双臂，用 L67 工件及四孔底座替换旧搬箱任务的箱子。
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        baseline=Path(tmp)/'office.xml'
        robot=build_office(baseline)
        scene=ET.parse(baseline).getroot()
        carpet=output.parent/'charcoal_carpet.png'
        copyfile(baseline.parent/'charcoal_carpet.png',carpet)
        scene.find("asset/texture[@name='charcoal_carpet']").set("file",str(carpet.resolve()))
    scene.set("model","H7 - L67 visual side lift")
    assets=scene.find("asset")
    cloth=output.parent/'black_woven_cloth.png'
    create_cloth_texture(cloth)
    ET.SubElement(assets,"texture",name="fixture_cloth_texture",type="2d",file=str(cloth.resolve()))
    ET.SubElement(assets,"material",name="fixture_cloth",texture="fixture_cloth_texture",
                  specular=".015",shininess=".02",reflectance="0")
    ET.SubElement(assets,"material",name="fixture_white",rgba=".91 .90 .87 1",shininess=".08",specular=".12")
    ET.SubElement(assets,"material",name="fixture_black",rgba=".035 .039 .044 1",shininess=".22",specular=".2")
    ET.SubElement(assets,"material",name="fixture_metal",rgba=".53 .55 .57 1",shininess=".65",specular=".6")
    socket_meshes=add_ring_meshes(assets,"fixture_socket_piece",CUP_BORE,CUP_MOUTH,CUP_OUTER,CUP_HEIGHT-.008)
    bore_meshes=add_ring_meshes(assets,"fixture_bore_piece",CUP_BORE,CUP_BORE,.0205,.008)
    world=scene.find("worldbody")
    for name in ("box_low","box_high"):
        world.remove(world.find(f"body[@name='{name}']"))
    # mocap 位姿由程序写入，便于拖动整个底座。底座和黑十字、孔壁一起移动，播放时固定在所选位置。
    base=ET.SubElement(world,"body",name="fixture_base_1",pos=values((*fixture_seat(1)[:2],TABLE_HEIGHT)),
                       quat="0 0 0 1",mocap="true")
    box(base,"fixture_plinth_1",(0,0,BASE_HEIGHT/2),
        (BASE_X/2,BASE_Y/2,BASE_HEIGHT/2),"fixture_white")
    tape_half = CROSS_WIDTH/2
    tape_z = BASE_HEIGHT+CROSS_THICKNESS/2
    tape_x, tape_y = BASE_X/2-.005, BASE_Y/2-.006
    box(base,"fixture_cross_long",(0,0,tape_z),(tape_x,tape_half,CROSS_THICKNESS/2),
        "fixture_cloth",contact=False)
    for side in (-1,1):
        center=side*(tape_y+tape_half)/2
        box(base,f"fixture_cross_side_{side}",(0,center,tape_z),
            (tape_half,(tape_y-tape_half)/2,CROSS_THICKNESS/2),"fixture_cloth",contact=False)
    for index,(x,y) in enumerate(SOCKETS):
        # 平面承托销尖，直壁约束最终位置，锥形杯口提供下放时的导向。
        box(base,f"fixture_seat_1_{index}",(x,y,BASE_HEIGHT+.002),(.024,.047,.002),"fixture_white")
        add_ring(base,f"fixture_bore_1_{index}",(x,y,SEAT_HEIGHT),bore_meshes)
        add_ring(base,f"fixture_cup_1_{index}",(x,y,SEAT_HEIGHT+.008),socket_meshes)
    # 上盘是自由刚体。顶层分成多个白色几何，给两块黑布留下真实的下凹空间。
    tray=ET.SubElement(world,"body",name="box_fixture",pos=values(fixture_seat(0)))
    ET.SubElement(tray,"joint",type="free",name="box_fixture_free",damping=".007")
    lower_top=TOP_Z-RECESS
    plate_under=TOP_Z-.017
    # 上盘只保留估算的打印质量，78 g 的顶层质量按各白色块的平面面积分配。
    top_shell_mass_per_area=.078/(PANEL_X*PANEL_Y-2*CLOTH_X*CLOTH_Y)
    box(tray,"fixture_plate", (0,0,(lower_top+plate_under)/2),
        (PANEL_X/2,PANEL_Y/2,(lower_top-plate_under)/2),"fixture_white",dynamic=True,mass=.174)
    for i,(a,b) in enumerate(((-PANEL_X/2,-CLOTH_X/2),(CLOTH_X/2,PANEL_X/2))):
        box(tray,f"fixture_surface_end_{i}",((a+b)/2,0,TOP_Z-RECESS/2),
            ((b-a)/2,PANEL_Y/2,RECESS/2),"fixture_white",dynamic=True,
            mass=top_shell_mass_per_area*(b-a)*PANEL_Y)
    left=CLOTH_OFFSET-CLOTH_Y/2
    right=CLOTH_OFFSET+CLOTH_Y/2
    for i,(a,b) in enumerate(((-PANEL_Y/2,-right),(-left,left),(right,PANEL_Y/2))):
        box(tray,f"fixture_surface_strip_{i}",(0,(a+b)/2,TOP_Z-RECESS/2),
            (CLOTH_X/2,(b-a)/2,RECESS/2),"fixture_white",dynamic=True,
            mass=top_shell_mass_per_area*CLOTH_X*(b-a))
    for i,y in enumerate((-CLOTH_OFFSET,CLOTH_OFFSET)):
        pad=box(tray,f"fixture_cloth_insert_{i}",(0,y,lower_top+CLOTH/2),
                (CLOTH_X/2,CLOTH_Y/2,CLOTH/2),"fixture_cloth",dynamic=True,mass=.001)
        pad.set("friction","1.55 .028 .006")
    for i,(x,y) in enumerate(PINS):
        # 黑柱下端有较细的定位销，只有销尖最终碰到孔底才算真正入座。
        cylinder(tray,f"fixture_leg_{i}",(x,y,(plate_under+.015)/2),LEG_RADIUS,
                 plate_under-.015,"fixture_black",mass=.0125)
        cylinder(tray,f"fixture_pin_{i}",(x,y,.0075),PIN_RADIUS,.015,"fixture_black",mass=.001)
        cylinder(tray,f"fixture_screw_{i}",(x,y,TOP_Z+.0008),.004,.0016,"fixture_metal",mass=.0008)
    add_fixture_mounts(assets,tray)
    pickup=fixture_seat(0)
    eye=pickup+[.74,-.46,.714]
    basis=frame_at(eye,pickup+[0.,0.,.118])
    ET.SubElement(world,"camera",name="fixture_detail",pos=values(eye),
                  xyaxes=values(np.r_[basis[:,0],basis[:,1]]),fovy="38")
    for actuator in scene.find("actuator").findall("position"):
        if actuator.attrib["name"].startswith(("L_gripper_", "R_gripper_")):
            actuator.attrib.update(kp="5900",kv="33")
    # 约束默认关闭。双爪实际接触上下两面后才启用仿真夹持，工件下放后解除约束并靠接触支撑。
    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene,"equality")
    ET.SubElement(equality,"weld",name="fixture_simulated_clamp",body1="L8_Link",
                  body2="box_fixture",active="false",solref=".009 1",torquescale=".18")
    add_fixture_sensors(scene,robot)
    ET.indent(scene)
    ET.ElementTree(scene).write(output,encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(output))


class MarkNotVisible(RuntimeError):
    pass


class FixtureCamera:
    def __init__(self, env, renderer):
        self.env = env
        self.sensors = env.sensors
        if isinstance(self.sensors,MujocoFixtureSensors):
            self.sensors.renderer = renderer

    def points_on_mark(self, station, plane):
        # 只使用桌面地图的边界、标记高度和 RGB-D 像素，在当前视野内寻找桌上的深色标记。
        frame = self.sensors.head_rgbd()
        xyz, color = frame.point_cloud(), frame.color
        center, half_size = self.env.desk_map[station]
        on_table = np.all(abs(xyz[:,:,:2]-center) <= half_size,axis=2)
        dark = np.max(color,axis=2)<83
        mask = dark & on_table & (abs(xyz[:,:,2]-plane)<.008)
        if self.env.viewer_overlay is not None:
            self.marker_frame = frame
            self.marker_image = color.astype(np.uint8)
            self.marker_pixels = np.argwhere(mask)
        return xyz[mask],mask

    def tray_pose(self, station):
        # 前桌的黑布随工件直接落在桌面上。后桌的工件坐在四孔底座上，使用对应的黑布高度带。
        plane=TABLE_HEIGHT+(SEAT_HEIGHT if station else 0.)+CLOTH_Z
        points,mask=self.points_on_mark(station,plane)
        components=label(mask,np.ones((3,3),dtype=int))[0][mask]
        candidates=[]
        for component in np.flatnonzero(np.bincount(components)>=60):
            group=components==component
            lo,hi=np.quantile(points[group],[.02,.98],axis=0)
            size=hi[:2]-lo[:2]
            if np.all(size>=[.018,.013]) and np.all(size<=[.060,.050]):
                candidates.append(((lo+hi)/2,group))
        # 用工件上两块布的已知间距配对，避免把孤立黑点或遮挡下的一小片布当成目标。
        best=None
        for i,(a,g_a) in enumerate(candidates):
            for b,g_b in candidates[i+1:]:
                score=abs(a[0]-b[0])+abs(abs(a[1]-b[1])-2*CLOTH_OFFSET)
                if score<.045 and (best is None or score<best[0]):
                    best=score,((a,g_a),(b,g_b))
        if best is None:
            raise MarkNotVisible("Both recessed black fabric markers must be visible.")
        yaw=self.env.actual_base()[2]
        ordered=sorted(best[1],key=lambda item:(item[0][:2]@rotation(yaw))[1])
        (a,g_a),(b,g_b)=ordered
        # 两块布的中点给出工件平面位置，连线给出横向，再转成工件朝向。Z 从布面换算到柱底原点。
        pose=(a+b)/2-[0,0,CLOTH_Z]
        lateral=b-a
        heading=np.arctan2(-lateral[0],lateral[1])
        if self.env.viewer_overlay is not None:
            self.env.viewer_overlay.record("cloth",self.marker_image,
                                           [self.marker_pixels[g_a],self.marker_pixels[g_b]],pose,heading)
        return pose, heading

    def target_pose(self):
        points,_=self.points_on_mark(1,TABLE_HEIGHT+CROSS_TOP)
        if len(points)<120:
            raise MarkNotVisible("Black cross on the destination base is not visible.")
        base=self.env.actual_base()
        local=(points[:,:2]-base[:2])@rotation(base[2])
        # 底座摆放界面保持朝向与桌边一致。两条长黑线分别形成 X 和 Y 方向的投影峰值。
        peaks=[]
        for axis in local.T:
            bins=np.floor((axis-axis.min())/.004).astype(int)
            votes=np.convolve(np.bincount(bins),np.ones(5),mode="full")
            at_peak=abs(bins-(np.argmax(votes)-2))<=2
            peaks.append(np.median(axis[at_peak]))
        nominal_x,nominal_y=peaks
        # 从十字交点附近向外取两条线的点，各拟合一条直线，避免把两条线的点混进同一次拟合。
        xmask=(abs(local[:,0]-nominal_x)>.044)&(abs(local[:,1]-nominal_y)<.040)
        ymask=(abs(local[:,1]-nominal_y)>.051)&(abs(local[:,0]-nominal_x)<.043)
        xline,yline=local[xmask],local[ymask]
        if (len(xline)<35 or len(yline)<35 or np.ptp(xline[:,0])<.034 or np.ptp(yline[:,1])<.080):
            raise MarkNotVisible("Both axes of the destination cross must be visible.")
        mx,bx=np.polyfit(xline[:,0],xline[:,1],1)
        my,by=np.polyfit(yline[:,1],yline[:,0],1)
        if max(abs(mx),abs(my))>.15:
            raise MarkNotVisible("Dark marks do not form the expected cross.")
        # 求 y = mx*x + bx 与 x = my*y + by 的交点，得到底盘局部坐标中的四孔中心。
        cx=(by+my*bx)/(1-my*mx)
        cy=bx+mx*cx
        heading=base[2]+np.arctan(mx)
        socket_center=base[:2]+rotation(base[2])@[cx,cy]
        # 黑十字是孔组中心，放置目标是上盘原点。按识别朝向旋转柱组偏移，再从孔组中心减掉它。
        tray_center=socket_center-rotation(heading)@PIN_CENTER_OFFSET
        cross_height=np.median(points[:,2])
        if self.env.viewer_overlay is not None:
            # 把用于定位的三维交点投回原图。状态栏的坐标对应实测交点，托盘目标另有柱偏移补偿。
            detected=np.r_[socket_center,cross_height]
            pixel=self.marker_frame.project(detected)
            self.env.viewer_overlay.record("cross",self.marker_image,
                                           [self.marker_pixels[xmask],self.marker_pixels[ymask]],
                                           detected,heading,pixel)
        return np.r_[tray_center,cross_height-CROSS_TOP+SEAT_HEIGHT], heading

    def verify_placement(self, station, target, observed):
        error=observed[0]-target[0]
        planar=float(np.linalg.norm(error[:2]))
        yaw=abs(angle_delta(observed[1],target[1]))
        if planar>(.008 if station else .020) or abs(error[2])>.006 or yaw>.06:
            raise RuntimeError(f"Visual placement check failed at desk {station+1}: {1000*planar:.1f} mm, "
                               f"height {1000*error[2]:.1f} mm, heading {np.rad2deg(yaw):.1f} deg")
        return {"xy_error_mm":round(planar*1000,3),"height_error_mm":round(float(error[2])*1000,3),
                "yaw_error_deg":round(float(np.rad2deg(yaw)),3)}


class FixtureTransfer(OfficeTransfer):
    # 复用办公室环境中的底盘驱动、双臂控制和接触接口，覆盖 L67 特有的抓放流程。
    drive_speed = .17
    turn_speed = .72

    def __init__(self, model, *, sensors: FixtureSensorInputs | None = None):
        # 缓存几何和刚体编号。两块黑布按左、右夹爪的接触检查顺序绑定。
        super().__init__(model,payload_suffixes=("fixture",),
                         grasp_geoms=(("fixture_cloth_insert_1","fixture_cloth_insert_0"),))
        self.fixture_body=model.body("box_fixture").id
        self.clamp=model.equality("fixture_simulated_clamp").id
        self.pin_geoms=[model.geom(f"fixture_pin_{i}").id for i in range(4)]
        self.seat_geoms=[model.geom(f"fixture_seat_1_{i}").id for i in range(4)]
        self.target_body=model.body("fixture_base_1").id
        self.target_mocap=int(model.body_mocapid[self.target_body])
        self.desk_geoms.update(np.flatnonzero(model.geom_bodyid==self.target_body))
        self.mount_geoms={i for i in np.flatnonzero(model.geom_bodyid==self.fixture_body)
                          if model.geom(i).name.startswith(("fixture_7a_","fixture_7b_","fixture_l6_","fixture_l7_"))}
        self.source_world=fixture_seat(0)+SOURCE_OFFSET
        self.sensors = MujocoFixtureSensors(model,self.data) if sensors is None else sensors
        self.desk_map = [(model.geom(i).pos[:2].copy(),model.geom(i).size[:2].copy())
                         for i in self.table_tops]
        self.viewer_overlay=None
        self.read_viewer_speed=None
        self.evaluate_simulation=False

    def report(self, stage, next_action):
        if self.viewer_overlay is not None:
            self.viewer_overlay.report(stage,next_action)

    def actual_base(self):
        return self.sensors.base_pose()

    def tick(self, viewer=None):
        if viewer is not None and self.read_viewer_speed is not None:
            requested=self.read_viewer_speed()
            if requested!=self.playback_speed:
                # 从当前控制步重新定时，改速时保持轨迹连续，也避免按减速键后突然停很久。
                self.start=monotonic()-self.tick_count/(RATE*requested)
                self.playback_speed=requested
        super().tick(viewer)
        if viewer is not None and self.viewer_overlay is not None:
            self.viewer_overlay.refresh()

    def reset(self, source_xy=None, target_xy=None):
        # 摆放真值只用于仿真初始化、底座物理固定和验收，控制停靠由相机另行规划。
        self.source_origin = self.source_world.copy()
        if source_xy is not None:
            self.source_origin[:2] = source_xy
        self.target_world = fixture_seat(1)
        if target_xy is not None:
            self.target_world[:2] = target_xy
        self.mount_contacts = 0
        self.holding = False
        super().reset(front_poses=(self.source_origin,))
        self.data.mocap_pos[self.target_mocap] = [*self.target_world[:2],TABLE_HEIGHT]
        mujoco.mj_forward(self.model,self.data)
        self.arm_roll=0.
        self.home_side=HOME_POINT-[0,0,ARM_RAISE]
        self.workdocks = np.full((2,2),np.nan)
        self.observation_docks = DOCKS.copy()

    def move_to_observation(self, station, dock, viewer):
        lateral=abs(self.base_command[1]-dock[1])
        yaw_error=abs(angle_delta(dock[2],self.base_command[2]))
        if lateral>1e-6 or yaw_error>1e-6:
            self.shuttle(station,viewer,dock=dock)
        elif abs(self.base_command[0]-dock[0])>1e-6:
            self.drive(*dock[:2],viewer)

    def search_station(self, station, detect, viewer):
        for number,offset in enumerate(SCAN_OFFSETS,1):
            dock=DOCKS[station].copy()
            dock[1]+=offset
            self.report(f"{'后桌' if station else '前桌'}观察点 {number}/{len(SCAN_OFFSETS)}",
                        "换位后搜索黑十字" if station else "换位后搜索两块黑布")
            self.move_to_observation(station,dock,viewer)
            try:
                return detect()
            except MarkNotVisible:
                pass
        raise MarkNotVisible(f"No marker found on desk {station+1} after the observation sweep.")

    def plan_station(self, station, detected_pose):
        # 只依据第一帧视觉测量安排朝向已知的靠桌路线。后桌仍在外侧复拍后才开始插放。
        point,heading=detected_pose
        center=point[:2]+rotation(heading)@PIN_CENTER_OFFSET if station else point[:2]
        y=center[1] if station else center[1]-FRONT_WRIST_LATERAL_CLEARANCE
        center_y=DOCKS[station,1]
        half_width=STATION_HALF_WIDTHS[station]
        work_y=np.clip(y,center_y-half_width,center_y+half_width)
        if abs(work_y-self.base_command[1])<.004:
            work_y=self.base_command[1]
        if station:
            work_x=np.clip(center[0]+.260,-MAX_WORK_DOCK_X,DOCKS[1,0])
            observe_x=max(-.760,center[0]+FIXTURE_X)
        else:
            work_x=np.clip(center[0]-.264,DOCKS[0,0],MAX_WORK_DOCK_X)
            observe_x=DOCKS[0,0]
        self.workdocks[station]=[work_x,work_y]
        self.observation_docks[station,:2]=[observe_x,work_y]

    def enter_workspace(self, station, viewer):
        # 从观察区直行靠桌后检查实际底盘位姿。底盘位置或朝向不合格时，中止本轮进爪。
        self.drive(*self.workdocks[station],viewer)
        base = self.actual_base()
        position_error = np.linalg.norm(base[:2]-self.workdocks[station])
        heading_error = abs(angle_delta(base[2],DOCKS[station,2]))
        if position_error > .010 or heading_error > .025:
            raise RuntimeError(f"Base did not settle at the work position for desk {station+1}.")

    def step(self, action):
        # 播放阶段在每一步物理推进前固定底座平移和朝向，防止查看器拖动干扰入座。
        self.data.mocap_pos[self.target_mocap] = [*self.target_world[:2],TABLE_HEIGHT]
        self.data.mocap_quat[self.target_mocap] = [0.,0.,0.,1.]
        super().step(action)

    def update_score(self):
        # 父类统计机器人与工位的接触。这里另外记录机械臂碰到工件突起的采样。
        if not self.evaluate_simulation:
            return
        super().update_score()
        for contact in self.data.contact:
            for a,b in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
                if a in self.mount_geoms and self.model.geom_contype[b]&1:
                    self.mount_contacts += 1

    def use_side_grip_height(self, viewer):
        # 先把升降杆降到侧托的预设高度。停稳后同步实际升降关节到 IK 模型，统一两臂的基准。
        for height in np.linspace(self.sensors.lift_height(),0,15):
            self.data.ctrl[self.lift_actuator]=height
            self.tick(viewer)
        self.hold(7,viewer)
        height=self.sensors.lift_height()
        self.ik.data.qpos[self.lift_qpos]=height
        self.home_side=HOME_POINT+[0,0,height-ARM_RAISE]
        self.local_point=self.home_side.copy()

    def side_move(self, point, yaw, closure, steps, viewer, *, span=GRASP_SPAN, roll=WRIST_ROLL):
        # point 是底盘局部平面上的双腕中点，Z 沿用世界高度。span 决定左右腕各自的横向偏置。
        # 对中点、方向、腕部翻转和夹爪开度同时插值，然后为每个控制步求解两只 7 轴机械臂的关节目标。
        start_point=self.local_point.copy()
        start_yaw,start_span,start_roll=self.local_yaw,self.arm_span,self.arm_roll
        start_open=self.arm_command[-1]
        q=self.arm_command[:14].reshape(2,7).copy()
        for f in np.linspace(0,1,steps+1)[1:]:
            # 平滑插值让首尾速度趋近于零。左右手腕以相反的 roll 向白板两侧翻转。
            alpha=f*f*(3-2*f)
            center=start_point+(point-start_point)*alpha
            direction=start_yaw+angle_delta(yaw,start_yaw)*alpha
            lateral=(start_span+(span-start_span)*alpha)*np.array([-np.sin(direction),np.cos(direction),0])
            tilt=start_roll+(roll-start_roll)*alpha
            for side in (0,1):
                sign=1-2*side
                wrist=center+sign*lateral
                try:
                    q[side]=self.ik.solve(side,wrist,direction,q[side],roll=-sign*tilt)
                except RuntimeError:
                    # 常规用上一帧关节角热启动，失败时改用侧托姿态的参考初值重试。
                    seed=SIDE_SEED if side==0 else -SIDE_SEED
                    q[side]=self.ik.solve(side,wrist,direction,seed,roll=-sign*tilt)
            travel=start_open+(closure-start_open)*alpha
            self.arm_command=np.r_[q.ravel(),travel,travel]
            self.tick(viewer)
        self.local_point=np.asarray(point).copy()
        self.local_yaw,self.arm_span,self.arm_roll=yaw,span,roll

    def pin_tip(self, geom):
        # 定位销圆柱中心减去轴线方向的半长，得到销底端点的世界坐标。
        axis=self.data.geom_xmat[geom].reshape(3,3)[:,2]
        return self.data.geom_xpos[geom]-axis*.0075

    def simulation_support_metrics(self, station):
        # 仅为离线仿真评分读取孔底接触和销尖误差，返回值不决定后续动作。
        origin=self.target_world if station else self.source_origin
        dock=DOCKS[station]
        support_ids=self.seat_geoms if station else [self.table_tops[0]]*4
        support_offsets=SOCKETS if station else PINS
        rows=[]
        for i,(tip_geom,support_geom,offset) in enumerate(zip(self.pin_geoms,support_ids,support_offsets)):
            expected=origin+np.r_[rotation(dock[2])@offset,0]
            error=self.pin_tip(tip_geom)-expected
            rows.append({"pin":i+1,"xy_error_mm":round(float(np.linalg.norm(error[:2])*1000),3),
                         "height_error_mm":round(float(error[2]*1000),3),
                         "supported":bool(support_geom in self.contact_ids({tip_geom}))})
        return rows

    def clamp_fixture(self, observed_pose):
        # 每个夹爪的两指都要有接触力。触觉反馈没有接触对方的几何名称。
        forces=self.sensors.fingertip_forces()
        if np.any(forces<.10):
            raise RuntimeError(f"Four fingertip contacts were not confirmed: {forces.round(2).tolist()} N")
        wrist_xyz,wr=self.sensors.left_wrist()
        world_pos=observed_pose[0]
        measured_yaw=observed_pose[1]
        measured_rotation=np.eye(3)
        measured_rotation[:2,:2]=rotation(measured_yaw)
        # 视觉识别到的工件位姿转换到左腕坐标系，放件时可根据左腕运动重新估计手里的工件位置。
        self.observed_grasp_offset=wr.T@(world_pos-wrist_xyz)
        self.observed_grasp_rotation=wr.T@measured_rotation
        # 仿真辅助夹持也使用视觉估计的相对姿态。实机由实际夹持提供保持力。
        quaternion=np.empty(4)
        mujoco.mju_mat2Quat(quaternion,self.observed_grasp_rotation.ravel())
        self.model.eq_data[self.clamp,3:10]=np.r_[self.observed_grasp_offset,quaternion]
        self.data.eq_active[self.clamp]=True
        self.holding=True
        return forces.round(3).tolist()

    def carried(self):
        # 以接触确认和腕反馈估计搬运状态及最低销尖高度。
        if not self.holding:
            raise RuntimeError("Grasp has not been confirmed by the fingertips.")
        xyz,basis=self.estimated_payload_frame()
        pin_height=xyz[2]+min(np.asarray(PINS)@basis[2,:2])
        if pin_height<TABLE_HEIGHT+SEAT_HEIGHT+CUP_HEIGHT+.004:
            raise RuntimeError("Estimated payload height does not clear the stations.")

    def estimated_payload_frame(self):
        wrist_xyz,wr=self.sensors.left_wrist()
        return wrist_xyz+wr@self.observed_grasp_offset,wr@self.observed_grasp_rotation

    def current_tray_from_wrist(self):
        # 组合当前腕位姿和抓取时记录的腕到工件变换，得到工件估计位姿，给下放前的修正使用。
        xyz,basis=self.estimated_payload_frame()
        heading=basis[:,0]
        return xyz,np.arctan2(heading[1],heading[0])

    def pick_fixture(self, viewer, observed_pose):
        # 相机给的是工件世界位姿。先换算到当前底盘坐标，再加上水平侧托相对柱底的高度。
        self.report("工件已定位","双臂从两侧水平进爪")
        world,heading=observed_pose
        grasp=self.local_coordinates(world)+[0,0,GRIP_Z]
        yaw=angle_delta(heading,self.actual_base()[2])
        high=grasp.copy()
        # 大张开的手腕先留在够得着的准备位置，避免靠近底盘时一开始就超出双臂工作范围。
        high[0]=max(high[0], .260)
        if world[2] > TABLE_HEIGHT+.04:
            # 后桌托盘在底座上更高，先在盘外翻腕，再下降到可水平进爪的高度。
            high[2]=.970
            self.side_move(high,yaw,OPEN,20,viewer,span=.234,roll=0.)
            self.side_move(high,yaw,OPEN,20,viewer,span=.206)
            self.side_move(grasp,yaw,OPEN,15,viewer,span=.177)
            self.side_move(grasp,yaw,OPEN,18,viewer)
        else:
            # 前桌先抬手、外侧翻腕、降到侧托高度，再水平收进黑布两边。
            high[2]=.966
            self.side_move(high,yaw,OPEN,17,viewer,span=.202,roll=0.)
            self.side_move(high,yaw,OPEN,19,viewer,span=APPROACH_SPAN)
            self.side_move(grasp,yaw,OPEN,15,viewer,span=APPROACH_SPAN)
            self.side_move(grasp,yaw,OPEN,15,viewer)
        # 从指尖读数判断张开的夹爪是否遇到阻挡，避免用工件实际位移作为控制条件。
        self.pregrasp_tip_force_n=float(np.max(self.sensors.fingertip_forces()))
        if self.pregrasp_tip_force_n>5.:
            raise RuntimeError(f"Unexpected open-finger load: {self.pregrasp_tip_force_n:.2f} N")
        self.report("双臂已到抓取点","闭合夹爪并核对上下指接触")
        self.side_move(grasp,yaw,CLAMP,12,viewer)
        contacts=self.clamp_fixture(observed_pose)
        self.report("双手接触已确认","托起工件并收成搬运姿态")
        self.side_move(grasp+[0,0,.065],yaw,CLAMP,14,viewer)
        self.side_move(CARRY,0.,CLAMP,16,viewer)
        self.carried()
        return contacts

    def place_fixture(self, viewer, target_pose, station):
        # 先到目标上方 65 mm。用视觉记下的工件相对手腕位姿修正 XY 和朝向，再垂直下放。
        self.report("后桌放件" if station else "前桌放回","在目标上方修正位置和朝向")
        world,heading=target_pose
        drop=self.local_coordinates(world)+[0,0,GRIP_Z+.001]
        goal_yaw=angle_delta(heading,self.actual_base()[2])
        lift=.065
        self.side_move(drop+[0,0,lift],goal_yaw,CLAMP,18,viewer)
        self.hold(5,viewer)
        xyz,measured_heading=self.current_tray_from_wrist()
        correction=world+[0,0,lift+.001]-xyz
        correction[:2]=rotation(-self.actual_base()[2])@correction[:2]
        aim=self.local_point+correction
        aim_yaw=self.local_yaw+angle_delta(heading,measured_heading)
        self.side_move(aim,aim_yaw,CLAMP,10,viewer)
        release=aim-[0,0,lift]
        self.report("对准目标","下放四柱并释放夹爪" if station else "下放工件并释放夹爪")
        self.side_move(release,aim_yaw,CLAMP,23,viewer)
        self.hold(4,viewer)
        # 先让定位销落稳，再解除仿真夹持约束、打开夹爪，最后退出工件区域。
        self.data.eq_active[self.clamp]=False
        self.holding=False
        self.report("工件已下放","打开夹爪并退到观察位")
        self.side_move(release,aim_yaw,OPEN,11,viewer)
        if station:
            # 后桌入座后先向前错开一点并张开双臂，让夹爪避开 7A 高支架再收腕。
            retreat=release+np.array([.015,0.,0.])
            self.side_move(retreat,aim_yaw,OPEN,12,viewer,span=APPROACH_SPAN)
            self.side_move(retreat,aim_yaw,OPEN,12,viewer,span=.196)
            clear=np.array([retreat[0],0.,.970])
            self.side_move(clear,0.,OPEN,17,viewer,span=.196)
        else:
            self.side_move(release,aim_yaw,OPEN,12,viewer,span=APPROACH_SPAN)
            self.side_move(aim,aim_yaw,OPEN,12,viewer,span=.174)
            clear=np.array([.261,0.,.966])
            self.side_move(clear,0.,OPEN,17,viewer,span=.174)
        # 保持腕部外翻离开桌边，底盘退回观察位后再回正、收臂，避免扫过工件突起。
        self.drive(*self.observation_docks[station,:2],viewer)
        self.side_move(clear,0.,OPEN,15,viewer,span=.202,roll=0.)
        self.side_move(self.home_side,0.,OPEN,14,viewer,span=.182,roll=0.)
        self.hold(7,viewer)


def run(env, viewer=None, speed=1., renderer=None, *, source_xy=None, target_xy=None, evaluate=False):
    # 默认场景与窗口播放共用这一入口，区别在于是否同步查看器和限制播放速度。
    # source_xy 和 target_xy 只负责重置物理场景。车的停靠点与双臂抓放目标来自相机。
    if renderer is None:
        with mujoco.Renderer(env.model,height=600,width=800) as offscreen:
            return run(env,viewer,speed,offscreen,source_xy=source_xy,target_xy=target_xy,evaluate=evaluate)
    env.evaluate_simulation=evaluate
    if viewer is None:
        env.reset(source_xy,target_xy)
    else:
        with viewer.lock():
            env.reset(source_xy,target_xy)
        viewer.sync()
    env.playback_speed=speed
    env.start=monotonic()
    initial=env.simulation_support_metrics(0) if evaluate else None
    trips=[]
    env.report("准备前桌取件","调整升降杆并驶向取件停靠点")
    env.use_side_grip_height(viewer)
    vision=FixtureCamera(env,renderer)
    first_view=env.search_station(0,lambda:vision.tray_pose(0),viewer)
    env.plan_station(0,first_view)
    env.report("前桌黑布已定位","根据首次识别调整停靠点")
    env.move_to_observation(0,env.observation_docks[0],viewer)
    # 底盘离桌时先抬起张开的双腕，避免未就位时夹爪处于工件的扫掠区域。
    env.side_move(np.array([.260,0.,.966]),0.,OPEN,24,viewer,span=.234,roll=0.)
    env.enter_workspace(0,viewer)
    env.report("前桌已停稳","复拍两块黑布并校准取件位置")
    original=vision.tray_pose(0)
    source=original
    # 目标工位先是后桌、再是前桌。去程找黑十字，回程复用前桌第一次看到的工件位姿。
    for station in (1,0):
        grasp_contacts=env.pick_fixture(viewer,source)
        env.report("工件已托起","经中间通道驶向后桌观察位" if station else "经中间通道返回前桌")
        if station:
            first_view=env.search_station(1,vision.target_pose,viewer)
            env.plan_station(1,first_view)
            cross_xy=first_view[0][:2]+rotation(first_view[1])@PIN_CENTER_OFFSET
            print(json.dumps({"cross_first_seen_from":env.actual_base().round(5).tolist(),
                              "cross_first_detected_xy":cross_xy.round(6).tolist(),
                              "vision_planned_rear_dock":env.observation_docks[1].round(5).tolist()}),flush=True)
            env.report("看到后桌黑十字","根据视觉测量调整停靠点")
            env.move_to_observation(1,env.observation_docks[1],viewer)
            env.report("后桌调整停稳","复拍黑十字并更新放置位姿")
            target=vision.target_pose()
        else:
            env.shuttle(station,viewer,dock=env.observation_docks[station])
            env.report("前桌观察位已停稳","使用第一次视觉记录的位姿")
            target=original
        print(json.dumps({"target_observed_from": env.actual_base().round(5).tolist(),
                          "target_xyz": target[0].round(6).tolist()}),flush=True)
        env.report("后桌黑十字已定位" if station else "已读取前桌定位记录","底盘靠近目标桌面")
        env.enter_workspace(station,viewer)
        env.carried()
        env.place_fixture(viewer,target,station)
        feet=env.simulation_support_metrics(station) if evaluate else None
        row={"from":2-station,"to":station+1,"pickup_marker_xyz":source[0].round(6).tolist(),
             "placement_marker_xyz":target[0].round(6).tolist(),
             "target_marker":"black cross" if station else "remembered cloth marker pose",
             "fingertip_forces_n":grasp_contacts,"open_finger_force_n":round(env.pregrasp_tip_force_n,3)}
        if feet is not None:
            row["simulation_pin_metrics"]=feet
        if station:
            # 复拍供放件确认，也作为返程取件的第一手输入。
            env.report("后桌放件后复拍","重新靠桌并检查两块黑布")
            env.side_move(np.array([.260,0.,.970]),0.,OPEN,24,viewer,span=.234,roll=0.)
            env.enter_workspace(station,viewer)
        else:
            env.report("前桌放件后复拍","检查工件是否回到首次识别的位置")
        landed=vision.tray_pose(station)
        row["visual_placement"]=vision.verify_placement(station,target,landed)
        source=landed
        trips.append(row)
        print(json.dumps(row),flush=True)
    result={"sim_seconds":env.tick_count/RATE,"trips":trips,
            "grasp_mode":"side entry with fingertip sensing and simulated hold","success":len(trips)==2}
    if evaluate:
        result["simulation_evaluation"]={"initial_support":initial,"robot_contact_samples":env.table_contacts,
                                         "mount_contact_samples":env.mount_contacts}
    return result

def run_viewer(env, speed):
    # 编辑模式只更新摆放和视角。播放模式把拖动结果传给 run()，从两个选定位置开始搬运。
    import glfw
    from mujoco import viewer

    model, data = env.model, env.data
    play, edit, reset, change_view = Event(), Event(), Event(), Event()
    keys = {ord("P"): play, ord("E"): edit, ord("R"): reset, ord("V"): change_view}
    speed_keys = {glfw.KEY_EQUAL:1,ord("+"):1,glfw.KEY_KP_ADD:1,
                  glfw.KEY_MINUS:-1,glfw.KEY_KP_SUBTRACT:-1,glfw.KEY_0:0,glfw.KEY_KP_0:0}
    speed_changes = SimpleQueue()

    def on_key(key):
        # 按键回调只通知主循环。物理状态和查看器对象由主循环在锁内更新。
        event = keys.get(key)
        if event is not None:
            event.set()
        elif key in speed_keys:
            speed_changes.put(speed_keys[key])

    def update_speed():
        nonlocal speed
        before=speed
        while True:
            try:
                change=speed_changes.get_nowait()
            except Empty:
                break
            if change>0:
                speed=next((option for option in PLAYBACK_SPEEDS if option>speed),speed)
            elif change<0:
                speed=next((option for option in reversed(PLAYBACK_SPEEDS) if option<speed),speed)
            else:
                speed=1.
        if speed!=before:
            overlay.set_speed(speed)
            print(f"FIXTURE_PLAYBACK_SPEED={speed:g}",flush=True)
        return speed

    qpos = int(env.boxes_qpos[0])
    desk_centers = model.geom_pos[env.table_tops,:2]
    footprints = np.array([[PANEL_X,PANEL_Y],[BASE_X,BASE_Y]])
    # 按物体外廓裁剪拖动中心。因此允许在整张桌面摆放，但工件和底座都要留在桌面内。
    drag_half = model.geom_size[env.table_tops,:2] - footprints/2 - .005
    initial_xy = np.array([env.source_world[:2],fixture_seat(1)[:2]])
    placed_xy = initial_xy.copy()
    bounds = np.array([station_bounds(0),station_bounds(1)])
    guide_centers = bounds.mean(axis=1)
    # 验证用的是物体中心范围。画灰框时再加上外廓半尺寸，用户可直接比较物体边缘和灰框。
    guide_halves = (bounds[:,1]-bounds[:,0]+footprints)/2
    edit_text = ("Gray outlines show tested placement areas",
                 "Double-click either object, then Ctrl + Shift + right drag",
                 "P  Play from here     R  Restore default     V  Switch view",
                 "+ / -  Playback speed     0  Normal speed")
    env.reset()
    with (
        mujoco.Renderer(model,height=600,width=800) as renderer,
        mujoco.Renderer(model,height=240,width=320) as camera_renderer,
        viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False,
                              key_callback=on_key) as handle,
    ):
        overlay=FixtureViewerOverlay(env,handle,camera_renderer)
        env.viewer_overlay=overlay
        env.read_viewer_speed=update_speed
        overlay.set_speed(speed)

        def show(*lines):
            handle.set_texts((None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "\n".join(lines), None))

        def update_edit_text(inside, message=None):
            status = [f"{name}: {'inside' if ok else 'outside'} tested area"
                      for name,ok in zip(("Pickup", "Placement"),inside)]
            prefix = () if message is None else (message,)
            show(*prefix, *edit_text, *status)

        def inside_station_areas():
            return tuple(np.all((bounds[:,0] <= placed_xy) & (placed_xy <= bounds[:,1]),axis=1))

        def set_view(view):
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            handle.cam.fixedcamid = -1
            if view < 3:
                xy = desk_centers[view-1] if view else desk_centers.mean(axis=0)
                handle.cam.lookat[:] = [*xy,TABLE_HEIGHT]
                handle.cam.distance = 2.45 if view else 6.6
                handle.cam.azimuth = 180
                handle.cam.elevation = -89
            else:
                handle.cam.lookat[:] = [0., -.02, .70]
                offset = model.camera("workcell").pos - handle.cam.lookat
                handle.cam.distance = float(np.linalg.norm(offset))
                handle.cam.azimuth = float(180 + np.rad2deg(np.arctan2(offset[1], offset[0])))
                handle.cam.elevation = float(-np.rad2deg(np.arctan2(offset[2], np.linalg.norm(offset[:2]))))

        def begin_edit(message=None):
            # 恢复机械臂起始状态，同时使用上一次摆放坐标来重置两件物体。
            with handle.lock():
                env.reset(*placed_xy)
                handle.perturb.select = 0
                handle.perturb.active = 0
                handle.user_scn.ngeom = guide_size
            inside = inside_station_areas()
            update_edit_text(inside, message)
            overlay.reset_detection()
            env.report("摆放工件和底座","按 P 开始搬运")
            handle.sync()
            overlay.refresh()
            return inside

        view = 0
        with handle.lock():
            handle.opt.geomgroup[3] = 0
            set_view(view)
            # 灰框只画在查看器临时场景中，不进入物理碰撞和机器人 RGB-D 图像。
            guide = handle.user_scn
            guide_size = 0
            edge = .0035
            for center,(half_x,half_y) in zip(guide_centers,guide_halves):
                boxes = [(0.,0.,half_x,half_y)]
                boxes += [(sign*(half_x-edge),0.,edge,half_y) for sign in (-1,1)]
                boxes += [(0.,sign*(half_y-edge),half_x,edge) for sign in (-1,1)]
                for index,(x,y,dx,dy) in enumerate(boxes):
                    shade = .24 if index == 0 else .10
                    mujoco.mjv_initGeom(guide.geoms[guide_size],mujoco.mjtGeom.mjGEOM_BOX,
                                        np.array([dx,dy,.00025]),
                                        np.array([*(center+[x,y]),TABLE_HEIGHT+.001+index*.0001]),
                                        np.eye(3).ravel(),np.array([shade,shade,shade,1.],dtype=np.float32))
                    guide_size += 1
        was_inside = begin_edit()
        editing = True
        print("FIXTURE_VIEWER_READY", flush=True)
        while handle.is_running():
            update_speed()
            handle.sync()
            if change_view.is_set():
                change_view.clear()
                view = (view+1)%4
                with handle.lock():
                    set_view(view)
            if editing:
                with handle.lock():
                    perturb = handle.perturb
                    # 前桌工件用自由关节 qpos 接收鼠标平移，后桌底座用 mocap 位姿接收平移。
                    if perturb.active == mujoco.mjtPertBit.mjPERT_TRANSLATE and perturb.select in (env.fixture_body,env.target_body):
                        mujoco.mjv_applyPerturbPose(model, data, perturb, 1)
                        if perturb.select == env.fixture_body:
                            placed_xy[0] = data.qpos[qpos:qpos+2]
                        else:
                            placed_xy[1] = data.mocap_pos[env.target_mocap,:2]
                    placed_xy = np.clip(placed_xy,desk_centers-drag_half,desk_centers+drag_half)
                    data.qpos[qpos:qpos+2] = placed_xy[0]
                    # 只接受平面拖动，锁定两件物体的高度和朝向，每次更新后做前向运动学刷新画面。
                    data.qpos[qpos+2] = TABLE_HEIGHT
                    data.qpos[qpos+3:qpos+7] = [1., 0., 0., 0.]
                    data.mocap_pos[env.target_mocap] = [*placed_xy[1],TABLE_HEIGHT]
                    data.mocap_quat[env.target_mocap] = [0.,0.,0.,1.]
                    mujoco.mj_forward(model, data)
                inside = inside_station_areas()
                if inside != was_inside:
                    update_edit_text(inside)
                    was_inside = inside
            if reset.is_set() or edit.is_set():
                if reset.is_set():
                    placed_xy = initial_xy.copy()
                reset.clear()
                edit.clear()
                play.clear()
                editing = True
                was_inside = begin_edit()
            elif play.is_set():
                play.clear()
                editing = False
                with handle.lock():
                    handle.perturb.select = 0
                    handle.perturb.active = 0
                    handle.user_scn.ngeom = 0
                show("Running transfer")
                overlay.reset_detection()
                print(json.dumps({"play_source_xy":placed_xy[0].round(5).tolist(),
                                  "play_target_xy":placed_xy[1].round(5).tolist()}),flush=True)
                try:
                    result = run(env,handle,speed,renderer,source_xy=placed_xy[0],target_xy=placed_xy[1])
                    print(json.dumps(result), flush=True)
                    show("Transfer complete", "P  Replay     E  Edit placement     R  Restore default     V  Switch view")
                    env.report("往返搬运完成","按 P 重播或按 E 继续编辑")
                except InterruptedError:
                    break
                except RuntimeError as error:
                    print(f"FIXTURE_PLAY_FAILED: {error}", flush=True)
                    editing = True
                    was_inside = begin_edit("Transfer stopped. Try placing the fixture nearer the starting position.")
                    env.report("本轮搬运停止","检查识别与摆放位置后重试")
                play.clear()
            overlay.refresh()
            sleep(1 / 60)


def main():
    # --rebuild 重建 MJCF，--view 打开拖动界面。省略 --view 则直接跑默认往返，可用 --json 保存结果。
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true")
    parser.add_argument("--view",action="store_true")
    parser.add_argument("--speed",type=float,default=1.6)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    model=make_fixture() if args.rebuild or not SCENE.is_file() else mujoco.MjModel.from_xml_path(str(SCENE))
    # 旧版缓存的后桌底座是静态刚体，没有支持拖动的 mocap 编号，需要重新生成场景。
    if (model.body("fixture_base_1").mocapid[0] < 0 or
            mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,BASE_STATE[0])<0):
        model=make_fixture()
    env=FixtureTransfer(model)
    if args.speed<=0:
        parser.error("--speed must be positive")
    if not args.view:
        result=run(env,evaluate=args.json is not None)
        print(json.dumps(result),flush=True)
        if args.json:
            args.json.write_text(json.dumps(result,indent=2)+"\n")
        return
    run_viewer(env, args.speed)


if __name__=="__main__":
    main()
