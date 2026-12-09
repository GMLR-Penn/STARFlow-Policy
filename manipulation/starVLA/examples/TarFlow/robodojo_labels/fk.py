"""Tool-point positions of RoboDojo's two ARX X5 arms from joint angles: the chain joint1..joint6 of the benchmark's
Assets/Robots/x5/X5A.urdf in numpy. X5(urdf).tool(q6) -> (xyz in m of the finger-pad centre in the arm's base frame,
link6 rotation): link6 + (0.155, 0, 0). The base frame's axes are the robot frame's (+x forward, +y left, +z up)."""
import xml.etree.ElementTree as ET

import numpy as np

TOOL = np.array([0.155, 0.0, 0.0])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def axis_rot(axis, q):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


class X5:
    def __init__(self, urdf: str):
        joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
        self.chain = []
        for i in range(1, 7):
            j = joints[f"joint{i}"]
            o = j.find("origin")
            self.chain.append((np.array(o.get("xyz").split(), float), rpy(*map(float, o.get("rpy").split())),
                               np.array(j.find("axis").get("xyz").split(), float)))

    def tool(self, q6):
        p, R = np.zeros(3), np.eye(3)
        for (xyz, R0, axis), q in zip(self.chain, q6):
            p = p + R @ xyz
            R = R @ R0 @ axis_rot(axis, q)
        return p + R @ TOOL, R

    def track(self, q):
        """q (T, 6) joint angles -> tool-point positions (T, 3)."""
        return np.array([self.tool(x)[0] for x in q])
