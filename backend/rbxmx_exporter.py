"""Export retargeted animation data to Roblox .rbxmx KeyframeSequence XML."""

from __future__ import annotations

import html
from scipy.spatial.transform import Rotation


R15_TREE = {
    "HumanoidRootPart": {
        "LowerTorso": {
            "UpperTorso": {
                "Head": {},
                "LeftUpperArm": {"LeftLowerArm": {"LeftHand": {}}},
                "RightUpperArm": {"RightLowerArm": {"RightHand": {}}},
            },
            "LeftUpperLeg": {"LeftLowerLeg": {"LeftFoot": {}}},
            "RightUpperLeg": {"RightLowerLeg": {"RightFoot": {}}},
        }
    }
}

R6_TREE = {
    "HumanoidRootPart": {
        "Torso": {
            "Head": {},
            "Left Arm": {},
            "Right Arm": {},
            "Left Leg": {},
            "Right Leg": {},
        }
    }
}


def _cframe_xml(pos: list[float], quat: list[float]) -> str:
    """Format position [x, y, z] and quaternion [x, y, z, w] as Roblox CoordinateFrame XML."""
    r = Rotation.from_quat(quat).as_matrix()
    return (
        "<CoordinateFrame name=\"CFrame\">"
        f"<X>{pos[0]:.5f}</X><Y>{pos[1]:.5f}</Y><Z>{pos[2]:.5f}</Z>"
        f"<R00>{r[0, 0]:.5f}</R00><R01>{r[0, 1]:.5f}</R01><R02>{r[0, 2]:.5f}</R02>"
        f"<R10>{r[1, 0]:.5f}</R10><R11>{r[1, 1]:.5f}</R11><R12>{r[1, 2]:.5f}</R12>"
        f"<R20>{r[2, 0]:.5f}</R20><R21>{r[2, 1]:.5f}</R21><R22>{r[2, 2]:.5f}</R22>"
        "</CoordinateFrame>"
    )


def export_rbxmx(anim_data: dict, name: str = "GeneratedAnimation", loop: bool = True) -> str:
    """Serialize retargeted animation dictionary into a Roblox .rbxmx KeyframeSequence."""
    rig_type = anim_data.get("rig_type", "R15")
    tree = R15_TREE if rig_type == "R15" else R6_TREE
    safe_name = html.escape(name or "GeneratedAnimation")

    ref_counter = 1

    def next_ref() -> str:
        nonlocal ref_counter
        r = f"RBX{ref_counter}"
        ref_counter += 1
        return r

    def build_pose_xml(node_name: str, children: dict, poses_map: dict, indent: str) -> str:
        pose = poses_map.get(node_name, {"pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]})
        cframe = _cframe_xml(pose["pos"], pose["quat"])
        lines = [
            f'{indent}<Item class="Pose" referent="{next_ref()}">',
            f"{indent}  <Properties>",
            f"{indent}    {cframe}",
            f'{indent}    <token name="EasingDirection">1</token>',
            f'{indent}    <token name="EasingStyle">0</token>',
            f'{indent}    <string name="Name">{html.escape(node_name)}</string>',
            f'{indent}    <float name="Weight">1</float>',
            f"{indent}  </Properties>",
        ]
        for child_name, grand_children in children.items():
            lines.append(build_pose_xml(child_name, grand_children, poses_map, indent + "  "))
        lines.append(f"{indent}</Item>")
        return "\n".join(lines)

    out = [
        '<roblox xmlns:xmime="http://www.w3.org/2005/05/xmlmime" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:noNamespaceSchemaLocation="http://www.roblox.com/roblox.xsd" version="4">',
        "  <External>null</External>",
        "  <External>nil</External>",
        f'  <Item class="KeyframeSequence" referent="{next_ref()}">',
        "    <Properties>",
        f'      <bool name="Loop">{"true" if loop else "false"}</bool>',
        f'      <string name="Name">{safe_name}</string>',
        '      <token name="Priority">2</token>',
        "    </Properties>",
    ]

    for frame in anim_data.get("frames", []):
        t = float(frame["time"])
        poses_map = frame["poses"]
        out.append(f'    <Item class="Keyframe" referent="{next_ref()}">')
        out.append("      <Properties>")
        out.append('        <string name="Name">Keyframe</string>')
        out.append(f'        <float name="Time">{t:.4f}</float>')
        out.append("      </Properties>")
        for root_name, children in tree.items():
            out.append(build_pose_xml(root_name, children, poses_map, "      "))
        out.append("    </Item>")

    out.append("  </Item>")
    out.append("</roblox>")
    return "\n".join(out)
