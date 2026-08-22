"""Visualize one hand pose or render a Shadow/Sharpa comparison sheet."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from ruamel.yaml import YAML


SCRIPT_PATH = Path(__file__).resolve()
DEXONOMY_ROOT = SCRIPT_PATH.parents[4]
DEFAULT_VIEWS = (
    (0.0, -20.0),
    (45.0, -20.0),
    (90.0, -20.0),
    (135.0, -20.0),
    (180.0, -20.0),
    (225.0, -20.0),
    (270.0, -20.0),
    (315.0, -20.0),
    (90.0, -65.0),
    (90.0, 35.0),
)
VIEW_COLUMNS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open one pose in MuJoCo or save a multi-view comparison PNG."
    )
    parser.add_argument("--xml", required=True, type=Path, help="Target hand MJCF")
    parser.add_argument("--yaml", required=True, type=Path, help="Target pose YAML")
    parser.add_argument("--reference-xml", type=Path, help="Reference hand MJCF")
    parser.add_argument("--reference-yaml", type=Path, help="Reference pose YAML")
    parser.add_argument(
        "--output",
        type=Path,
        help="Save a PNG instead of opening the interactive viewer",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """Accept paths relative to either the current directory or Dexonomy root."""
    candidates = [path.expanduser()]
    if not path.is_absolute():
        candidates.extend((Path.cwd() / path, DEXONOMY_ROOT / path))
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    tried = "\n  ".join(str(p.resolve()) for p in candidates)
    raise FileNotFoundError(f"Could not find {path}. Tried:\n  {tried}")


def load_pose(xml_path: Path, yaml_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(resolve_path(xml_path)))
    yaml = YAML(typ="safe")
    with resolve_path(yaml_path).open("r", encoding="utf-8") as stream:
        annotation = yaml.load(stream)
    if not isinstance(annotation, dict) or "qpos" not in annotation:
        raise ValueError(f"{yaml_path} must contain a qpos list")

    qpos = np.asarray(annotation["qpos"], dtype=float)
    if qpos.shape != (model.nq,):
        raise ValueError(
            f"{yaml_path} contains {qpos.size} qpos values, but {xml_path} needs "
            f"{model.nq}"
        )

    hinge_mask = model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE
    if model.njnt == model.nq and np.all(hinge_mask):
        # Source annotations are generally stored to two or three decimals, so
        # tolerate up to two milliradians of roundoff at an XML limit (for
        # example, 0.700 versus the exact 0.698132 radians).
        limit_tolerance = 2e-3
        below = qpos < model.jnt_range[:, 0] - limit_tolerance
        above = qpos > model.jnt_range[:, 1] + limit_tolerance
        if np.any(below | above):
            bad = np.flatnonzero(below | above)
            details = ", ".join(
                f"qpos[{i}]={qpos[i]:.4f} outside "
                f"[{model.jnt_range[i, 0]:.4f}, {model.jnt_range[i, 1]:.4f}]"
                for i in bad
            )
            raise ValueError(f"Pose violates joint limits: {details}")

    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return model, data


def render_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    azimuth: float,
    elevation: float,
    width: int = 420,
    height: int = 420,
) -> np.ndarray:
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = model.stat.center
    camera.distance = model.stat.extent * 1.32
    camera.azimuth = azimuth
    camera.elevation = elevation
    renderer.update_scene(data, camera=camera)
    image = renderer.render().copy()
    renderer.close()
    return image


def brighten_model(model: mujoco.MjModel) -> None:
    """Keep the dark Shadow materials readable on a black render background."""
    model.geom_rgba[:, :3] = 0.35 + 0.65 * model.geom_rgba[:, :3]
    model.geom_rgba[:, 3] = 1.0


def save_comparison(
    poses: list[tuple[str, mujoco.MjModel, mujoco.MjData, float]], output: Path
) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Saving comparison images requires Pillow") from exc

    width = height = 340
    view_rows = (len(DEFAULT_VIEWS) + VIEW_COLUMNS - 1) // VIEW_COLUMNS
    canvas = Image.new(
        "RGB",
        (width * VIEW_COLUMNS, height * view_rows * len(poses)),
        "white",
    )
    for pose_index, (label, model, data, azimuth_offset) in enumerate(poses):
        for view_index, (azimuth, elevation) in enumerate(DEFAULT_VIEWS):
            image = Image.fromarray(
                render_pose(
                    model,
                    data,
                    azimuth + azimuth_offset,
                    elevation,
                    width,
                    height,
                )
            )
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width - 1, 28), fill="white")
            draw.text(
                (8, 7),
                f"{label} | az={azimuth:g}, el={elevation:g}",
                fill="black",
            )
            column = view_index % VIEW_COLUMNS
            row = pose_index * view_rows + view_index // VIEW_COLUMNS
            canvas.paste(image, (column * width, row * height))

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"Saved comparison to {output}")


def main() -> None:
    args = parse_args()
    has_reference = args.reference_xml is not None or args.reference_yaml is not None
    if has_reference and not (args.reference_xml and args.reference_yaml):
        raise ValueError("--reference-xml and --reference-yaml must be used together")

    target_model, target_data = load_pose(args.xml, args.yaml)
    if args.output:
        poses: list[tuple[str, mujoco.MjModel, mujoco.MjData, float]] = []
        if has_reference:
            reference_model, reference_data = load_pose(
                args.reference_xml, args.reference_yaml
            )
            brighten_model(reference_model)
            # Shadow's palm frame is rotated by 90 degrees around the shared
            # vertical axis relative to Sharpa.  Offset its camera so every
            # column compares the same anatomical view.
            poses.append(
                ("Shadow reference", reference_model, reference_data, -90.0)
            )
        poses.append(("Sharpa target", target_model, target_data, 0.0))
        save_comparison(poses, args.output)
        return

    if has_reference:
        raise ValueError("Reference comparison requires --output")
    with mujoco.viewer.launch_passive(target_model, target_data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
