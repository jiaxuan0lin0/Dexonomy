"""Interactively browse OBJ files exported by ``dexrun op=v3d``.

Examples
--------
Browse every grasp below a directory::

    python dexonomy/visualize_obj.py output/first_try_admm_sharpa/vis_3d/grasp

Open one exported hand/object pair::

    python dexonomy/visualize_obj.py path/to/3_22_grasp_hand.obj

In directory mode, press Enter or Space in the viewer for the next grasp,
P or Backspace for the previous grasp, and Q or Escape to quit.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import trimesh


SCRIPT_PATH = Path(__file__).resolve()
DEXONOMY_ROOT = SCRIPT_PATH.parents[1]

ROLE_SUFFIXES = {
    "skeleton": "_hand_skt.obj",
    "hand": "_hand.obj",
    "object": "_obj.obj",
}

ROLE_COLORS = {
    "hand": (90, 165, 255, 255),
    "object": (230, 180, 80, 255),
    "skeleton": (255, 75, 75, 255),
    "other": (190, 190, 190, 255),
}


@dataclass(frozen=True)
class ObjGroup:
    """Files that make up one exported grasp visualization."""

    key: Path
    hand: Path | None = None
    object: Path | None = None
    skeleton: Path | None = None
    other: Path | None = None

    def geometries(self) -> Iterable[tuple[str, Path]]:
        for role, path in (
            ("object", self.object),
            ("hand", self.hand),
            ("skeleton", self.skeleton),
            ("other", self.other),
        ):
            if path is not None:
                yield role, path

    @property
    def label(self) -> str:
        return str(self.key)


def _natural_key(value: Path | str) -> list[tuple[int, int | str]]:
    """Sort paths naturally so 2_* appears before 10_*."""

    parts = re.split(r"(\d+)", str(value).casefold())
    return [
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
    ]


def resolve_input_path(raw_path: Path) -> Path:
    """Resolve an absolute path or one relative to cwd/the repository root."""

    expanded = raw_path.expanduser()
    candidates = [expanded]
    if not expanded.is_absolute():
        candidates.extend((Path.cwd() / expanded, DEXONOMY_ROOT / expanded))

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    tried = "\n  ".join(str(candidate.resolve()) for candidate in candidates)
    raise FileNotFoundError(f"Could not find {raw_path}. Tried:\n  {tried}")


def _split_role(path: Path) -> tuple[Path, str | None]:
    """Return the shared sample key and the file's role."""

    lower_name = path.name.casefold()
    # Check the longer skeleton suffix before the hand suffix.
    for role in ("skeleton", "hand", "object"):
        suffix = ROLE_SUFFIXES[role]
        if lower_name.endswith(suffix):
            base_name = path.name[: -len(suffix)]
            return path.parent / base_name, role
    return path, None


def _group_from_members(
    key: Path, members: dict[str, Path], other: Path | None = None
) -> ObjGroup:
    return ObjGroup(
        key=key,
        hand=members.get("hand"),
        object=members.get("object"),
        skeleton=members.get("skeleton"),
        other=other,
    )


def group_for_file(path: Path) -> ObjGroup:
    """Build a group for one OBJ, automatically finding its paired files."""

    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.casefold() != ".obj":
        raise ValueError(f"Expected an OBJ file, got: {path}")

    key, role = _split_role(path)
    if role is None:
        return ObjGroup(key=path.with_suffix(""), other=path)

    members: dict[str, Path] = {}
    for candidate_role, suffix in ROLE_SUFFIXES.items():
        candidate = key.parent / f"{key.name}{suffix}"
        if candidate.is_file():
            members[candidate_role] = candidate.resolve()
    return _group_from_members(key.resolve(), members)


def discover_obj_groups(directory: Path) -> list[ObjGroup]:
    """Recursively discover and pair all OBJ files below ``directory``."""

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    paired: dict[Path, dict[str, Path]] = {}
    standalone: list[Path] = []
    obj_paths = (
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.casefold() == ".obj"
    )

    for path in obj_paths:
        resolved = path.resolve()
        key, role = _split_role(resolved)
        if role is None:
            standalone.append(resolved)
            continue
        paired.setdefault(key, {})[role] = resolved

    groups = [_group_from_members(key, members) for key, members in paired.items()]
    groups.extend(
        ObjGroup(key=path.with_suffix(""), other=path) for path in standalone
    )
    groups.sort(key=lambda group: _natural_key(group.key.relative_to(directory)))
    return groups


def build_scene(group: ObjGroup, show_axis: bool = True) -> trimesh.Scene:
    """Load one OBJ group and assign distinct hand/object colors."""

    scene = trimesh.Scene()
    for index, (role, path) in enumerate(group.geometries()):
        try:
            mesh = trimesh.load(path, force="mesh", process=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path}: {exc}") from exc
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            raise ValueError(f"No mesh geometry found in {path}")

        mesh.visual.face_colors = ROLE_COLORS[role]
        scene.add_geometry(
            mesh,
            geom_name=f"{role}_{index}",
            node_name=f"{role}_{index}",
        )

    if not scene.geometry:
        raise ValueError(f"No geometry found for {group.label}")

    if show_axis:
        axis_length = max(float(scene.scale) * 0.25, 0.02)
        axis = trimesh.creation.axis(
            axis_length=axis_length,
            axis_radius=axis_length / 80.0,
            origin_size=axis_length / 20.0,
        )
        scene.add_geometry(axis, geom_name="world_axis", node_name="world_axis")
    return scene


def show_group(
    group: ObjGroup,
    index: int,
    total: int,
    resolution: tuple[int, int],
    show_axis: bool,
) -> str:
    """Show one group and return ``next``, ``previous``, or ``quit``."""

    # Importing pyglet creates an OpenGL context, so keep it out of --list mode.
    try:
        import pyglet
        from pyglet.window import key
        from trimesh.viewer.windowed import SceneViewer
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize the graphical viewer. Run this command from "
            "a desktop session with DISPLAY available."
        ) from exc

    class NavigationViewer(SceneViewer):
        def __init__(self, *args, **kwargs):
            self.navigation_action = "quit"
            super().__init__(*args, **kwargs)

        def on_key_press(self, symbol, modifiers):
            next_keys = {
                key.SPACE,
                getattr(key, "ENTER", -1),
                getattr(key, "RETURN", -2),
                getattr(key, "NUM_ENTER", -3),
            }
            previous_keys = {key.P, key.BACKSPACE}
            quit_keys = {key.Q, key.ESCAPE}

            if symbol in next_keys:
                self.navigation_action = "next"
                self.on_close()
                return
            if symbol in previous_keys:
                self.navigation_action = "previous"
                self.on_close()
                return
            if symbol in quit_keys:
                self.navigation_action = "quit"
                self.on_close()
                return
            super().on_key_press(symbol, modifiers)

    scene = build_scene(group, show_axis=show_axis)
    caption = (
        f"Dexonomy OBJ [{index + 1}/{total}] - Enter: next | P: previous | "
        f"Q: quit - {group.key.name}"
    )
    viewer = NavigationViewer(
        scene,
        resolution=resolution,
        caption=caption,
        background=(28, 30, 35, 255),
    )
    # Keep pyglet referenced until its event loop has returned.
    _ = pyglet
    return viewer.navigation_action


def print_groups(groups: Sequence[ObjGroup], root: Path) -> None:
    """Print discovered groups without opening an OpenGL window."""

    for index, group in enumerate(groups, start=1):
        try:
            label = group.key.relative_to(root)
        except ValueError:
            label = group.key
        roles = ", ".join(role for role, _ in group.geometries())
        print(f"{index:4d}: {label} [{roles}]")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize one OBJ or recursively browse hand/object OBJ pairs "
            "exported by `dexrun op=v3d`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Viewer controls:\n"
            "  Enter/Space  next grasp\n"
            "  P/Backspace  previous grasp\n"
            "  Q/Escape     quit\n"
            "  Mouse        rotate/pan/zoom\n"
            "  A/G/W/Z      axis/grid/wireframe/reset view"
        ),
    )
    parser.add_argument(
        "path",
        type=Path,
        help="An OBJ file or a directory containing OBJ files",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        metavar="N",
        help="Start at the Nth discovered grasp (1-based; default: 1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Browse at most N groups after --start",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1000, 800),
        metavar=("WIDTH", "HEIGHT"),
        help="Viewer window size (default: 1000 800)",
    )
    parser.add_argument(
        "--no-axis",
        action="store_true",
        help="Do not add a world-coordinate axis",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered OBJ groups without opening the viewer",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        input_path = resolve_input_path(args.path)
        is_directory = input_path.is_dir()
        groups = (
            discover_obj_groups(input_path)
            if is_directory
            else [group_for_file(input_path)]
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not groups:
        print(f"error: no OBJ files found below {input_path}", file=sys.stderr)
        return 2
    if args.start < 1 or args.start > len(groups):
        print(
            f"error: --start must be between 1 and {len(groups)}, got {args.start}",
            file=sys.stderr,
        )
        return 2
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be positive", file=sys.stderr)
        return 2

    groups = groups[args.start - 1 :]
    if args.limit is not None:
        groups = groups[: args.limit]

    if args.list:
        print_groups(groups, input_path if is_directory else input_path.parent)
        print(f"Found {len(groups)} OBJ group(s).")
        return 0

    print(f"Found {len(groups)} OBJ group(s).")
    print("Viewer: Enter/Space=next, P/Backspace=previous, Q/Escape=quit")

    current = 0
    while 0 <= current < len(groups):
        group = groups[current]
        print(f"[{current + 1}/{len(groups)}] {group.label}", flush=True)
        try:
            action = show_group(
                group,
                index=current,
                total=len(groups),
                resolution=tuple(args.resolution),
                show_axis=not args.no_axis,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        if action == "next":
            current += 1
        elif action == "previous":
            current = max(0, current - 1)
        else:
            break

    if current >= len(groups):
        print("Reached the end of the OBJ groups.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
