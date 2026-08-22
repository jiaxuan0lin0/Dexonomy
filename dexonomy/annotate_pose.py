"""Launch the MuJoCo viewer with a precise actuator pose editor."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mujoco
import mujoco.viewer

from dexonomy.pose_editor import (
    ActuatorController,
    ActuatorInfo,
    format_pose,
    format_qpos_yaml,
)


POLL_INTERVAL_MS = 20
MAX_CATCH_UP_SECONDS = 0.05
MAX_STEPS_PER_TICK = 100


@dataclass
class _ControlRow:
    actuator: ActuatorInfo
    entry_var: Any
    slider_var: Any
    entry: Any
    slider: Any


class PoseEditorWindow:
    """Tk control window kept in sync with a passive MuJoCo viewer."""

    def __init__(
        self,
        root: Any,
        controller: ActuatorController,
        viewer: Any,
        run_physics: bool = True,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.controller = controller
        self.viewer = viewer
        self.tk = tk
        self.ttk = ttk
        self.rows: list[_ControlRow] = []
        self._updating_widgets = False
        self._closed = False
        self._last_tick = time.perf_counter()
        self._simulation_accumulator = 0.0

        self.run_physics_var = tk.BooleanVar(value=run_physics)
        self.status_var = tk.StringVar(
            value="Ready. ctrl is the target; copied qpos is the simulated pose."
        )
        self.qpos_status_var = tk.StringVar(value="")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(POLL_INTERVAL_MS, self._tick)

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        self.root.title("Dexonomy actuator pose editor")
        self.root.geometry("940x720")
        self.root.minsize(700, 420)

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            outer,
            text=(
                "Drag a slider for coarse adjustment, or enter a value and press "
                "Enter for precision. Values outside ctrlrange are clamped."
            ),
            wraplength=900,
        ).pack(fill=tk.X, pady=(0, 8))

        toolbar = ttk.Frame(outer)
        toolbar.pack(fill=tk.X, pady=(0, 8))
        ttk.Checkbutton(
            toolbar,
            text="Run physics (ctrl drives qpos)",
            variable=self.run_physics_var,
            command=self._physics_mode_changed,
        ).pack(side=tk.LEFT)
        ttk.Button(
            toolbar, text="Print ctrl + qpos", command=self._print_pose
        ).pack(side=tk.RIGHT)
        ttk.Button(
            toolbar, text="Copy qpos YAML", command=self._copy_qpos
        ).pack(side=tk.RIGHT, padx=(0, 8))

        table = ttk.Frame(outer)
        table.pack(fill=tk.BOTH, expand=True)
        canvas = tk.Canvas(table, highlightthickness=0)
        scrollbar = ttk.Scrollbar(table, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        rows_frame = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        rows_frame.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window_id, width=event.width),
        )
        canvas.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(int(-event.delta / 120), "units"),
        )

        ttk.Label(rows_frame, text="Actuator").grid(
            row=0, column=0, sticky=tk.W, padx=(4, 12), pady=(0, 4)
        )
        ttk.Label(rows_frame, text="Numeric input").grid(
            row=0, column=1, sticky=tk.W, padx=(0, 12), pady=(0, 4)
        )
        ttk.Label(rows_frame, text="Slider (ctrlrange)").grid(
            row=0, column=2, sticky=tk.W, pady=(0, 4)
        )
        rows_frame.columnconfigure(2, weight=1)

        ctrl, _ = self.controller.snapshot()
        for row_index, actuator in enumerate(self.controller.actuators, start=1):
            ttk.Label(rows_frame, text=actuator.name).grid(
                row=row_index,
                column=0,
                sticky=tk.W,
                padx=(4, 12),
                pady=2,
            )

            entry_var = tk.StringVar(value=f"{ctrl[actuator.index]:.4f}")
            entry = ttk.Entry(rows_frame, textvariable=entry_var, width=13)
            entry.grid(row=row_index, column=1, sticky=tk.EW, padx=(0, 12), pady=2)
            entry.bind(
                "<Return>",
                lambda _event, index=actuator.index: self._commit_entry(index),
            )
            entry.bind(
                "<KP_Enter>",
                lambda _event, index=actuator.index: self._commit_entry(index),
            )
            entry.bind(
                "<FocusOut>",
                lambda _event, index=actuator.index: self._commit_entry(index),
            )

            slider_var = tk.DoubleVar(value=float(ctrl[actuator.index]))
            if actuator.limited:
                assert actuator.minimum is not None and actuator.maximum is not None
                slider = ttk.Scale(
                    rows_frame,
                    from_=actuator.minimum,
                    to=actuator.maximum,
                    variable=slider_var,
                    command=lambda value, index=actuator.index: self._slider_changed(
                        index, value
                    ),
                )
                slider.grid(
                    row=row_index, column=2, sticky=tk.EW, padx=(0, 4), pady=2
                )
            else:
                # MuJoCo provides no principled finite slider range here. Keep
                # exact numeric control enabled instead of inventing a range.
                slider = ttk.Label(rows_frame, text="unlimited: numeric input only")
                slider.grid(row=row_index, column=2, sticky=tk.W, pady=2)

            self.rows.append(
                _ControlRow(
                    actuator=actuator,
                    entry_var=entry_var,
                    slider_var=slider_var,
                    entry=entry,
                    slider=slider,
                )
            )

        ttk.Separator(outer).pack(fill=tk.X, pady=(8, 6))
        ttk.Label(outer, textvariable=self.status_var).pack(fill=tk.X)
        ttk.Label(outer, textvariable=self.qpos_status_var).pack(fill=tk.X)

    def _slider_changed(self, index: int, raw_value: str) -> None:
        if self._updating_widgets:
            return
        update = self.controller.set_control(index, float(raw_value))
        row = self.rows[index]
        self._updating_widgets = True
        try:
            row.entry_var.set(f"{update.applied:.4f}")
            row.slider_var.set(update.applied)
        finally:
            self._updating_widgets = False
        self.status_var.set(f"{row.actuator.name} = {update.applied:.4f}")

    def _commit_entry(self, index: int) -> None:
        row = self.rows[index]
        try:
            update = self.controller.set_control_from_text(
                index, row.entry_var.get()
            )
        except ValueError as exc:
            current_ctrl, _ = self.controller.snapshot()
            self._set_row_value(row, float(current_ctrl[index]), update_entry=True)
            self.status_var.set(str(exc))
            self.root.bell()
            return

        self._set_row_value(row, update.applied, update_entry=True)
        if update.clamped:
            self.status_var.set(
                f"{row.actuator.name}: {update.requested:g} was outside ctrlrange; "
                f"clamped to {update.applied:g}."
            )
        else:
            self.status_var.set(f"{row.actuator.name} = {update.applied:.4f}")

    def _set_row_value(
        self, row: _ControlRow, value: float, update_entry: bool
    ) -> None:
        self._updating_widgets = True
        try:
            row.slider_var.set(value)
            if update_entry:
                row.entry_var.set(f"{value:.4f}")
        finally:
            self._updating_widgets = False

    def _refresh_from_data(self) -> None:
        ctrl, qpos = self.controller.snapshot()
        focused_widget = self.root.focus_get()
        for row in self.rows:
            value = float(ctrl[row.actuator.index])
            update_entry = focused_widget is not row.entry
            self._set_row_value(row, value, update_entry=update_entry)
        self.qpos_status_var.set(
            f"Simulation time: {self.controller.data.time:.3f} s  |  "
            f"ctrl: {len(ctrl)}  qpos: {len(qpos)}"
        )

    def _physics_mode_changed(self) -> None:
        self._simulation_accumulator = 0.0
        if self.run_physics_var.get():
            self.status_var.set("Physics running: qpos follows the ctrl targets.")
        else:
            self.status_var.set(
                "Physics paused: ctrl still updates, while qpos stays at its "
                "actual pose."
            )

    def _tick(self) -> None:
        if self._closed:
            return
        if not self.viewer.is_running():
            self._closed = True
            self.root.destroy()
            return

        now = time.perf_counter()
        elapsed = min(now - self._last_tick, MAX_CATCH_UP_SECONDS)
        self._last_tick = now

        # Pull native Joint/Control panel edits into model/data before stepping.
        self.controller.sync_viewer()
        if self.run_physics_var.get():
            timestep = float(self.controller.model.opt.timestep)
            self._simulation_accumulator += elapsed
            steps = min(
                int(self._simulation_accumulator / timestep), MAX_STEPS_PER_TICK
            )
            if steps:
                self.controller.advance(steps)
                self._simulation_accumulator -= steps * timestep
        else:
            self.controller.advance(0)

        # Push the new state back to the renderer and native sliders.
        self.controller.sync_viewer()
        self._refresh_from_data()
        self.root.after(POLL_INTERVAL_MS, self._tick)

    def _print_pose(self) -> None:
        ctrl, qpos = self.controller.snapshot()
        output = format_pose(ctrl, qpos)
        print(output, flush=True)
        self.status_var.set("Printed current ctrl and actual qpos to the terminal.")

    def _copy_qpos(self) -> None:
        _, qpos = self.controller.snapshot()
        output = format_qpos_yaml(qpos)
        self.root.clipboard_clear()
        self.root.clipboard_append(output)
        self.root.update_idletasks()
        self.status_var.set("Copied actual qpos as a YAML field.")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.viewer.close()
        self.root.destroy()


def _default_model_path() -> Path:
    return Path(__file__).resolve().parents[1] / "assets/hand/sharpa/right.xml"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Open a MuJoCo model with linked actuator sliders and numeric inputs."
        )
    )
    parser.add_argument(
        "model",
        nargs="?",
        type=Path,
        default=_default_model_path(),
        help="MJCF model path (default: assets/hand/sharpa/right.xml)",
    )
    parser.add_argument(
        "--keyframe",
        type=int,
        help="Initialize model/data from this zero-based keyframe index",
    )
    parser.add_argument(
        "--paused",
        action="store_true",
        help="Start with physics paused (ctrl changes but qpos does not integrate)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"MuJoCo model does not exist: {model_path}")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    if model.nu == 0:
        raise ValueError(f"MuJoCo model has no actuators: {model_path}")
    data = mujoco.MjData(model)
    if args.keyframe is not None:
        if args.keyframe < 0 or args.keyframe >= model.nkey:
            raise ValueError(
                f"Keyframe {args.keyframe} is outside [0, {model.nkey - 1}]"
            )
        mujoco.mj_resetDataKeyframe(model, data, args.keyframe)
    else:
        mujoco.mj_forward(model, data)

    try:
        import tkinter as tk

        root = tk.Tk()
    except Exception as exc:
        raise RuntimeError(
            "The pose editor needs Tk and a graphical display. "
            "Run it from a desktop session."
        ) from exc

    root.withdraw()
    viewer = None
    try:
        viewer = mujoco.viewer.launch_passive(
            model,
            data,
            show_left_ui=False,
            show_right_ui=True,
        )
        controller = ActuatorController(
            model,
            data,
            lock_factory=viewer.lock,
            sync_callback=viewer.sync,
        )
        PoseEditorWindow(root, controller, viewer, run_physics=not args.paused)
        root.deiconify()
        root.mainloop()
    finally:
        if viewer is not None:
            viewer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
