"""Strict evaluation commits and scalable evolved-template references.

The production epoch runner uses these commits as the durable bridge after the
unchanged evaluator: one compact bitmap record covers a whole grasp result
bundle, and an eligible manifest feeds the catalog directly instead of
rematerializing per-grasp ingress files.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath

import numpy as np

from dexonomy.util.grasp_result_bundle import (
    GraspResultBundleReader,
    GraspResultRef,
)
from dexonomy.util.packed_dataset import PackedDatasetManifest, PackedInputError


EVAL_COMMIT_SCHEMA_VERSION = 1
EVAL_COMMIT_KIND = "dexonomy_grasp_eval_commit"
ELIGIBLE_MANIFEST_SCHEMA_VERSION = 1
ELIGIBLE_MANIFEST_KIND = "dexonomy_eligible_template_bundle_manifest"
FaultInjector = Callable[[str, dict[str, object]], None]


class EvalResultError(RuntimeError):
    """Evaluation state is incomplete, corrupt, mismatched, or conflicting."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EvalResultError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _canonical_json(value: object, *, newline: bool = False) -> bytes:
    suffix = "\n" if newline else ""
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        + suffix
    ).encode("utf-8")


def _json_identity(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _hex_digest(value, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise EvalResultError(f"invalid {label}: {value!r}")
    return value


def _safe_relative_path(value: str) -> str:
    if not isinstance(value, str):
        raise EvalResultError(f"relative path must be text: {value!r}")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise EvalResultError(f"unsafe relative path: {value!r}")
    if path.as_posix() != value or value.startswith("/"):
        raise EvalResultError(f"non-canonical relative path: {value!r}")
    return value


def _bitmap(flags: list[bool]) -> bytes:
    payload = bytearray((len(flags) + 7) // 8)
    for index, flag in enumerate(flags):
        if flag:
            payload[index // 8] |= 1 << (index % 8)
    return bytes(payload)


def _bitmap_text(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def _decode_bitmap(value, count: int, label: str) -> bytes:
    if not isinstance(value, str):
        raise EvalResultError(f"{label} bitmap must be base64 text")
    try:
        payload = base64.b64decode(value, validate=True)
    except (TypeError, ValueError) as exc:
        raise EvalResultError(f"cannot decode {label} bitmap") from exc
    if len(payload) != (count + 7) // 8:
        raise EvalResultError(f"{label} bitmap size mismatch")
    if count % 8 and payload and payload[-1] >> (count % 8):
        raise EvalResultError(f"{label} bitmap has nonzero padding bits")
    return payload


def _bit(payload: bytes, index: int) -> bool:
    return bool(payload[index // 8] & (1 << (index % 8)))


def _popcount(payload: bytes) -> int:
    return sum(byte.bit_count() for byte in payload)


def _inject(
    injector: FaultInjector | None,
    point: str,
    context: dict[str, object],
) -> None:
    if injector is not None:
        injector(point, dict(context))


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_no_replace(temporary: Path, output: Path) -> None:
    try:
        os.link(temporary, output)
    except FileExistsError as exc:
        raise EvalResultError(f"refusing to overwrite: {output}") from exc
    temporary.unlink()
    _fsync_directory(output.parent)


def _atomic_json_commit(
    value: dict,
    output: Path,
    *,
    fault_prefix: str,
    fault_injector: FaultInjector | None,
    context: dict[str, object],
) -> None:
    output = output.expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise EvalResultError(f"refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_canonical_json(value, newline=True))
            _inject(fault_injector, f"{fault_prefix}_after_write", context)
            stream.flush()
            os.fsync(stream.fileno())
            _inject(fault_injector, f"{fault_prefix}_after_fsync", context)
        _publish_no_replace(temporary, output)
        _inject(fault_injector, f"{fault_prefix}_after_publish", context)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json(path: Path, label: str) -> dict:
    path = path.expanduser().resolve()
    if path.is_symlink() or not path.is_file():
        raise EvalResultError(f"{label} is not a regular file: {path}")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except EvalResultError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise EvalResultError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise EvalResultError(f"{label} root must be an object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise EvalResultError(f"cannot hash file: {path}") from exc
    return digest.hexdigest()


def _validate_eval_config_id(value: str) -> str:
    # The caller hashes all simulation/evaluation settings that affect success.
    # Requiring a digest prevents an accidental resume under changed thresholds.
    return _hex_digest(value, "evaluation config id")


def template_eligible(
    grasp_data: dict,
    *,
    template_updates_enabled: bool,
    tmpl_max_evo: int,
) -> bool:
    """Apply eval_data's original new-template condition without approximation."""
    if not isinstance(template_updates_enabled, bool):
        raise EvalResultError("template_updates_enabled must be bool")
    if not isinstance(tmpl_max_evo, int) or isinstance(tmpl_max_evo, bool):
        raise EvalResultError("tmpl_max_evo must be an integer")
    if not template_updates_enabled:
        return False
    if "n_evo" not in grasp_data:
        raise EvalResultError("successful grasp has no n_evo for template eligibility")
    try:
        # Existing eval_data uses this comparison directly in an ``if``.  bool()
        # therefore intentionally preserves its scalar/one-element-array rules.
        return bool(grasp_data["n_evo"] <= tmpl_max_evo)
    except (TypeError, ValueError) as exc:
        raise EvalResultError("n_evo cannot be compared to tmpl_max_evo") from exc


class EvalCommitBuilder:
    """Collect exactly one evaluation outcome per successful grasp output."""

    def __init__(
        self,
        result_bundle: Path,
        output: Path,
        *,
        eval_config_id: str,
        template_updates_enabled: bool,
        tmpl_max_evo: int,
    ):
        self.result_bundle = result_bundle.expanduser().resolve()
        self.output = output.expanduser().resolve()
        self.eval_config_id = _validate_eval_config_id(eval_config_id)
        if not isinstance(template_updates_enabled, bool):
            raise EvalResultError("template_updates_enabled must be bool")
        if not isinstance(tmpl_max_evo, int) or isinstance(tmpl_max_evo, bool):
            raise EvalResultError("tmpl_max_evo must be an integer")
        self.template_updates_enabled = template_updates_enabled
        self.tmpl_max_evo = tmpl_max_evo
        with GraspResultBundleReader(self.result_bundle) as reader:
            # A commit is allowed to bind only to a fully verified immutable result.
            reader.verify(decode=False)
            self.result_bundle_id = reader.index["result_bundle_id"]
            self.result_payload_sha256 = reader.index["payload_sha256"]
            self.refs = reader.refs()
        self._path_to_index = {
            ref.logical_path: ref.output_index for ref in self.refs
        }
        if len(self._path_to_index) != len(self.refs):
            raise EvalResultError("result bundle contains duplicate logical paths")
        self._outcomes: list[tuple[bool, bool] | None] = [None] * len(self.refs)
        self._errors: dict[int, str] = {}

    def _claim(self, logical_path: str) -> int:
        logical_path = _safe_relative_path(logical_path)
        try:
            index = self._path_to_index[logical_path]
        except KeyError as exc:
            raise EvalResultError(
                f"evaluation path is not in result bundle: {logical_path}"
            ) from exc
        if self._outcomes[index] is not None or index in self._errors:
            raise EvalResultError(f"duplicate evaluation outcome: {logical_path}")
        return index

    def add_outcome(self, logical_path: str, *, success: bool, eligible: bool) -> None:
        index = self._claim(logical_path)
        if not isinstance(success, (bool, np.bool_)):
            raise EvalResultError("evaluation success must be bool")
        if not isinstance(eligible, (bool, np.bool_)):
            raise EvalResultError("template eligibility must be bool")
        success, eligible = bool(success), bool(eligible)
        if eligible and not success:
            raise EvalResultError("an unsuccessful evaluation cannot be eligible")
        if eligible and not self.template_updates_enabled:
            raise EvalResultError("template eligibility is disabled for this commit")
        self._outcomes[index] = (success, eligible)

    def add_error(self, logical_path: str, error: BaseException | str) -> None:
        index = self._claim(logical_path)
        self._errors[index] = f"{type(error).__name__}: {error}"
        raise EvalResultError(
            f"strict evaluation error at {logical_path}: {self._errors[index]}"
        )

    def _validate_complete(self) -> None:
        if self._errors:
            raise EvalResultError("cannot commit evaluation containing errors")
        missing = [
            self.refs[index].logical_path
            for index, outcome in enumerate(self._outcomes)
            if outcome is None
        ]
        if missing:
            raise EvalResultError(
                f"cannot commit evaluation with {len(missing)} missing outcomes: "
                + ", ".join(missing[:3])
            )

    def commit(
        self,
        *,
        fault_injector: FaultInjector | None = None,
    ) -> dict[str, object]:
        self._validate_complete()
        success_flags = [outcome[0] for outcome in self._outcomes]
        failure_flags = [not success for success in success_flags]
        eligible_flags = [outcome[1] for outcome in self._outcomes]
        processed_bitmap = _bitmap([True] * len(self._outcomes))
        success_bitmap = _bitmap(success_flags)
        failure_bitmap = _bitmap(failure_flags)
        eligible_bitmap = _bitmap(eligible_flags)
        identity = {
            "schema_version": EVAL_COMMIT_SCHEMA_VERSION,
            "kind": EVAL_COMMIT_KIND,
            "result_bundle_id": self.result_bundle_id,
            "result_payload_sha256": self.result_payload_sha256,
            "result_output_count": len(self.refs),
            "eval_config_id": self.eval_config_id,
            "template_updates_enabled": self.template_updates_enabled,
            "tmpl_max_evo": self.tmpl_max_evo,
            "processed_bitmap": _bitmap_text(processed_bitmap),
            "eval_success_bitmap": _bitmap_text(success_bitmap),
            "eval_failure_bitmap": _bitmap_text(failure_bitmap),
            "eligible_bitmap": _bitmap_text(eligible_bitmap),
            "status_counts": {
                "processed": len(self.refs),
                "eval_success": sum(success_flags),
                "eval_failure": sum(failure_flags),
                "eligible": sum(eligible_flags),
                "error": 0,
            },
        }
        commit = dict(identity, eval_commit_id=_json_identity(identity))
        context = {
            "output": str(self.output),
            "result_bundle_id": self.result_bundle_id,
            "eval_commit_id": commit["eval_commit_id"],
        }
        _atomic_json_commit(
            commit,
            self.output,
            fault_prefix="eval",
            fault_injector=fault_injector,
            context=context,
        )
        return {
            "eval_commit": str(self.output),
            "eval_commit_id": commit["eval_commit_id"],
            "result_bundle_id": self.result_bundle_id,
            "result_output_count": len(self.refs),
            "eval_success_count": sum(success_flags),
            "eval_failure_count": sum(failure_flags),
            "eligible_count": sum(eligible_flags),
            "resumed": False,
        }


class EvalCommitReader:
    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        self.commit = self._validate(_read_json(self.path, "evaluation commit"))
        count = self.commit["result_output_count"]
        self.processed_bitmap = _decode_bitmap(
            self.commit["processed_bitmap"], count, "processed"
        )
        self.success_bitmap = _decode_bitmap(
            self.commit["eval_success_bitmap"], count, "eval-success"
        )
        self.failure_bitmap = _decode_bitmap(
            self.commit["eval_failure_bitmap"], count, "eval-failure"
        )
        self.eligible_bitmap = _decode_bitmap(
            self.commit["eligible_bitmap"], count, "eligible"
        )
        self._validate_bitmaps()

    @staticmethod
    def _validate(value: dict) -> dict:
        if value.get("schema_version") != EVAL_COMMIT_SCHEMA_VERSION:
            raise EvalResultError("unsupported evaluation commit schema")
        if value.get("kind") != EVAL_COMMIT_KIND:
            raise EvalResultError("not an evaluation commit")
        commit_id = _hex_digest(value.get("eval_commit_id"), "evaluation commit id")
        identity = {key: item for key, item in value.items() if key != "eval_commit_id"}
        if commit_id != _json_identity(identity):
            raise EvalResultError("evaluation commit identity mismatch")
        _hex_digest(value.get("result_bundle_id"), "result bundle id")
        _hex_digest(value.get("result_payload_sha256"), "result payload SHA256")
        _validate_eval_config_id(value.get("eval_config_id"))
        count = value.get("result_output_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise EvalResultError("invalid evaluation result output count")
        if not isinstance(value.get("template_updates_enabled"), bool):
            raise EvalResultError("invalid template update flag")
        threshold = value.get("tmpl_max_evo")
        if not isinstance(threshold, int) or isinstance(threshold, bool):
            raise EvalResultError("invalid tmpl_max_evo")
        if not isinstance(value.get("status_counts"), dict):
            raise EvalResultError("invalid evaluation status counts")
        return value

    def _validate_bitmaps(self) -> None:
        count = self.commit["result_output_count"]
        for index in range(count):
            if not _bit(self.processed_bitmap, index):
                raise EvalResultError(f"unprocessed evaluation index {index}")
            if _bit(self.success_bitmap, index) == _bit(self.failure_bitmap, index):
                raise EvalResultError(
                    f"evaluation status is missing/overlapping at index {index}"
                )
            if _bit(self.eligible_bitmap, index) and not _bit(
                self.success_bitmap, index
            ):
                raise EvalResultError(
                    f"ineligible evaluation state at output index {index}"
                )
        expected = {
            "processed": count,
            "eval_success": _popcount(self.success_bitmap),
            "eval_failure": _popcount(self.failure_bitmap),
            "eligible": _popcount(self.eligible_bitmap),
            "error": 0,
        }
        if self.commit["status_counts"] != expected:
            raise EvalResultError("evaluation status counts mismatch")
        if not self.commit["template_updates_enabled"] and expected["eligible"]:
            raise EvalResultError("disabled template commit has eligible results")

    def validate_against_result(
        self,
        result_bundle: Path,
        *,
        eval_config_id: str | None = None,
        template_updates_enabled: bool | None = None,
        tmpl_max_evo: int | None = None,
    ) -> None:
        with GraspResultBundleReader(result_bundle) as reader:
            reader.verify(decode=False)
            if reader.index["result_bundle_id"] != self.commit["result_bundle_id"]:
                raise EvalResultError("evaluation/result bundle ID mismatch")
            if (
                reader.index["payload_sha256"]
                != self.commit["result_payload_sha256"]
            ):
                raise EvalResultError("evaluation/result payload SHA256 mismatch")
            if len(reader.refs()) != self.commit["result_output_count"]:
                raise EvalResultError("evaluation/result output count mismatch")
        if eval_config_id is not None and _validate_eval_config_id(eval_config_id) != self.commit["eval_config_id"]:
            raise EvalResultError("evaluation config ID mismatch")
        if (
            template_updates_enabled is not None
            and template_updates_enabled != self.commit["template_updates_enabled"]
        ):
            raise EvalResultError("template update mode mismatch")
        if tmpl_max_evo is not None and tmpl_max_evo != self.commit["tmpl_max_evo"]:
            raise EvalResultError("tmpl_max_evo mismatch")

    def eligible_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index in range(self.commit["result_output_count"])
            if _bit(self.eligible_bitmap, index)
        )

    def eligible_refs(self, result_bundle: Path) -> tuple[GraspResultRef, ...]:
        self.validate_against_result(result_bundle)
        with GraspResultBundleReader(result_bundle) as reader:
            refs = reader.refs()
            return tuple(refs[index] for index in self.eligible_indices())

    def summary(self) -> dict[str, object]:
        counts = self.commit["status_counts"]
        return {
            "eval_commit": str(self.path),
            "eval_commit_id": self.commit["eval_commit_id"],
            "result_bundle_id": self.commit["result_bundle_id"],
            "result_output_count": self.commit["result_output_count"],
            "eval_success_count": counts["eval_success"],
            "eval_failure_count": counts["eval_failure"],
            "eligible_count": counts["eligible"],
        }


def process_result_bundle_for_eval(
    result_bundle: Path,
    eval_commit: Path,
    evaluator: Callable[[GraspResultRef, dict], bool],
    *,
    eval_config_id: str,
    template_updates_enabled: bool,
    tmpl_max_evo: int,
    resume: bool = False,
    fault_injector: FaultInjector | None = None,
) -> dict[str, object]:
    """Evaluate every successful grasp; any exception leaves no new commit."""
    result_bundle = result_bundle.expanduser().resolve()
    eval_commit = eval_commit.expanduser().resolve()
    config_id = _validate_eval_config_id(eval_config_id)
    if eval_commit.exists() or eval_commit.is_symlink():
        if not resume or eval_commit.is_symlink() or not eval_commit.is_file():
            raise EvalResultError(f"refusing to overwrite: {eval_commit}")
        reader = EvalCommitReader(eval_commit)
        reader.validate_against_result(
            result_bundle,
            eval_config_id=config_id,
            template_updates_enabled=template_updates_enabled,
            tmpl_max_evo=tmpl_max_evo,
        )
        return dict(reader.summary(), resumed=True)

    builder = EvalCommitBuilder(
        result_bundle,
        eval_commit,
        eval_config_id=config_id,
        template_updates_enabled=template_updates_enabled,
        tmpl_max_evo=tmpl_max_evo,
    )
    with GraspResultBundleReader(result_bundle) as reader:
        if reader.refs() != builder.refs:
            raise EvalResultError("result bundle changed before evaluation")
        for ref in builder.refs:
            try:
                data = reader.load_dict(ref)
                success = evaluator(ref, data)
                if not isinstance(success, (bool, np.bool_)):
                    raise EvalResultError(
                        f"evaluator returned non-bool for {ref.logical_path}"
                    )
                success = bool(success)
                eligible = success and template_eligible(
                    data,
                    template_updates_enabled=template_updates_enabled,
                    tmpl_max_evo=tmpl_max_evo,
                )
            except BaseException:
                raise
            builder.add_outcome(
                ref.logical_path,
                success=success,
                eligible=eligible,
            )
    return builder.commit(fault_injector=fault_injector)


def _relative_resource(path: Path, root: Path, label: str) -> str:
    path = path.expanduser().resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise EvalResultError(f"{label} escapes manifest storage root: {path}") from exc
    value = relative.as_posix()
    _safe_relative_path(value)
    if path.is_symlink() or not path.is_file():
        raise EvalResultError(f"{label} is not a regular file: {path}")
    return value


def _resolve_resource(root: Path, relative: str, label: str) -> Path:
    relative = _safe_relative_path(relative)
    path = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise EvalResultError(f"{label} escapes manifest root: {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise EvalResultError(f"{label} is missing/not a regular file: {path}")
    return path


def create_eligible_template_manifest(
    packed_input_manifest: Path,
    result_eval_pairs: Iterable[tuple[Path, Path]],
    output: Path,
    *,
    fault_injector: FaultInjector | None = None,
) -> dict[str, object]:
    """Publish complete bundle-level eligible refs for one dataset or shard.

    ``output.parent`` is the relocatable storage root.  The packed input
    manifest, result bundles, and eval commits must all live below it.  Coverage
    is matched by immutable input bundle IDs, so order of ``result_eval_pairs``
    does not matter and missing/duplicate chunks fail before publication.
    """
    output = output.expanduser().resolve()
    storage_root = output.parent
    packed_input_manifest = packed_input_manifest.expanduser().resolve()
    try:
        packed = PackedDatasetManifest(packed_input_manifest)
    except PackedInputError as exc:
        raise EvalResultError("invalid packed input manifest") from exc
    expected = {
        packed.dataset["bundles"][ordinal]["bundle_id"]: (
            ordinal,
            packed.dataset["bundles"][ordinal],
        )
        for ordinal in packed.bundle_ordinals
    }
    if len(expected) != len(packed.bundle_ordinals):
        raise EvalResultError("packed selection contains duplicate input bundle IDs")

    by_input_id: dict[str, dict] = {}
    eval_config_id = None
    template_updates_enabled = None
    tmpl_max_evo = None
    for raw_result_path, raw_eval_path in result_eval_pairs:
        result_path = Path(raw_result_path).expanduser().resolve()
        eval_path = Path(raw_eval_path).expanduser().resolve()
        result_relative = _relative_resource(result_path, storage_root, "result bundle")
        eval_relative = _relative_resource(eval_path, storage_root, "eval commit")
        with GraspResultBundleReader(result_path) as result_reader:
            result_reader.verify(decode=False)
            input_id = result_reader.index["input_bundle_id"]
            result_id = result_reader.index["result_bundle_id"]
            input_sha = result_reader.index["input_payload_sha256"]
            input_count = result_reader.index["input_record_count"]
            output_count = len(result_reader.refs())
        if input_id not in expected:
            raise EvalResultError(f"result targets unexpected input bundle: {input_id}")
        if input_id in by_input_id:
            raise EvalResultError(f"duplicate result for input bundle: {input_id}")
        ordinal, expected_entry = expected[input_id]
        if (
            expected_entry["payload_sha256"] != input_sha
            or expected_entry["record_count"] != input_count
        ):
            raise EvalResultError(f"result/input metadata mismatch at bundle {ordinal}")
        input_bundle_path = (
            packed.dataset_manifest_path.parent / expected_entry["path"]
        ).resolve()
        with GraspResultBundleReader(result_path) as result_reader:
            # This additionally proves every successful logical output path is
            # at its claimed input index; IDs/counts alone do not encode that
            # cross-file relation in the result index.
            result_reader.validate_against_input(input_bundle_path)
        eval_reader = EvalCommitReader(eval_path)
        eval_reader.validate_against_result(result_path)
        current_config = eval_reader.commit["eval_config_id"]
        current_enabled = eval_reader.commit["template_updates_enabled"]
        current_threshold = eval_reader.commit["tmpl_max_evo"]
        if eval_config_id is None:
            eval_config_id = current_config
            template_updates_enabled = current_enabled
            tmpl_max_evo = current_threshold
        elif (
            current_config != eval_config_id
            or current_enabled != template_updates_enabled
            or current_threshold != tmpl_max_evo
        ):
            raise EvalResultError("eval chunks use inconsistent configurations")
        eval_summary = eval_reader.summary()
        by_input_id[input_id] = {
            "ordinal": ordinal,
            "input_bundle_id": input_id,
            "result_bundle_path": result_relative,
            "result_bundle_id": result_id,
            "eval_commit_path": eval_relative,
            "eval_commit_id": eval_summary["eval_commit_id"],
            "result_output_count": output_count,
            "eval_success_count": eval_summary["eval_success_count"],
            "eligible_count": eval_summary["eligible_count"],
        }

    missing = [bundle_id for bundle_id in expected if bundle_id not in by_input_id]
    if missing:
        raise EvalResultError(
            f"eligible manifest is missing {len(missing)} result/eval chunks"
        )
    if not by_input_id:
        raise EvalResultError("eligible manifest cannot be empty")
    entries = [
        by_input_id[packed.dataset["bundles"][ordinal]["bundle_id"]]
        for ordinal in packed.bundle_ordinals
    ]
    input_manifest_relative = _relative_resource(
        packed_input_manifest, storage_root, "packed input manifest"
    )
    identity = {
        "schema_version": ELIGIBLE_MANIFEST_SCHEMA_VERSION,
        "kind": ELIGIBLE_MANIFEST_KIND,
        "packed_input_manifest": input_manifest_relative,
        "packed_input_manifest_sha256": _file_sha256(packed_input_manifest),
        "dataset_id": packed.dataset["dataset_id"],
        "bundle_ordinals": packed.bundle_ordinals,
        "bundle_count": len(entries),
        "result_output_count": sum(e["result_output_count"] for e in entries),
        "eval_success_count": sum(e["eval_success_count"] for e in entries),
        "eligible_count": sum(e["eligible_count"] for e in entries),
        "eval_config_id": eval_config_id,
        "template_updates_enabled": template_updates_enabled,
        "tmpl_max_evo": tmpl_max_evo,
        "entries": entries,
    }
    manifest = dict(identity, eligible_manifest_id=_json_identity(identity))
    context = {
        "output": str(output),
        "eligible_manifest_id": manifest["eligible_manifest_id"],
        "bundle_count": len(entries),
    }
    _atomic_json_commit(
        manifest,
        output,
        fault_prefix="eligible_manifest",
        fault_injector=fault_injector,
        context=context,
    )
    return manifest


class EligibleTemplateManifest:
    """Validated lazy reader for bundle-backed new-template candidates."""

    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        self.root = self.path.parent
        self.manifest = self._validate(_read_json(self.path, "eligible manifest"))

    def _validate(self, value: dict) -> dict:
        if value.get("schema_version") != ELIGIBLE_MANIFEST_SCHEMA_VERSION:
            raise EvalResultError("unsupported eligible manifest schema")
        if value.get("kind") != ELIGIBLE_MANIFEST_KIND:
            raise EvalResultError("not an eligible template manifest")
        manifest_id = _hex_digest(
            value.get("eligible_manifest_id"), "eligible manifest id"
        )
        identity = {
            key: item for key, item in value.items() if key != "eligible_manifest_id"
        }
        if manifest_id != _json_identity(identity):
            raise EvalResultError("eligible manifest identity mismatch")
        dataset_id = _hex_digest(value.get("dataset_id"), "dataset id")
        _hex_digest(
            value.get("packed_input_manifest_sha256"),
            "packed input manifest SHA256",
        )
        _validate_eval_config_id(value.get("eval_config_id"))
        if not isinstance(value.get("template_updates_enabled"), bool):
            raise EvalResultError("invalid eligible template update flag")
        if not isinstance(value.get("tmpl_max_evo"), int) or isinstance(
            value.get("tmpl_max_evo"), bool
        ):
            raise EvalResultError("invalid eligible tmpl_max_evo")
        entries = value.get("entries")
        ordinals = value.get("bundle_ordinals")
        if not isinstance(entries, list) or not entries:
            raise EvalResultError("eligible manifest has no entries")
        if (
            not isinstance(ordinals, list)
            or ordinals != sorted(ordinals)
            or len(ordinals) != len(set(ordinals))
            or value.get("bundle_count") != len(entries)
            or len(ordinals) != len(entries)
        ):
            raise EvalResultError("invalid eligible manifest bundle selection")
        input_manifest = _resolve_resource(
            self.root,
            value.get("packed_input_manifest", ""),
            "packed input manifest",
        )
        if _file_sha256(input_manifest) != value["packed_input_manifest_sha256"]:
            raise EvalResultError("packed input manifest SHA256 mismatch")
        try:
            packed = PackedDatasetManifest(input_manifest)
        except PackedInputError as exc:
            raise EvalResultError("invalid referenced packed input manifest") from exc
        if packed.dataset["dataset_id"] != dataset_id or packed.bundle_ordinals != ordinals:
            raise EvalResultError("eligible/packed input selection mismatch")

        seen_input_ids = set()
        seen_result_ids = set()
        total_output = total_success = total_eligible = 0
        for selection_index, (entry, ordinal) in enumerate(zip(entries, ordinals)):
            if not isinstance(entry, dict) or entry.get("ordinal") != ordinal:
                raise EvalResultError(
                    f"invalid eligible entry ordinal at selection {selection_index}"
                )
            expected_input = packed.dataset["bundles"][ordinal]
            input_id = _hex_digest(entry.get("input_bundle_id"), "input bundle id")
            result_id = _hex_digest(entry.get("result_bundle_id"), "result bundle id")
            _hex_digest(entry.get("eval_commit_id"), "eval commit id")
            if input_id != expected_input["bundle_id"]:
                raise EvalResultError("eligible entry input bundle mismatch")
            if input_id in seen_input_ids or result_id in seen_result_ids:
                raise EvalResultError("duplicate eligible input/result bundle ID")
            seen_input_ids.add(input_id)
            seen_result_ids.add(result_id)
            for count_key in (
                "result_output_count",
                "eval_success_count",
                "eligible_count",
            ):
                count = entry.get(count_key)
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise EvalResultError(f"invalid eligible {count_key}")
            if not (
                entry["eligible_count"]
                <= entry["eval_success_count"]
                <= entry["result_output_count"]
            ):
                raise EvalResultError("invalid eligible entry counts")
            _safe_relative_path(entry.get("result_bundle_path", ""))
            _safe_relative_path(entry.get("eval_commit_path", ""))
            total_output += entry["result_output_count"]
            total_success += entry["eval_success_count"]
            total_eligible += entry["eligible_count"]
        if (
            value.get("result_output_count") != total_output
            or value.get("eval_success_count") != total_success
            or value.get("eligible_count") != total_eligible
        ):
            raise EvalResultError("eligible manifest totals mismatch")
        return value

    def _validated_pair(
        self, entry: dict
    ) -> tuple[Path, GraspResultBundleReader, EvalCommitReader]:
        result_path = _resolve_resource(
            self.root, entry["result_bundle_path"], "result bundle"
        )
        eval_path = _resolve_resource(
            self.root, entry["eval_commit_path"], "eval commit"
        )
        result_reader = GraspResultBundleReader(result_path)
        try:
            result_reader.verify(decode=False)
            if result_reader.index["result_bundle_id"] != entry["result_bundle_id"]:
                raise EvalResultError("eligible result bundle identity mismatch")
            if result_reader.index["input_bundle_id"] != entry["input_bundle_id"]:
                raise EvalResultError("eligible result/input identity mismatch")
            eval_reader = EvalCommitReader(eval_path)
            eval_reader.validate_against_result(
                result_path,
                eval_config_id=self.manifest["eval_config_id"],
                template_updates_enabled=self.manifest["template_updates_enabled"],
                tmpl_max_evo=self.manifest["tmpl_max_evo"],
            )
            summary = eval_reader.summary()
            if (
                summary["eval_commit_id"] != entry["eval_commit_id"]
                or summary["result_output_count"] != entry["result_output_count"]
                or summary["eval_success_count"] != entry["eval_success_count"]
                or summary["eligible_count"] != entry["eligible_count"]
            ):
                raise EvalResultError("eligible entry/eval commit mismatch")
            return result_path, result_reader, eval_reader
        except BaseException:
            result_reader.close()
            raise

    def iter_refs(self) -> Iterator[GraspResultRef]:
        yielded = 0
        previous_path: str | None = None
        for entry in self.manifest["entries"]:
            _result_path, result_reader, eval_reader = self._validated_pair(entry)
            try:
                refs = result_reader.refs()
                for output_index in eval_reader.eligible_indices():
                    ref = refs[output_index]
                    if previous_path is not None and ref.logical_path <= previous_path:
                        raise EvalResultError(
                            f"duplicate/out-of-order eligible path: {ref.logical_path}"
                        )
                    previous_path = ref.logical_path
                    yielded += 1
                    yield ref
            finally:
                result_reader.close()
        if yielded != self.manifest["eligible_count"]:
            raise EvalResultError(
                f"eligible manifest yielded {yielded}, expected "
                f"{self.manifest['eligible_count']}"
            )

    def iter_dicts(self) -> Iterator[tuple[str, dict]]:
        # Grouping is intentionally repeated rather than caching mmaps globally;
        # callers stream one bounded bundle at a time and file descriptors close.
        yielded = 0
        previous_path: str | None = None
        for entry in self.manifest["entries"]:
            _result_path, result_reader, eval_reader = self._validated_pair(entry)
            try:
                refs = result_reader.refs()
                for output_index in eval_reader.eligible_indices():
                    ref = refs[output_index]
                    if previous_path is not None and ref.logical_path <= previous_path:
                        raise EvalResultError(
                            f"duplicate/out-of-order eligible path: {ref.logical_path}"
                        )
                    previous_path = ref.logical_path
                    yielded += 1
                    yield ref.logical_path, result_reader.load_dict(ref)
            finally:
                result_reader.close()
        if yielded != self.manifest["eligible_count"]:
            raise EvalResultError(
                f"eligible manifest yielded {yielded}, expected "
                f"{self.manifest['eligible_count']}"
            )

    def iter_raw(self) -> Iterator[tuple[str, bytes]]:
        """Yield eligible logical paths and exact result bytes in stable order."""
        yielded = 0
        previous_path: str | None = None
        for entry in self.manifest["entries"]:
            _result_path, result_reader, eval_reader = self._validated_pair(entry)
            try:
                refs = result_reader.refs()
                for output_index in eval_reader.eligible_indices():
                    ref = refs[output_index]
                    if previous_path is not None and ref.logical_path <= previous_path:
                        raise EvalResultError(
                            f"duplicate/out-of-order eligible path: {ref.logical_path}"
                        )
                    previous_path = ref.logical_path
                    yielded += 1
                    yield ref.logical_path, result_reader.read_raw(ref)
            finally:
                result_reader.close()
        if yielded != self.manifest["eligible_count"]:
            raise EvalResultError(
                f"eligible manifest yielded {yielded}, expected "
                f"{self.manifest['eligible_count']}"
            )

    def summary(self) -> dict[str, object]:
        return {
            "eligible_manifest": str(self.path),
            "eligible_manifest_id": self.manifest["eligible_manifest_id"],
            "dataset_id": self.manifest["dataset_id"],
            "bundle_count": self.manifest["bundle_count"],
            "result_output_count": self.manifest["result_output_count"],
            "eval_success_count": self.manifest["eval_success_count"],
            "eligible_count": self.manifest["eligible_count"],
        }
