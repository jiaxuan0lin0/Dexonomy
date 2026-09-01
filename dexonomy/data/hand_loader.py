import time
import os
import hashlib
import hydra
import threading
import logging
import time
import traceback
from glob import glob
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
from transforms3d import quaternions as tq

from dexonomy.util.np_util import (
    np_array32,
    np_normal_to_rot,
    np_transform_points,
    np_inv_transform_points,
)
from dexonomy.sim import MuJoCo_VisEnv, HandCfg
from dexonomy.util.file_util import load_yaml


class HandTemplateLoader:
    def __init__(
        self,
        xml_path,
        skt_path,
        tmpl_name,
        init_tmpl_dir,
        new_tmpl_dir,
        max_data_path=100,
        max_data_buffer=1024,
        n_worker=4,
        deterministic_snapshot=False,
        deterministic_seed=12,
        template_catalog_path=None,
    ):
        self.deterministic_snapshot = bool(deterministic_snapshot)
        self.deterministic_seed = int(deterministic_seed)
        self.template_catalog_path = (
            None
            if template_catalog_path is None
            else os.fspath(template_catalog_path)
        )
        self.catalog_mode = self.template_catalog_path is not None
        self.catalog_bank = None

        # Producer components
        self.data_path_list = []
        self.data_path_lock = threading.Lock()
        self.data_path_condition = threading.Condition(self.data_path_lock)

        # Consumer components
        self.consumer_pool = (
            None
            if self.deterministic_snapshot or self.catalog_mode
            else ThreadPoolExecutor(max_workers=n_worker)
        )

        # Buffer components
        self.data_buffer = {
            "hand_path": [],
            "grasp_qpos": [],
            "rot_c2h": [],
            "trans_c2h": [],
            "hand_cpn_c": [],
            "hand_skt_h": [],
            "n_evo": [],
        }

        self.buffer_lock = threading.Lock()

        # Control flags
        self.running = False
        self.producer_thread = None
        self.n_worker = n_worker
        self.max_data_path = max_data_path
        self.max_data_buffer = max_data_buffer
        if self.deterministic_snapshot and not self.catalog_mode and (
            max_data_buffer is not None and max_data_buffer < 1
        ):
            raise ValueError("deterministic snapshot max_data_buffer must be >= 1")

        # Hand informations
        self.xml_path = xml_path
        self.init_tmpl_dir = init_tmpl_dir
        self.new_tmpl_dir = new_tmpl_dir
        self.tmpl_name = tmpl_name
        assert os.path.exists(os.path.join(init_tmpl_dir, tmpl_name + ".npy"))

        # Read and pre-process skeleton informations
        skt_dict = load_yaml(skt_path)
        vis_env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=xml_path))
        self.skt_data, self.skt_bid = [], []
        for k, v in skt_dict.items():
            self.skt_data.extend(v)
            self.skt_bid.extend([vis_env.get_body_id(k)] * len(v))
        self.skt_data, self.skt_bid = np_array32(self.skt_data), np.array(self.skt_bid)

        # Pre-read the initial template
        init_tmpl_path = os.path.join(init_tmpl_dir, tmpl_name + ".npy")
        hand_data = self._load_data(
            vis_env,
            init_tmpl_path,
            deterministic_key=(
                f"initial/{tmpl_name}.npy"
                if self.deterministic_snapshot or self.catalog_mode
                else None
            ),
        )
        self._append_hand_data(hand_data)
        self.extra_info = {
            "tmpl_name": tmpl_name,
            "hand_cbody": hand_data["hand_cbody"],
            "required_cbody": hand_data["required_cbody"],
        }
        self.snapshot_path_list = (init_tmpl_path,)
        self.template_candidate_count = 1
        self.template_loaded_count = 1
        if self.catalog_mode:
            self._load_catalog_synchronously(vis_env)
            logging.info(
                "(Hand Loader) Catalog loaded %d/%d evolved templates "
                "(%d including the original) for %s",
                self.catalog_loaded_count,
                self.catalog_candidate_count,
                self.template_loaded_count,
                self.tmpl_name,
            )
        elif self.deterministic_snapshot:
            self._load_snapshot_synchronously(vis_env)
            self.template_candidate_count = 1 + self.snapshot_candidate_count
            self.template_loaded_count = 1 + self.snapshot_selected_count
            logging.info(
                "(Hand Loader) Deterministic snapshot loaded %d templates for %s",
                len(self.data_buffer["hand_path"]),
                self.tmpl_name,
            )
        else:
            self.start()
        return

    @staticmethod
    def _catalog_ref_label(ref, index):
        """Return a stable diagnostic/key label without relying on object repr."""
        logical_path = getattr(ref, "logical_path", None)
        if logical_path is None and isinstance(ref, dict):
            logical_path = ref.get("logical_path", ref.get("path"))
        if logical_path is None and isinstance(ref, (str, os.PathLike)):
            logical_path = os.fspath(ref)
        if logical_path is None:
            logical_path = f"record-{index:012d}"
        return str(logical_path).replace(os.sep, "/")

    def _load_catalog_synchronously(self, vis_env):
        """Load the complete immutable catalog and build one contiguous bank.

        ``max_data_buffer`` intentionally does not apply here: it is a legacy
        live-cache/snapshot option, whereas a catalog is the complete template
        population from which a fixed-size batch is sampled.
        """
        # Keep this import lazy so the legacy loader remains usable in installs
        # that do not include the optional packed-catalog implementation.
        from dexonomy.util.template_catalog import TemplateCatalogReader

        reader = TemplateCatalogReader(self.template_catalog_path)
        try:
            candidate_count = int(reader.record_count)
            if candidate_count < 0:
                raise ValueError(
                    f"catalog record_count must be non-negative, got {candidate_count}"
                )
            self.catalog_candidate_count = candidate_count

            loaded_count = 0
            loaded_paths = [self.data_buffer["hand_path"][0]]
            for index, ref in enumerate(reader.iter_refs()):
                if index >= candidate_count:
                    raise RuntimeError(
                        "catalog iter_refs yielded more records than record_count "
                        f"({candidate_count})"
                    )
                label = self._catalog_ref_label(ref, index)
                source_path = f"{self.template_catalog_path}::{label}"
                try:
                    hand_data = self._prepare_hand_data(
                        vis_env,
                        reader.load_dict(ref),
                        source_path=source_path,
                        # Preserve the existing snapshot namespace exactly so
                        # replacing storage cannot change the chosen contact
                        # anchor or any derived template tensor.
                        deterministic_key=f"snapshot/{label}",
                    )
                    for key in self.extra_info:
                        if self.extra_info[key] != hand_data[key]:
                            raise ValueError(
                                f"{key} {self.extra_info[key]} {hand_data[key]}"
                            )
                    self._append_hand_data(hand_data)
                    loaded_paths.append(source_path)
                    loaded_count += 1
                except Exception as exc:
                    raise RuntimeError(
                        f"failed to synchronously load catalog template {label}"
                    ) from exc

            if loaded_count != candidate_count:
                raise RuntimeError(
                    "catalog iter_refs count differs from record_count: "
                    f"loaded {loaded_count}, expected {candidate_count}"
                )
            self.catalog_loaded_count = loaded_count
            self.template_candidate_count = 1 + candidate_count
            self.template_loaded_count = 1 + loaded_count
            self.snapshot_path_list = tuple(loaded_paths)
            self._finalize_catalog_bank()
        finally:
            close = getattr(reader, "close", None)
            if close is not None:
                close()

    def _finalize_catalog_bank(self):
        """Stack each sampled numeric field exactly once and release its list."""
        expected_count = self.template_loaded_count
        catalog_bank = {}
        finalized_buffer = {}
        for key, values in self.data_buffer.items():
            if len(values) != expected_count:
                raise RuntimeError(
                    f"catalog field {key} has {len(values)} records, "
                    f"expected {expected_count}"
                )
            if values and isinstance(values[0], torch.Tensor):
                try:
                    value_bank = torch.stack(values, dim=0).contiguous()
                except Exception as exc:
                    raise RuntimeError(
                        f"catalog field {key} cannot form a contiguous bank"
                    ) from exc
                catalog_bank[key] = value_bank
                finalized_buffer[key] = value_bank
            else:
                # Paths are audit metadata, not part of the tensors transferred
                # to the compute device for each sampled batch.
                finalized_buffer[key] = tuple(values)
        self.catalog_bank = catalog_bank
        self.data_buffer = finalized_buffer

    def _append_hand_data(self, hand_data):
        for k in self.data_buffer.keys():
            self.data_buffer[k].append(
                torch.from_numpy(hand_data[k])
                if isinstance(hand_data[k], np.ndarray)
                else hand_data[k]
            )

    def _stable_digest(self, namespace, value):
        payload = (
            f"dexonomy-hand-loader-v1\0{self.deterministic_seed}\0"
            f"{namespace}\0{value}"
        ).encode("utf-8")
        return hashlib.sha256(payload).digest()

    def _stable_index(self, namespace, value, upper_bound):
        if upper_bound <= 0:
            raise ValueError(f"upper_bound must be positive, got {upper_bound}")
        digest = self._stable_digest(namespace, value)
        return int.from_bytes(digest[:8], byteorder="big") % upper_bound

    def _snapshot_candidates(self):
        """Return an immutable, stably ordered view of this template's snapshot."""
        if self.new_tmpl_dir is None:
            return []

        # Resolve the active publication symlink once.  A later epoch activation
        # must not change the files visible to this loader instance.
        snapshot_root = os.path.realpath(self.new_tmpl_dir)
        if not os.path.isdir(snapshot_root):
            return []
        template_root = os.path.join(snapshot_root, self.tmpl_name)
        paths = glob(os.path.join(template_root, "**/*.npy"), recursive=True)
        candidates = []
        for path in paths:
            logical_path = os.path.relpath(path, snapshot_root).replace(os.sep, "/")
            candidates.append((logical_path, path))

        # glob is normally unique, but an explicit ordered de-duplication avoids
        # reintroducing set/hash ordering if that assumption ever changes.
        candidates.sort(key=lambda item: (item[0], item[1]))
        unique_candidates = []
        previous_logical_path = None
        for candidate in candidates:
            if candidate[0] == previous_logical_path:
                raise RuntimeError(
                    f"duplicate logical template path in snapshot: {candidate[0]}"
                )
            unique_candidates.append(candidate)
            previous_logical_path = candidate[0]
        return unique_candidates

    def _load_snapshot_synchronously(self, vis_env):
        candidates = self._snapshot_candidates()
        self.snapshot_candidate_count = len(candidates)
        if self.max_data_buffer is not None:
            n_new = max(0, self.max_data_buffer - 1)
            if len(candidates) > n_new:
                # A stable hash-priority reservoir gives every evolved template a
                # deterministic chance of occupying the bounded cache.  Simple
                # lexicographic truncation would permanently exclude all later
                # logical paths once the cache became full.
                candidates.sort(
                    key=lambda item: (
                        self._stable_digest("buffer", item[0]),
                        item[0],
                    )
                )
                candidates = candidates[:n_new]
                candidates.sort(key=lambda item: item[0])
        self.snapshot_selected_count = len(candidates)

        loaded_paths = [self.data_buffer["hand_path"][0]]
        for logical_path, data_path in candidates:
            try:
                hand_data = self._load_data(
                    vis_env,
                    data_path,
                    deterministic_key=f"snapshot/{logical_path}",
                )
                for k in self.extra_info.keys():
                    if self.extra_info[k] != hand_data[k]:
                        raise ValueError(
                            f"{k} {self.extra_info[k]} {hand_data[k]}"
                        )
                self._append_hand_data(hand_data)
                loaded_paths.append(data_path)
            except Exception as exc:
                raise RuntimeError(
                    f"failed to synchronously load snapshot template {data_path}"
                ) from exc
        self.snapshot_path_list = tuple(loaded_paths)

    def start(self):
        """Start all threads in the pipeline"""
        if self.deterministic_snapshot or self.catalog_mode:
            return
        if self.running:
            return

        self.running = True
        # Start producer thread
        self.producer_thread = threading.Thread(
            target=self._update_data_path, daemon=True
        )
        self.producer_thread.start()

        # Start consumer threads
        for _ in range(self.n_worker):
            self.consumer_pool.submit(self._update_data_buffer)

    def stop(self):
        """Stop all threads gracefully"""
        self.running = False

        # Wake up all waiting threads
        with self.data_path_condition:
            self.data_path_condition.notify_all()

        # Shutdown thread pool
        if self.consumer_pool is not None:
            self.consumer_pool.shutdown(wait=True)

        # Wait for producer thread
        if self.producer_thread:
            self.producer_thread.join()

    def _update_data_path(self):
        """Producer thread that generates data path lists to read"""
        while self.running:
            # Get all available data path
            if self.new_tmpl_dir is None:
                template_lst = []
            else:
                template_lst = glob(
                    os.path.join(self.new_tmpl_dir, self.tmpl_name, "**/*.npy"),
                    recursive=True,
                )
            template_lst.append(
                os.path.join(self.init_tmpl_dir, self.tmpl_name + ".npy")
            )

            # Remove existing data path. NOTE: If there are workers loading data, it may generate repeat or miss path. But the problem is not severe.
            with self.buffer_lock:
                exist_path_set = set(self.data_buffer["hand_path"])
            template_lst = list(set(template_lst).difference(exist_path_set))
            logging.debug(f"(Producer) Current buffer: {len(exist_path_set)}")
            logging.debug(f"(Producer) Unduplicated path list: {len(template_lst)}")

            # Add new data path and notify workers
            with self.data_path_condition:
                if len(self.data_path_list) <= self.max_data_path:
                    n_new = min(
                        len(template_lst), self.max_data_path - len(self.data_path_list)
                    )
                    self.data_path_list.extend(template_lst[:n_new])
                    self.data_path_condition.notify(n_new)

            time.sleep(1.0)  # Control production rate

    def _update_data_buffer(self):
        """Consumer thread that load data and stores results in buffer"""
        vis_env = MuJoCo_VisEnv(hand_cfg=HandCfg(xml_path=self.xml_path))
        while self.running:
            data_path = None

            # Read from data path list
            with self.data_path_condition:
                while self.running and not self.data_path_list:
                    self.data_path_condition.wait()  # Wait for data
                if not self.running:
                    break
                data_path = self.data_path_list.pop(0)  # FIFO processing

            if data_path:
                try:
                    hand_data = self._load_data(vis_env, data_path)
                    with self.buffer_lock:
                        if len(self.data_buffer["hand_path"]) == self.max_data_buffer:
                            for k in self.data_buffer.keys():
                                self.data_buffer[k].pop(0)
                        for k in self.extra_info.keys():
                            assert (
                                self.extra_info[k] == hand_data[k]
                            ), f"{k} {self.extra_info[k]} {hand_data[k]}"
                        self._append_hand_data(hand_data)
                except Exception as e:
                    error_traceback = traceback.format_exc()
                    logging.error(f"(Hand Loader) {error_traceback}")

    def _load_data(
        self,
        vis_env: MuJoCo_VisEnv,
        data_path: str,
        deterministic_key=None,
    ):
        hand_data = np.load(data_path, allow_pickle=True).item()
        return self._prepare_hand_data(
            vis_env,
            hand_data,
            source_path=data_path,
            deterministic_key=deterministic_key,
        )

    def _prepare_hand_data(
        self,
        vis_env: MuJoCo_VisEnv,
        hand_data,
        source_path,
        deterministic_key=None,
    ):
        # Do not mutate a catalog reader's returned mapping.  In particular,
        # packed readers may expose cached dictionaries shared by callers.
        hand_data = dict(hand_data)
        hand_data["grasp_qpos"] = hand_data["grasp_qpos"].squeeze()
        xmat, xpos = vis_env.forward_kinematics(hand_data["grasp_qpos"][7:])
        skt_xmat, skt_xpos = xmat[self.skt_bid], xpos[self.skt_bid]
        hand_data["hand_skt_h"] = (
            np.reshape(self.skt_data, (-1, 2, 3)) @ skt_xmat.transpose(0, 2, 1)
            + skt_xpos[:, None, :]
        ).reshape(-1, 6)

        h_r = tq.quat2mat(hand_data["grasp_qpos"][3:7]).astype(np.float32)
        h_t = hand_data["grasp_qpos"][:3]
        h_cpn_h = np_inv_transform_points(hand_data["hand_cpn_w"], h_r, h_t)
        if deterministic_key is None:
            init_idx = np.random.randint(low=0, high=len(h_cpn_h))
        else:
            init_idx = self._stable_index(
                "contact", deterministic_key, len(h_cpn_h)
            )
        rot_c2h = np_normal_to_rot(h_cpn_h[init_idx, 3:].reshape(1, 3)).squeeze(0).T
        trans_c2h = -rot_c2h @ h_cpn_h[init_idx, :3]
        hand_data["rot_c2h"] = rot_c2h
        hand_data["trans_c2h"] = trans_c2h
        hand_data["hand_cpn_c"] = np_transform_points(h_cpn_h, rot_c2h, trans_c2h)
        hand_data["hand_path"] = source_path
        return hand_data

    def get_batched_data(
        self,
        data_size: torch.Size,
        device: torch.device,
        sample_key=None,
    ):
        """Get processed data from buffer (thread-safe)"""
        with self.buffer_lock:
            buffer_length = (
                self.template_loaded_count
                if self.catalog_mode
                else len(self.data_buffer["hand_path"])
            )
            if self.deterministic_snapshot or self.catalog_mode:
                if sample_key is None:
                    raise ValueError(
                        "deterministic template sampling requires a stable sample_key"
                    )
                sample_seed = int.from_bytes(
                    self._stable_digest("sample", str(sample_key))[:8],
                    byteorder="big",
                )
                sample_generator = torch.Generator(device="cpu")
                sample_generator.manual_seed(sample_seed)
                rand_id = torch.randint(
                    low=0,
                    high=buffer_length,
                    size=data_size,
                    generator=sample_generator,
                )
            else:
                rand_id = torch.randint(low=0, high=buffer_length, size=data_size)
            new_data = {}
            logging.info(f"(Hand Loader) Current buffer: {buffer_length}")
            if self.catalog_mode:
                for key, value_bank in self.catalog_bank.items():
                    new_data[key] = value_bank[rand_id].to(device)
            else:
                for k, v in self.data_buffer.items():
                    if isinstance(v[0], torch.Tensor):
                        new_data[k] = torch.stack(v)[rand_id].to(device)
            for k, v in self.extra_info.items():
                new_data[k] = v
            return new_data


@hydra.main(config_path="../config", config_name="base", version_base=None)
def test_hand_library(cfg):
    tmpl_name = os.listdir(cfg.init_tmpl_dir)[-1].split(".npy")[0]
    hand_library = HandTemplateLoader(
        xml_path=cfg.hand.xml_path,
        skt_path=cfg.hand_skt_path,
        tmpl_name=tmpl_name,
        init_tmpl_dir=cfg.init_tmpl_dir,
        new_tmpl_dir=cfg.new_tmpl_dir,
        n_worker=cfg.n_worker,
    )
    try:
        for _ in range(20):
            for i in range(3):
                time.sleep(0.1)
                d = hand_library.get_batched_data(
                    torch.Size([10, 8192]), torch.device("cpu")
                )
                logging.info(f"Batched data shape: {d['grasp_qpos'].shape}")
            time.sleep(0.8)
    finally:
        hand_library.stop()
        logging.info("Pipeline stopped")

    return


if __name__ == "__main__":
    test_hand_library()
