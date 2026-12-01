"""端到端与单元自测（不依赖网络，使用临时目录与 Pillow 生成测试图）。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import os
import tempfile
import threading
import time
import unittest
import zipfile

from PIL import Image

from app.coordinator import (
    ASSIGNED,
    BUNDLE_FAILED,
    BUNDLE_PACKING,
    BUNDLE_READY,
    DELIVERED,
    MAX_SELECTION_TILES,
    OFFLINE,
    ONLINE,
    PENDING,
    SEL_COLLECTING,
    SEL_READY,
    SEL_STALE,
    Coordinator,
)
from app.packager import PackageError, build_zip
from app.tiler import TILE_SIZE, build_grid, cut_tile
from app.worker import SimulatedWorker
from app.web import create_app


# ---------------------------------------------------------------- 辅助
def make_image(path: str, width: int, height: int, color=(120, 60, 200)) -> None:
    Image.new("RGB", (width, height), color).save(path)


def wait_until(condition, timeout=10.0, interval=0.05, label=""):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(interval)
    raise AssertionError(f"等待超时: {label}")


def start_system(tempdir: str, delay: float = 0.01,
                 heartbeat_timeout: float = 1.0):
    """搭建协调器 + 两台模拟执行器线程 + 心跳看门狗。"""
    coord = Coordinator(heartbeat_timeout=heartbeat_timeout)
    coord.add_worker("worker-1", "执行器 A", delay)
    coord.add_worker("worker-2", "执行器 B", delay)
    threads = []
    for wid in coord.workers:
        t = SimulatedWorker(wid, coord)
        t.start()
        threads.append(t)
    coord.start_reaper()
    return coord, threads


def load_test_job(coord: str | Coordinator, tempdir: str,
                  width: int, height: int) -> str:
    image_path = os.path.join(tempdir, "source.png")
    make_image(image_path, width, height)
    job_dir = os.path.join(tempdir, "job")
    os.makedirs(os.path.join(job_dir, "tiles"), exist_ok=True)
    return coord.load_job(
        image_path=image_path,
        source_filename="source.png",
        job_dir=job_dir,
        width=width,
        height=height,
    )


# ---------------------------------------------------------------- 切片逻辑
class TilerTests(unittest.TestCase):
    def test_grid_full_and_edge_sizes(self):
        # 256*2+30 = 542 -> 3 列；256+40 = 296 -> 2 行
        specs = build_grid(542, 296)
        self.assertEqual(len(specs), 6)
        rows = sorted({s.row for s in specs})
        cols = sorted({s.col for s in specs})
        self.assertEqual(rows, [0, 1])
        self.assertEqual(cols, [0, 1, 2])

        by_rc = {(s.row, s.col): s for s in specs}
        # 完整瓦片
        self.assertEqual((by_rc[(0, 0)].width, by_rc[(0, 0)].height), (256, 256))
        # 右边缘瓦片实际宽 30
        self.assertEqual(by_rc[(0, 2)].width, 30)
        # 底边缘瓦片实际高 40
        self.assertEqual(by_rc[(1, 0)].height, 40)
        # 右下角
        corner = by_rc[(1, 2)]
        self.assertEqual((corner.width, corner.height), (30, 40))
        # 裁切框不越界
        for s in specs:
            self.assertLessEqual(s.right, 542)
            self.assertLessEqual(s.lower, 296)

    def test_smaller_than_tile(self):
        specs = build_grid(100, 80)
        self.assertEqual(len(specs), 1)
        self.assertEqual((specs[0].width, specs[0].height), (100, 80))

    def test_cut_tile_writes_png(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.png")
            make_image(src, 300, 200)
            specs = build_grid(300, 200)
            out = os.path.join(d, "out", specs[0].filename)
            cut_tile(src, specs[0], out)
            self.assertTrue(os.path.exists(out))
            with Image.open(out) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (256, 200))

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            build_grid(0, 100)


# ------------------------------------------------------------ 初始分工
class InitialSplitTests(unittest.TestCase):
    def setUp(self):
        self.coord = Coordinator()
        self.coord.add_worker("worker-1", "A", 0.1)
        self.coord.add_worker("worker-2", "B", 0.1)

    def test_contiguous_rows_split(self):
        with tempfile.TemporaryDirectory() as d:
            load_test_job(self.coord, d, 256 * 4, 256 * 5)  # 4 列 x 5 行
        snap = self.coord.snapshot()
        owners = {(t["row"], t["col"]): t["owner"] for t in snap["tiles"]}
        # ceil(5/2)=3：行 0-2 归 A，行 3-4 归 B，均为连续整行
        for r in range(3):
            for c in range(4):
                self.assertEqual(owners[(r, c)], "worker-1")
        for r in range(3, 5):
            for c in range(4):
                self.assertEqual(owners[(r, c)], "worker-2")

    def test_single_row_split_by_columns(self):
        with tempfile.TemporaryDirectory() as d:
            load_test_job(self.coord, d, 256 * 5, 100)  # 单行 5 列
        snap = self.coord.snapshot()
        a_cols = sorted(t["col"] for t in snap["tiles"]
                        if t["owner"] == "worker-1")
        b_cols = sorted(t["col"] for t in snap["tiles"]
                        if t["owner"] == "worker-2")
        self.assertEqual(a_cols, [0, 1, 2])
        self.assertEqual(b_cols, [3, 4])


# ------------------------------------------------------------ 端到端
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="tile-test-")
        self.coord, self.threads = start_system(self.tempdir)

    def tearDown(self):
        self.coord.stop()

    def test_all_tiles_delivered_and_valid(self):
        load_test_job(self.coord, self.tempdir, 256 * 3 + 77,
                      256 * 2 + 13)  # 4 列 x 3 行 = 12 张
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=15, label="全部交付",
        )
        snap = self.coord.snapshot()
        self.assertEqual(snap["job"]["counts"][DELIVERED], 12)
        self.assertFalse(snap["job"]["active"])

        # 每张成品都是合法 PNG，且尺寸与网格描述一致
        for t in snap["tiles"]:
            path = self.coord.tiles[t["tile_id"]].output_path
            self.assertTrue(os.path.exists(path), t["tile_id"])
            with Image.open(path) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (t["width"], t["height"]))

        # 两台执行器都参与了交付
        delivered = {w.worker_id: w.delivered for w in self.coord.workers.values()}
        self.assertGreater(delivered["worker-1"], 0)
        self.assertGreater(delivered["worker-2"], 0)

    def test_work_stealing_when_one_worker_slow(self):
        # A 极慢（2s/片），B 极快；初始各拿 3 行，B 空下来后必须偷 A 的活
        self.coord.set_speed("worker-1", 2.0)
        self.coord.set_speed("worker-2", 0.005)
        load_test_job(self.coord, self.tempdir, 256 * 2, 256 * 6)  # 2x6=12
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=20, label="偷取后全部交付",
        )
        b = self.coord.workers["worker-2"]
        self.assertGreater(b.stolen, 0, "快速执行器应有偷取记录")
        # 若没有偷取，B 最多交付初始的 6 张；偷取后必然超过
        self.assertGreater(b.delivered, 6)

    def test_offline_reassign_and_late_reject(self):
        # 两台都调慢，保证手动掉线时 A 手中有在切瓦片
        self.coord.set_speed("worker-1", 1.0)
        self.coord.set_speed("worker-2", 1.0)
        load_test_job(self.coord, self.tempdir, 256 * 4, 256 * 4)  # 16 张
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        inflight_tile = self.coord.workers["worker-1"].in_flight
        inflight_generation = self.coord.tiles[inflight_tile].generation
        queued_before = len(self.coord.workers["worker-1"].queue)
        self.coord.set_offline("worker-1", "测试掉线")

        # 队列未开工瓦片 + 在切瓦片全部回收重派，A 不再持有任何瓦片
        self.assertEqual(len(self.coord.workers["worker-1"].queue), 0)
        self.assertIsNone(self.coord.workers["worker-1"].in_flight)
        self.assertEqual(self.coord.workers["worker-1"].state, OFFLINE)
        requeued = [
            t for t in self.coord.tiles.values()
            if t.state == ASSIGNED and t.owner == "worker-2"
        ]
        self.assertGreaterEqual(len(requeued), queued_before + 1)

        # 在切瓦片已换主且代次提升
        stolen = self.coord.tiles[inflight_tile]
        self.assertEqual(stolen.owner, "worker-2")
        self.assertGreater(stolen.generation, inflight_generation)

        # A 仍把手中那张切完并迟到回交，被拒收
        wait_until(
            lambda: self.coord.workers["worker-1"].rejected > 0,
            timeout=8, label="A 的迟到结果被拒收",
        )
        self.assertGreaterEqual(stolen.rejected_count, 1)

        # B 独立完成全部瓦片
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=25, label="B 完成全部瓦片",
        )
        for t in self.coord.tiles.values():
            self.assertEqual(t.delivered_by, "worker-2")

    def test_heartbeat_timeout_marks_offline(self):
        # 看门狗 0.5s 轮询、超时 1.5s；瓦片足够多保证判定窗口内任务仍在进行
        self.coord._heartbeat_timeout = 1.5
        self.coord.set_speed("worker-1", 0.8)
        self.coord.set_speed("worker-2", 0.8)
        load_test_job(self.coord, self.tempdir, 256 * 6, 256 * 6)  # 36 张
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        # 模拟网络中断：冻结 A 的心跳时间戳（worker 线程仍在本地跑，
        # 但断网后领活/心跳请求都无法到达协调器）
        self.coord.workers["worker-1"].last_heartbeat = time.time() - 10
        orig_heartbeat = self.coord.heartbeat
        orig_next_task = self.coord.next_task

        def fake_heartbeat(wid):
            if wid == "worker-1":
                return  # 丢弃 A 的心跳
            return orig_heartbeat(wid)

        def fake_next_task(wid):
            if wid == "worker-1":
                return None  # 断网：领活请求丢失，不刷新心跳
            return orig_next_task(wid)

        self.coord.heartbeat = fake_heartbeat
        self.coord.next_task = fake_next_task
        wait_until(
            lambda: self.coord.workers["worker-1"].state == OFFLINE,
            timeout=8, label="心跳超时判死",
        )

    def test_reconnect_worker_rejoins(self):
        self.coord.set_speed("worker-1", 0.6)
        self.coord.set_speed("worker-2", 0.6)
        load_test_job(self.coord, self.tempdir, 256 * 4, 256 * 4)
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        self.coord.set_offline("worker-1", "测试掉线")
        wait_until(
            lambda: self.coord.workers["worker-1"].rejected > 0,
            timeout=8, label="迟到拒收",
        )
        self.coord.set_online("worker-1")
        self.assertEqual(self.coord.workers["worker-1"].state, ONLINE)
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=20, label="恢复后共同完成",
        )


# ------------------------------------------------------------ 选区与打包
class SelectionBundleTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="tile-sel-")
        self.coord, self.threads = start_system(self.tempdir, delay=0.01)

    def tearDown(self):
        self.coord.stop()

    def _load(self, width=256 * 4, height=256 * 4):  # 4 列 x 4 行 = 16 张
        return load_test_job(self.coord, self.tempdir, width, height)

    def _wait_delivered(self):
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=15, label="全部交付",
        )

    def test_selection_validation_and_64_limit(self):
        self._load(width=256 * 9, height=256 * 9)  # 9x9=81 张
        with self.assertRaises(ValueError):
            self.coord.create_selection(0, 8, 0, 8)  # 81 片 > 64
        with self.assertRaises(ValueError):
            self.coord.create_selection(2, 1, 0, 0)  # 起点 > 终点
        with self.assertRaises(ValueError):
            self.coord.create_selection(0, 0, -1, 0)  # 负数
        with self.assertRaises(ValueError):
            self.coord.create_selection(0, 9, 0, 0)  # 越界
        # 单格合法
        one = self.coord.create_selection(0, 0, 0, 0)
        self.assertEqual(one.total, 1)
        # 恰好 64 片（8x8）合法
        sel = self.coord.create_selection(0, 7, 0, 7)
        self.assertEqual(sel.total, MAX_SELECTION_TILES)

    def test_selection_tracks_delivery_then_bundle_zip(self):
        self._load()
        # 在切割进行中登记 2x2 选区，初始为 COLLECTING
        sel = self.coord.create_selection(0, 1, 0, 1)
        self.assertEqual(sel.total, 4)
        self.assertIn(sel.state, (SEL_COLLECTING, SEL_READY))

        wait_until(
            lambda: self.coord.selections[sel.selection_id].state == SEL_READY,
            timeout=15, label="选区交齐",
        )
        ready = self.coord.selections[sel.selection_id]
        self.assertEqual(ready.delivered_count, 4)
        self.assertEqual(ready.remaining if hasattr(ready, "remaining") else
                         ready.total - ready.delivered_count, 0)

        bundle = self.coord.request_bundle(sel.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(bundle.bundle_id).state == BUNDLE_READY,
            timeout=10, label="打包完成",
        )
        b = self.coord.get_bundle(bundle.bundle_id)
        self.assertTrue(os.path.isfile(b.output_path))
        self.assertFalse(os.path.exists(b.output_path + ".part"))

        # ZIP 内容：按行列命名的 4 张 PNG，逐张可解码且尺寸与网格一致
        with zipfile.ZipFile(b.output_path) as zf:
            self.assertIsNone(zf.testzip())
            names = zf.namelist()
            self.assertEqual(
                names,
                ["r0000_c0000.png", "r0000_c0001.png",
                 "r0001_c0000.png", "r0001_c0001.png"],
            )
            for name in names:
                with zf.open(name) as fh:
                    with Image.open(io.BytesIO(fh.read())) as im:
                        self.assertEqual(im.format, "PNG")
                        self.assertEqual(im.size, (256, 256))

    def test_bundle_rejected_before_selection_complete(self):
        self._load(width=256 * 6, height=256 * 6)  # 36 张，慢一点交齐
        self.coord.set_speed("worker-1", 1.5)
        self.coord.set_speed("worker-2", 1.5)
        sel = self.coord.create_selection(0, 5, 0, 5)  # 全部 36 张
        self.assertEqual(sel.state, SEL_COLLECTING)
        with self.assertRaises(ValueError):
            self.coord.request_bundle(sel.selection_id)

    def test_stale_selection_after_image_switch(self):
        self._load()
        self._wait_delivered()
        sel = self.coord.create_selection(0, 1, 0, 1)
        self.assertEqual(sel.state, SEL_READY)
        # 先受理一次打包（换图前已受理，必须仍能交付旧图选区）
        bundle = self.coord.request_bundle(sel.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(bundle.bundle_id).state == BUNDLE_READY,
            timeout=10, label="旧图打包完成",
        )
        old_zip = self.coord.get_bundle(bundle.bundle_id).output_path

        # 换图：旧选区失效
        load_test_job(self.coord, self.tempdir, 256 * 2, 256 * 2)
        self.assertEqual(
            self.coord.selections[sel.selection_id].state, SEL_STALE
        )
        with self.assertRaises(ValueError):
            self.coord.request_bundle(sel.selection_id)

        # 已受理的旧打包成品仍在、仍可下载，包内是旧图原选区 4 片
        self.assertTrue(os.path.isfile(old_zip))
        with zipfile.ZipFile(old_zip) as zf:
            self.assertEqual(len(zf.namelist()), 4)

        # 新图上重新选区正常工作，且与旧选区互不影响
        self._wait_delivered()
        sel2 = self.coord.create_selection(0, 0, 0, 0)
        self.assertEqual(sel2.state, SEL_READY)
        b2 = self.coord.request_bundle(sel2.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(b2.bundle_id).state == BUNDLE_READY,
            timeout=10, label="新图打包完成",
        )

    def test_packaging_failure_no_partial_download(self):
        self._load()
        self._wait_delivered()
        sel = self.coord.create_selection(0, 1, 0, 1)

        def failing_packager(entries, output_path):
            # 模拟压缩失败：绝不写出最终文件
            raise PackageError("模拟压缩失败")

        self.coord._packager = failing_packager
        bundle = self.coord.request_bundle(sel.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(bundle.bundle_id).state
            == BUNDLE_FAILED,
            timeout=10, label="打包失败落定",
        )
        b = self.coord.get_bundle(bundle.bundle_id)
        self.assertIn("模拟压缩失败", b.error)
        self.assertFalse(os.path.exists(b.output_path))
        self.assertFalse(os.path.exists(b.output_path + ".part"))

        # 恢复正常打包器后，同一选区可重新受理并成功交付
        from app.packager import build_zip
        self.coord._packager = build_zip
        bundle2 = self.coord.request_bundle(sel.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(bundle2.bundle_id).state
            == BUNDLE_READY,
            timeout=10, label="重试打包完成",
        )
        self.assertTrue(
            os.path.isfile(self.coord.get_bundle(bundle2.bundle_id).output_path)
        )

    def test_missing_tile_detected_as_read_failure(self):
        self._load()
        self._wait_delivered()
        sel = self.coord.create_selection(0, 0, 0, 0)
        tile_path = sel.entries[0].output_path
        os.remove(tile_path)  # 模拟瓦片成品丢失 -> 读片失败
        bundle = self.coord.request_bundle(sel.selection_id)
        wait_until(
            lambda: self.coord.get_bundle(bundle.bundle_id).state
            == BUNDLE_FAILED,
            timeout=10, label="读片失败落定",
        )
        b = self.coord.get_bundle(bundle.bundle_id)
        self.assertIn("读片失败", b.error)
        self.assertFalse(os.path.exists(b.output_path))

    def test_packaging_runs_while_tiling_continues(self):
        # 大图 8x8=64 张，慢切；先交齐一个小选区并受理打包，
        # 打包阻塞期间其余瓦片必须继续交付
        self._load(width=256 * 8, height=256 * 8)
        sel = self.coord.create_selection(0, 0, 0, 0)  # 1 片
        wait_until(
            lambda: self.coord.selections[sel.selection_id].state == SEL_READY,
            timeout=15, label="单片选区交齐",
        )
        gate = threading.Event()

        def blocking_packager(entries, output_path):
            gate.wait(timeout=10)  # 打包“耗时”期间持有任何协调器锁都会卡死切片
            return build_zip(entries, output_path)

        self.coord._packager = blocking_packager
        self.coord.request_bundle(sel.selection_id)
        # 给打包线程一点时间进入阻塞
        time.sleep(0.5)
        delivered_before = sum(
            1 for t in self.coord.tiles.values() if t.state == DELIVERED
        )
        time.sleep(1.0)
        delivered_during = sum(
            1 for t in self.coord.tiles.values() if t.state == DELIVERED
        )
        self.assertGreater(
            delivered_during, delivered_before,
            "打包期间切片必须照常交付",
        )
        gate.set()
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=20, label="打包结束后整图切完",
        )


class PackagerUnitTests(unittest.TestCase):
    def test_build_zip_rejects_bad_image(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.png")
            make_image(src, 300, 200)
            specs = build_grid(300, 200)
            out = os.path.join(d, "out", specs[0].filename)
            cut_tile(src, specs[0], out)
            zip_path = os.path.join(d, "a.zip")
            entries = [{
                "filename": specs[0].filename, "path": out,
                "width": specs[0].width, "height": specs[0].height,
            }]
            build_zip(entries, zip_path)
            self.assertTrue(os.path.isfile(zip_path))

            # 损坏文件 -> PackageError，且无残包
            with open(out, "wb") as fh:
                fh.write(b"not a png")
            with self.assertRaises(PackageError):
                build_zip(entries, os.path.join(d, "b.zip"))
            self.assertFalse(os.path.exists(os.path.join(d, "b.zip")))
            self.assertFalse(os.path.exists(os.path.join(d, "b.zip.part")))

            # 尺寸不符 -> PackageError
            entries_bad = [dict(entries[0], width=999)]
            with self.assertRaises(PackageError):
                build_zip(entries_bad, os.path.join(d, "c.zip"))

    def test_build_zip_empty_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(PackageError):
                build_zip([], os.path.join(d, "empty.zip"))


# ------------------------------------------------------------ HTTP API
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="tile-api-")
        self.app = create_app(
            data_dir=self.tempdir, heartbeat_timeout=5.0, worker_delay=0.01
        )
        self.client = self.app.test_client()
        self.coord = self.app.coord

    def tearDown(self):
        self.coord.stop()

    def _upload(self, width=256 * 2 + 30, height=256 + 40):
        buf = io.BytesIO()
        Image.new("RGB", (width, height), (10, 200, 90)).save(buf, format="PNG")
        buf.seek(0)
        return self.client.post(
            "/api/jobs",
            data={"image": (buf, "survey.png")},
            content_type="multipart/form-data",
        )

    def test_health_and_upload_flow(self):
        self.assertEqual(self.client.get("/healthz").status_code, 200)
        r = self._upload()
        self.assertEqual(r.status_code, 201)
        body = r.get_json()
        self.assertEqual((body["width"], body["height"]), (542, 296))

        wait_until(
            lambda: self.client.get("/api/state")
            .get_json()["job"]["counts"][DELIVERED] == 6,
            timeout=10, label="API 视角全部交付",
        )

        state = self.client.get("/api/state").get_json()
        tile = state["tiles"][0]
        self.assertEqual(tile["state"], DELIVERED)
        dl = self.client.get(tile["download"])
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.mimetype, "image/png")
        with Image.open(io.BytesIO(dl.data)) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.size, (256, 256))

    def test_download_undelivered_conflicts(self):
        self._upload()
        # 边缘瓦片 r0001_c0002 在未交付前应 409
        r = self.client.get("/api/tiles/r0001_c0002/download")
        self.assertIn(r.status_code, (404, 409))

    def test_speed_and_offline_api(self):
        r = self.client.post(
            "/api/workers/worker-1/speed", json={"delay_seconds": 1.25}
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-1"].delay_seconds, 1.25)

        r = self.client.post(
            "/api/workers/worker-1/speed", json={"delay_seconds": 9}
        )
        self.assertEqual(r.status_code, 400)

        r = self.client.post("/api/workers/worker-2/offline")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-2"].state, OFFLINE)
        r = self.client.post("/api/workers/worker-2/online")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-2"].state, ONLINE)

        r = self.client.post("/api/workers/nobody/speed", json={"delay_seconds": 1})
        self.assertEqual(r.status_code, 404)

    def test_bad_upload_rejected(self):
        r = self.client.post(
            "/api/jobs",
            data={"image": (io.BytesIO(b"not an image"), "x.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r.status_code, 400)

    def test_index_renders(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("航测底图切片", r.get_data(as_text=True))

    # ------------------------------------------------ 选区 / 打包 API
    def test_selection_bundle_api_flow(self):
        self._upload()  # 542x296 -> 3 列 x 2 行 = 6 张
        wait_until(
            lambda: self.client.get("/api/state")
            .get_json()["job"]["counts"][DELIVERED] == 6,
            timeout=10, label="API 视角全部交付",
        )
        # 登记选区 2x2
        r = self.client.post("/api/selections", json={
            "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 1})
        self.assertEqual(r.status_code, 201)
        sel = r.get_json()
        self.assertEqual(sel["total"], 4)
        self.assertEqual(sel["state"], SEL_READY)
        sid = sel["selection_id"]

        # 超 64 片 -> 400
        r = self.client.post("/api/selections", json={
            "row_start": 0, "row_end": 99, "col_start": 0, "col_end": 99})
        self.assertEqual(r.status_code, 400)

        # 受理打包 -> 202
        r = self.client.post(f"/api/selections/{sid}/bundle")
        self.assertEqual(r.status_code, 202)
        bid = r.get_json()["bundle_id"]

        # 未知选区 -> 404
        r = self.client.post("/api/selections/nope/bundle")
        self.assertEqual(r.status_code, 404)

        # 轮询直到 READY，下载 ZIP
        def bundle_state():
            state = self.client.get("/api/state").get_json()
            return next(b for b in state["bundles"] if b["bundle_id"] == bid)

        wait_until(lambda: bundle_state()["state"] == BUNDLE_READY,
                   timeout=10, label="API 视角打包就绪")
        dl = self.client.get(f"/api/bundles/{bid}/download")
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.mimetype, "application/zip")
        with zipfile.ZipFile(io.BytesIO(dl.data)) as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(len(zf.namelist()), 4)

        # 未知打包任务 -> 404
        self.assertEqual(
            self.client.get("/api/bundles/nope/download").status_code, 404
        )

    def test_stale_selection_api_rejects_bundle(self):
        self._upload()
        wait_until(
            lambda: self.client.get("/api/state")
            .get_json()["job"]["counts"][DELIVERED] == 6,
            timeout=10, label="首图交付",
        )
        r = self.client.post("/api/selections", json={
            "row_start": 0, "row_end": 0, "col_start": 0, "col_end": 0})
        self.assertEqual(r.status_code, 201)
        sid = r.get_json()["selection_id"]

        # 换图
        self._upload()
        state = self.client.get("/api/state").get_json()
        stale = next(s for s in state["selections"]
                     if s["selection_id"] == sid)
        self.assertEqual(stale["state"], SEL_STALE)

        # 旧选区再申请打包 -> 409，网页据此提示已失效
        r = self.client.post(f"/api/selections/{sid}/bundle")
        self.assertEqual(r.status_code, 409)
        self.assertIn("失效", r.get_json()["description"])

    def test_failed_bundle_not_downloadable(self):
        from app.packager import PackageError

        def failing(entries, output_path):
            raise PackageError("注入故障：压缩失败")

        app = create_app(
            data_dir=tempfile.mkdtemp(prefix="tile-fail-"),
            heartbeat_timeout=5.0, worker_delay=0.01, packager=failing,
        )
        client = app.test_client()
        try:
            buf = io.BytesIO()
            Image.new("RGB", (300, 300), (1, 2, 3)).save(buf, format="PNG")
            buf.seek(0)
            client.post("/api/jobs",
                        data={"image": (buf, "x.png")},
                        content_type="multipart/form-data")
            wait_until(
                lambda: client.get("/api/state")
                .get_json()["job"]["counts"][DELIVERED] == 4,
                timeout=10, label="故障环境瓦片交付",
            )
            r = client.post("/api/selections", json={
                "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 1})
            sid = r.get_json()["selection_id"]
            r = client.post(f"/api/selections/{sid}/bundle")
            bid = r.get_json()["bundle_id"]
            wait_until(
                lambda: next(
                    b for b in client.get("/api/state").get_json()["bundles"]
                    if b["bundle_id"] == bid
                )["state"] == BUNDLE_FAILED,
                timeout=10, label="打包失败",
            )
            # 失败包绝不放行下载 -> 409
            dl = client.get(f"/api/bundles/{bid}/download")
            self.assertEqual(dl.status_code, 409)
            self.assertIn("失败", dl.get_json()["description"])
        finally:
            app.coord.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
