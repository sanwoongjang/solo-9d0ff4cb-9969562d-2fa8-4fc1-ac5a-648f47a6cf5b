"""瓦片任务协调器（进程内、线程安全）。

职责：
1. 新任务入库后，先把 *连续的瓦片行* 均分给两台执行器（单行图片才退化为按列切分）。
2. 执行器完成手头瓦片后通过 next_task 领活：优先领自己的待办，自己没有时，
   从另一台在线执行器队列 *尾部* 接手其尚未开工的瓦片（work stealing）。
   正在切割的瓦片不进队列，因此始终留在原执行器手中。
3. 执行器掉线（手动模拟或心跳超时）后，其队列中未交付的瓦片全部重派给在线执行器；
   掉线执行器之后的迟到交付凭"任务代次(generation)"识别并拒收。
"""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .packager import PackageError
from .tiler import TileSpec, build_grid

# 瓦片状态
PENDING = "PENDING"        # 尚未派发给任何执行器
ASSIGNED = "ASSIGNED"      # 已派发，等待交付
DELIVERED = "DELIVERED"    # 已交付 PNG

# 执行器状态
ONLINE = "ONLINE"
OFFLINE = "OFFLINE"

# 选区状态
SEL_COLLECTING = "COLLECTING"  # 选区内尚有未交付瓦片，等待交齐
SEL_READY = "READY"            # 全部瓦片已交付，可申请打包
SEL_STALE = "STALE"            # 已随换图失效，不可再打包 / 下载

# 打包状态
BUNDLE_PACKING = "PACKING"    # 后台读片 + 压缩中
BUNDLE_READY = "READY"        # 成品 ZIP 已就绪，可下载
BUNDLE_FAILED = "FAILED"      # 读片或压缩失败，残包已删，不可下载

# 单次选区最多带走的瓦片数
MAX_SELECTION_TILES = 64
# 历史选区 / 打包记录的保留上限（超出后淘汰最旧记录）
MAX_SELECTION_RECORDS = 50


def _default_packager(entries: List[dict], output_path: str) -> str:
    """延迟导入默认打包函数，避免协调器模块强依赖打包实现细节。"""
    from .packager import build_zip

    return build_zip(entries, output_path)


@dataclass
class Tile:
    spec: TileSpec
    state: str = PENDING
    owner: Optional[str] = None          # 当前归属执行器 id
    generation: int = 0                  # 每次（重新）派发 +1，用于迟到结果识别
    attempts: int = 0                    # 派发次数
    delivered_by: Optional[str] = None
    output_path: Optional[str] = None
    rejected_count: int = 0              # 被拒收的迟到交付次数


@dataclass
class Worker:
    worker_id: str
    name: str
    state: str = ONLINE
    delay_seconds: float = 0.3
    last_heartbeat: float = field(default_factory=time.time)
    # 队列元素：(tile_id, 派发时的 generation)
    queue: Deque[Tuple[str, int]] = field(default_factory=deque)
    in_flight: Optional[str] = None      # 正在切割的瓦片 id（不参与偷取/重派）
    delivered: int = 0
    rejected: int = 0
    stolen: int = 0
    wake_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class SelectionEntry:
    """选区中的一张瓦片：网格坐标、规格与成品路径（交付后填入）。"""

    tile_id: str
    row: int
    col: int
    width: int
    height: int
    filename: str
    output_path: Optional[str] = None


@dataclass
class Selection:
    selection_id: str
    job_id: str
    job_dir: str
    row_start: int
    row_end: int          # 含
    col_start: int
    col_end: int          # 含
    entries: List[SelectionEntry]
    state: str = SEL_COLLECTING
    created_at: float = field(default_factory=time.time)

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def delivered_count(self) -> int:
        return sum(1 for e in self.entries if e.output_path is not None)


@dataclass
class Bundle:
    """一次选区打包请求及其后台产物状态。"""

    bundle_id: str
    selection_id: str
    job_id: str
    output_path: str          # 成品 ZIP 路径（READY 前文件不存在）
    download_name: str        # 浏览器下载时建议的文件名
    state: str = BUNDLE_PACKING
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class Coordinator:
    def __init__(
        self,
        heartbeat_timeout: float = 3.0,
        packager: Optional[Callable[[List[dict], str], str]] = None,
    ):
        self._lock = threading.RLock()
        self._heartbeat_timeout = heartbeat_timeout
        # 可注入的打包函数（签名同 app.packager.build_zip），便于故障演练
        self._packager: Callable[[List[dict], str], str] = packager or _default_packager

        self.workers: Dict[str, Worker] = {}
        self.tiles: Dict[str, Tile] = {}
        self.tile_order: List[str] = []
        self.events: Deque[dict] = deque(maxlen=300)

        self.job_id: Optional[str] = None
        self.job_active: bool = False
        self.source_filename: Optional[str] = None
        self.image_path: Optional[str] = None
        self.job_dir: Optional[str] = None
        self.image_width: int = 0
        self.image_height: int = 0
        self.created_at: Optional[float] = None
        self.finished_at: Optional[float] = None

        # 选区与打包记录：换图只让选区失效，历史记录（含旧图成品）保留
        self.selections: Dict[str, Selection] = {}
        self.selection_order: Deque[str] = deque(maxlen=MAX_SELECTION_RECORDS)
        self.bundles: Dict[str, Bundle] = {}
        self.bundle_order: Deque[str] = deque(maxlen=MAX_SELECTION_RECORDS)

        self._reaper_thread: Optional[threading.Thread] = None
        self._reaper_stop = threading.Event()

        # 单线程打包器：读片 / 压缩在锁外进行，期间切片照常交付、网页照常换图
        self._pack_queue: Deque[str] = deque()
        self._pack_wake = threading.Event()
        self._pack_stop = threading.Event()
        self._packager_thread: Optional[threading.Thread] = None
        self.start_packager()

    # ------------------------------------------------------------------ 工具
    def _log(self, message: str, level: str = "INFO") -> None:
        self.events.appendleft(
            {"time": time.time(), "level": level, "message": message}
        )

    def _wake_all(self) -> None:
        for w in self.workers.values():
            w.wake_event.set()

    def start_reaper(self) -> None:
        """启动心跳看门狗线程（幂等）。"""
        if self._reaper_thread and self._reaper_thread.is_alive():
            return
        self._reaper_stop.clear()
        self._reaper_thread = threading.Thread(
            target=self._reap_loop, name="coordinator-reaper", daemon=True
        )
        self._reaper_thread.start()

    def stop(self) -> None:
        self._reaper_stop.set()
        self._pack_stop.set()
        self._pack_wake.set()
        with self._lock:
            for w in self.workers.values():
                w.stop_event.set()
                w.wake_event.set()

    def add_worker(self, worker_id: str, name: str, delay_seconds: float) -> None:
        with self._lock:
            self.workers[worker_id] = Worker(
                worker_id=worker_id, name=name, delay_seconds=delay_seconds
            )

    # ------------------------------------------------------------ 任务装载
    def load_job(
        self,
        image_path: str,
        source_filename: str,
        job_dir: str,
        width: int,
        height: int,
        job_id: Optional[str] = None,
    ) -> str:
        """装入一张新底图：重建瓦片表并按连续瓦片行做初始分工。"""
        with self._lock:
            specs = build_grid(width, height)
            job_id = job_id or uuid.uuid4().hex[:12]

            self.job_id = job_id
            self.job_active = True
            self.image_path = image_path
            self.source_filename = source_filename
            self.job_dir = job_dir
            self.image_width = width
            self.image_height = height
            self.created_at = time.time()
            self.finished_at = None
            self.tiles.clear()
            self.tile_order.clear()

            # 换图：所有未失效选区立即失效；已受理的打包记录与成品 ZIP 保留，
            # 仍可下载（包内是旧图原选区），与新任务互不影响。
            stale_count = 0
            for sel in self.selections.values():
                if sel.state != SEL_STALE:
                    sel.state = SEL_STALE
                    stale_count += 1
            if stale_count:
                self._log(
                    f"换图：{stale_count} 个旧选区已失效，不可再打包；"
                    f"已受理的打包成品仍可下载",
                    level="WARN",
                )

            for spec in specs:
                tile = Tile(spec=spec)
                self.tiles[tile.spec.tile_id] = tile
                self.tile_order.append(tile.spec.tile_id)

            # 执行器统计与队列随新任务重置
            for w in self.workers.values():
                w.queue.clear()
                w.in_flight = None
                w.delivered = 0
                w.rejected = 0
                w.stolen = 0
                w.state = ONLINE
                w.last_heartbeat = time.time()

            self._log(
                f"新任务 {job_id}：{source_filename} {width}x{height}，"
                f"共 {len(specs)} 张瓦片（{specs[-1].row + 1} 行 x "
                f"{specs[-1].col + 1} 列）"
            )
            self._initial_split()
            self._wake_all()
            return job_id

    def _initial_split(self) -> None:
        """按连续瓦片行把瓦片均分给各执行器。"""
        if not self.tiles or not self.workers:
            return
        worker_ids = list(self.workers.keys())
        n = len(worker_ids)
        total_rows = self.tiles[self.tile_order[-1]].spec.row + 1
        total_cols = self.tiles[self.tile_order[-1]].spec.col + 1

        bands: List[List[str]] = [[] for _ in range(n)]
        if total_rows >= n:
            # 行优先：每台分到连续的若干整行
            band = math.ceil(total_rows / n)
            for tile_id in self.tile_order:
                row = self.tiles[tile_id].spec.row
                idx = min(row // band, n - 1)
                bands[idx].append(tile_id)
        else:
            # 行数少于执行器数（典型为单行图）：按列连续切分
            chunk = math.ceil(len(self.tile_order) / n)
            for idx, wid in enumerate(worker_ids):
                bands[idx] = self.tile_order[idx * chunk : (idx + 1) * chunk]

        for idx, wid in enumerate(worker_ids):
            for tile_id in bands[idx]:
                self._assign(tile_id, wid, reason="初始分工")
            self._log(
                f"{self.workers[wid].name} 初始领取 {len(bands[idx])} 张瓦片"
            )

    def _assign(self, tile_id: str, worker_id: str, reason: str) -> None:
        """把瓦片派发给某执行器（调用方需持锁）。"""
        tile = self.tiles[tile_id]
        tile.state = ASSIGNED
        tile.owner = worker_id
        tile.generation += 1
        tile.attempts += 1
        self.workers[worker_id].queue.append((tile_id, tile.generation))
        self._log(
            f"{reason}：瓦片 {tile_id} -> {self.workers[worker_id].name}"
            f"（代次 {tile.generation}）"
        )

    # ----------------------------------------------------- 执行器侧接口
    def heartbeat(self, worker_id: str) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if w and w.state == ONLINE:
                w.last_heartbeat = time.time()

    def next_task(self, worker_id: str) -> Optional[Tuple[str, int, TileSpec]]:
        """执行器领取下一张瓦片。

        顺序：自己队列 -> 空闲则从其他在线执行器队列尾部偷取尚未开工的瓦片。
        返回 (tile_id, generation, spec)，没有活时返回 None。
        """
        with self._lock:
            w = self.workers.get(worker_id)
            if not w or w.state != ONLINE or not self.job_active:
                return None
            w.last_heartbeat = time.time()

            # 1. 自己的待办
            while w.queue:
                tile_id, gen = w.queue.popleft()
                tile = self.tiles.get(tile_id)
                if (
                    tile
                    and tile.state == ASSIGNED
                    and tile.owner == worker_id
                    and tile.generation == gen
                ):
                    w.in_flight = tile_id
                    return tile_id, gen, tile.spec
                # 队列里残留的失效条目（理论上会被重派流程清掉，这里兜底丢弃）

            # 2. work stealing：挑队列最长的在线执行器，接手其尾部一半
            victims = [
                other
                for other in self.workers.values()
                if other.worker_id != worker_id
                and other.state == ONLINE
                and other.queue
            ]
            if not victims:
                return None
            victim = max(victims, key=lambda o: len(o.queue))
            steal_count = max(1, math.ceil(len(victim.queue) / 2))

            stolen: List[Tuple[str, int]] = []
            for _ in range(steal_count):
                if not victim.queue:
                    break
                entry = victim.queue.pop()
                tile_id, gen = entry
                tile = self.tiles.get(tile_id)
                if (
                    tile
                    and tile.state == ASSIGNED
                    and tile.owner == victim.worker_id
                    and tile.generation == gen
                ):
                    stolen.append(entry)

            if not stolen:
                return None

            # 偷到的第一张立即开工，其余进自己队列
            first_id, _old_gen = stolen[0]
            for extra_id, _ in stolen[1:]:
                tile = self.tiles[extra_id]
                tile.owner = worker_id
                tile.generation += 1
                tile.attempts += 1
                w.queue.append((extra_id, tile.generation))
                w.stolen += 1
                self._log(
                    f"工作偷取：{w.name} 从 {victim.name} 接手未开工瓦片 "
                    f"{extra_id}（代次 {tile.generation}）"
                )

            tile = self.tiles[first_id]
            tile.owner = worker_id
            tile.generation += 1
            tile.attempts += 1
            w.in_flight = first_id
            w.stolen += 1
            self._log(
                f"工作偷取：{w.name} 空闲，从 {victim.name} 接手未开工瓦片 "
                f"{first_id} 并立即开工（代次 {tile.generation}）"
            )
            return first_id, tile.generation, tile.spec

    def deliver(
        self,
        worker_id: str,
        tile_id: str,
        generation: int,
        output_path: str,
    ) -> Tuple[bool, str]:
        """执行器交付成品。代次不匹配 / 已重派 / 已交付 -> 拒收。"""
        with self._lock:
            w = self.workers.get(worker_id)
            tile = self.tiles.get(tile_id)
            if not w or not tile:
                return False, "未知执行器或瓦片"

            if tile.state == DELIVERED:
                tile.rejected_count += 1
                w.rejected += 1
                self._log(
                    f"拒收 {w.name} 的迟到瓦片 {tile_id}：该瓦片已交付",
                    level="WARN",
                )
                return False, "瓦片已交付，迟到结果拒收"

            if tile.owner != worker_id or tile.generation != generation:
                tile.rejected_count += 1
                w.rejected += 1
                self._log(
                    f"拒收 {w.name} 的迟到瓦片 {tile_id}：归属已变为 "
                    f"{self.workers[tile.owner].name if tile.owner in self.workers else '无'} "
                    f"（交付代次 {generation}，当前代次 {tile.generation}）",
                    level="WARN",
                )
                return False, "瓦片已重派，迟到结果拒收"

            tile.state = DELIVERED
            tile.delivered_by = worker_id
            tile.output_path = output_path
            w.delivered += 1
            w.in_flight = None
            self._log(
                f"验收：{w.name} 交付瓦片 {tile_id} "
                f"({tile.spec.width}x{tile.spec.height} PNG)"
            )
            self._apply_delivery_to_selections(tile_id, output_path)
            self._maybe_finish_locked()
            return True, "已验收"

    def task_failed(self, worker_id: str, tile_id: str, generation: int,
                    error: str) -> None:
        """切割本身报错时：瓦片退回待办并重派，避免任务卡死。"""
        with self._lock:
            w = self.workers.get(worker_id)
            tile = self.tiles.get(tile_id)
            if not w or not tile:
                return
            w.in_flight = None
            if tile.state == DELIVERED:
                return
            if tile.owner == worker_id and tile.generation == generation:
                tile.state = PENDING
                tile.owner = None
                self._log(
                    f"{w.name} 切割瓦片 {tile_id} 失败（{error}），退回重派",
                    level="WARN",
                )
                self._redistribute_pending()

    # ------------------------------------------------------------ 掉线/恢复
    def set_offline(self, worker_id: str, cause: str = "手动模拟掉线") -> None:
        with self._lock:
            self._mark_offline(worker_id, cause)

    def set_online(self, worker_id: str) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if not w or w.state == ONLINE:
                return
            w.state = ONLINE
            w.last_heartbeat = time.time()
            # 队列此前已在掉线时清空；这里再兜底一次，防止迟到残留
            w.queue.clear()
            w.in_flight = None
            w.wake_event.set()
            self._log(f"{w.name} 恢复在线，可重新领取瓦片")
            self._redistribute_pending()

    def _mark_offline(self, worker_id: str, cause: str) -> None:
        """调用方需持锁。

        队列中未开工的瓦片与手中在切的瓦片都要重派给在线执行器：
        重派即更换 owner 并提升 generation，掉线执行器此后的任何交付
        （含在切瓦片的迟到结果）都会在 deliver() 被代次校验拒收。
        """
        w = self.workers.get(worker_id)
        if not w or w.state == OFFLINE:
            return
        w.state = OFFLINE

        reclaimed: List[str] = []
        while w.queue:
            tile_id, gen = w.queue.popleft()
            tile = self.tiles.get(tile_id)
            if (
                tile
                and tile.state == ASSIGNED
                and tile.owner == worker_id
                and tile.generation == gen
            ):
                tile.state = PENDING
                tile.owner = None
                reclaimed.append(tile_id)

        inflight_id = w.in_flight
        if inflight_id:
            tile = self.tiles.get(inflight_id)
            if tile and tile.state == ASSIGNED and tile.owner == worker_id:
                # 在切瓦片同样立即重派；原执行器切完后的交付将因代次不符被拒收
                tile.state = PENDING
                tile.owner = None
                reclaimed.append(inflight_id)
                self._log(
                    f"{w.name} 在切瓦片 {inflight_id} 随掉线一并重派，"
                    f"其迟到结果将被拒收",
                    level="WARN",
                )
        w.in_flight = None

        self._log(
            f"{w.name} 掉线（{cause}）：共回收 {len(reclaimed)} 张未交付瓦片重派",
            level="WARN",
        )
        self._redistribute_pending()

    def _redistribute_pending(self) -> None:
        """把所有 PENDING 瓦片轮询派给在线且队列最短的执行器。"""
        online = [w for w in self.workers.values() if w.state == ONLINE]
        if not online:
            return
        pending = [
            tid for tid in self.tile_order if self.tiles[tid].state == PENDING
        ]
        for tile_id in pending:
            target = min(online, key=lambda w: len(w.queue))
            self._assign(tile_id, target.worker_id, reason="掉线重派")

    def _reap_loop(self) -> None:
        while not self._reaper_stop.wait(0.5):
            with self._lock:
                if not self.job_active:
                    continue
                now = time.time()
                for wid, w in list(self.workers.items()):
                    if (
                        w.state == ONLINE
                        and now - w.last_heartbeat > self._heartbeat_timeout
                    ):
                        self._mark_offline(
                            wid,
                            f"心跳超时 {self._heartbeat_timeout:.0f}s",
                        )

    # ------------------------------------------------------------- 调速
    def set_speed(self, worker_id: str, delay_seconds: float) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if not w:
                return
            w.delay_seconds = max(0.0, min(2.0, float(delay_seconds)))
            w.wake_event.set()  # 唤醒正在睡眠的执行器，尽快套用新速度

    # ------------------------------------------------------ 选区与打包
    def start_packager(self) -> None:
        """启动后台打包线程（幂等）。"""
        if self._packager_thread and self._packager_thread.is_alive():
            return
        self._pack_stop.clear()
        self._packager_thread = threading.Thread(
            target=self._pack_loop, name="selection-packager", daemon=True
        )
        self._packager_thread.start()

    def create_selection(
        self, row_start: int, row_end: int, col_start: int, col_end: int
    ) -> Selection:
        """按起止行列（均含端点）登记一个选区，一次最多 64 片。

        选区绑定当前任务：换图后该选区立即变为 STALE，不能再申请打包。
        """
        with self._lock:
            if not self.tiles or not self.job_id or not self.job_dir:
                raise ValueError("当前没有任务，请先上传底图")
            try:
                r0, r1 = int(row_start), int(row_end)
                c0, c1 = int(col_start), int(col_end)
            except (TypeError, ValueError):
                raise ValueError("行列号必须是整数")
            if min(r0, r1, c0, c1) < 0:
                raise ValueError("行列号不能为负")
            if r0 > r1 or c0 > c1:
                raise ValueError("起止行列顺序不合法：起点不能大于终点")

            total_rows = self.tiles[self.tile_order[-1]].spec.row + 1
            total_cols = self.tiles[self.tile_order[-1]].spec.col + 1
            if r1 >= total_rows or c1 >= total_cols:
                raise ValueError(
                    f"行列越界：当前网格仅 {total_rows} 行 x {total_cols} 列"
                )

            entries: List[SelectionEntry] = []
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    tid = f"r{r:04d}_c{c:04d}"
                    tile = self.tiles.get(tid)
                    if tile is None:
                        raise ValueError(f"瓦片 {tid} 不存在")
                    entries.append(
                        SelectionEntry(
                            tile_id=tid,
                            row=r,
                            col=c,
                            width=tile.spec.width,
                            height=tile.spec.height,
                            filename=tile.spec.filename,
                            output_path=tile.output_path,
                        )
                    )
            if len(entries) > MAX_SELECTION_TILES:
                raise ValueError(
                    f"选区含 {len(entries)} 片，一次最多带走 {MAX_SELECTION_TILES} 片"
                )

            selection_id = uuid.uuid4().hex[:12]
            selection = Selection(
                selection_id=selection_id,
                job_id=self.job_id,
                job_dir=self.job_dir,
                row_start=r0,
                row_end=r1,
                col_start=c0,
                col_end=c1,
                entries=entries,
                state=(
                    SEL_READY
                    if all(e.output_path is not None for e in entries)
                    else SEL_COLLECTING
                ),
            )
            self.selections[selection_id] = selection
            self.selection_order.append(selection_id)
            self._evict_old_records()
            self._log(
                f"登记选区 {selection_id}：行 {r0}-{r1} × 列 {c0}-{c1}，"
                f"共 {selection.total} 片，已交付 {selection.delivered_count} 片"
            )
            if selection.state == SEL_READY:
                self._log(f"选区 {selection_id} 已交齐，可申请打包下载")
            return selection

    def request_bundle(self, selection_id: str) -> Bundle:
        """对一个已交齐且未失效的选区受理打包，后台线程异步压缩。"""
        with self._lock:
            sel = self.selections.get(selection_id)
            if sel is None:
                raise KeyError("未知选区")
            if sel.state == SEL_STALE:
                raise ValueError("选区已随换图失效，请在当前图片上重新选区")
            if sel.state == SEL_COLLECTING:
                missing = sel.total - sel.delivered_count
                raise ValueError(f"选区尚未交齐，还差 {missing} 片")
            if not sel.job_id or sel.job_id != self.job_id:
                # 正常不会发生：换图时选区已被标记 STALE，这里兜底
                raise ValueError("选区不属于当前任务")

            bundle_id = uuid.uuid4().hex[:12]
            bundle_dir = os.path.join(sel.job_dir, "bundles")
            os.makedirs(bundle_dir, exist_ok=True)
            output_path = os.path.join(bundle_dir, f"{bundle_id}.zip")
            bundle = Bundle(
                bundle_id=bundle_id,
                selection_id=selection_id,
                job_id=sel.job_id,
                output_path=output_path,
                download_name=(
                    f"tiles_r{sel.row_start:04d}-{sel.row_end:04d}"
                    f"_c{sel.col_start:04d}-{sel.col_end:04d}.zip"
                ),
            )
            self.bundles[bundle_id] = bundle
            self.bundle_order.append(bundle_id)
            self._evict_old_records()
            self._pack_queue.append(bundle_id)
            self._pack_wake.set()
            self._log(
                f"受理打包 {bundle_id}：选区 {selection_id}（{sel.total} 片），"
                f"后台读片压缩中"
            )
            return bundle

    def get_bundle(self, bundle_id: str) -> Optional[Bundle]:
        with self._lock:
            return self.bundles.get(bundle_id)

    def _evict_old_records(self) -> None:
        """超出保留上限时淘汰最旧记录（调用方持锁）。

        打包中的成品绝不淘汰：其 bundle_id 还在打包队列里，删除会导致任务悬空。
        """
        while len(self.selection_order) > MAX_SELECTION_RECORDS:
            old_id = self.selection_order.popleft()
            self.selections.pop(old_id, None)
        while len(self.bundle_order) > MAX_SELECTION_RECORDS:
            old_id = self.bundle_order.popleft()
            old = self.bundles.get(old_id)
            if old is not None and old.state == BUNDLE_PACKING:
                # 打包中的记录放回队尾，继续保留
                self.bundle_order.append(old_id)
                break
            self.bundles.pop(old_id, None)
            if old and old.state == BUNDLE_READY:
                try:
                    os.remove(old.output_path)
                except OSError:
                    pass

    def _apply_delivery_to_selections(
        self, tile_id: str, output_path: str
    ) -> None:
        """瓦片交付后，回填所有含该瓦片且未失效选区的成品路径（调用方持锁）。"""
        for sel in self.selections.values():
            if sel.state == SEL_STALE:
                continue
            for entry in sel.entries:
                if entry.tile_id == tile_id and entry.output_path is None:
                    entry.output_path = output_path
            if (
                sel.state == SEL_COLLECTING
                and all(e.output_path is not None for e in sel.entries)
            ):
                sel.state = SEL_READY
                self._log(
                    f"选区 {sel.selection_id} 已交齐（{sel.total} 片），可打包下载"
                )

    def _pack_loop(self) -> None:
        """单线程后台打包：读片 / 压缩均在协调器锁外执行，不阻塞切片与换图。"""
        while not self._pack_stop.wait(0.25):
            if not self._pack_queue:
                self._pack_wake.wait(timeout=1.0)
                self._pack_wake.clear()
                continue
            with self._lock:
                bundle_id = self._pack_queue.popleft()
                bundle = self.bundles.get(bundle_id)
                if bundle is None:
                    continue
                sel = self.selections.get(bundle.selection_id)
                if sel is None:
                    bundle.state = BUNDLE_FAILED
                    bundle.error = "选区已不存在"
                    bundle.finished_at = time.time()
                    continue
                # 快照一份条目信息，锁外 IO 期间不受换图 / 后续交付影响
                entries_payload = [
                    {
                        "filename": e.filename,
                        "path": e.output_path,
                        "width": e.width,
                        "height": e.height,
                    }
                    for e in sel.entries
                ]
                output_path = bundle.output_path

            if any(e["path"] is None for e in entries_payload):
                with self._lock:
                    bundle.state = BUNDLE_FAILED
                    bundle.error = "选区存在未交付瓦片，拒绝打包"
                    bundle.finished_at = time.time()
                continue

            try:
                self._packager(entries_payload, output_path)
            except PackageError as exc:
                fail_error = str(exc)
            except Exception as exc:  # 打包器自身的非预期异常同样按失败处理
                fail_error = f"打包异常：{exc}"
            else:
                fail_error = None

            if fail_error is not None:
                with self._lock:
                    bundle.state = BUNDLE_FAILED
                    bundle.error = fail_error
                    bundle.finished_at = time.time()
                    self._log(
                        f"打包 {bundle_id} 失败：{fail_error}（残包已清理，不可下载）",
                        level="WARN",
                    )
                continue

            with self._lock:
                # 防御：成品必须真实存在才允许置为 READY
                if not os.path.isfile(output_path):
                    bundle.state = BUNDLE_FAILED
                    bundle.error = "压缩完成但成品文件缺失"
                    bundle.finished_at = time.time()
                    self._log(
                        f"打包 {bundle_id} 失败：成品文件缺失，不可下载",
                        level="WARN",
                    )
                    continue
                bundle.state = BUNDLE_READY
                bundle.finished_at = time.time()
                self._log(
                    f"打包 {bundle_id} 完成：{len(entries_payload)} 片 ZIP 就绪，可下载"
                )

    # ------------------------------------------------------------- 快照
    def _maybe_finish_locked(self) -> None:
        if self.job_active and all(
            t.state == DELIVERED for t in self.tiles.values()
        ):
            self.job_active = False
            self.finished_at = time.time()
            duration = self.finished_at - (self.created_at or self.finished_at)
            self._log(f"全部 {len(self.tiles)} 张瓦片交付完成，用时 {duration:.2f}s")

    def snapshot(self) -> dict:
        """供前端轮询的完整只读状态。"""
        with self._lock:
            tiles_out = []
            counts = {PENDING: 0, ASSIGNED: 0, DELIVERED: 0}
            for tid in self.tile_order:
                t = self.tiles[tid]
                counts[t.state] += 1
                tiles_out.append(
                    {
                        "tile_id": tid,
                        "row": t.spec.row,
                        "col": t.spec.col,
                        "width": t.spec.width,
                        "height": t.spec.height,
                        "state": t.state,
                        "owner": t.owner,
                        "owner_name": self.workers[t.owner].name
                        if t.owner and t.owner in self.workers
                        else None,
                        "delivered_by": t.delivered_by,
                        "attempts": t.attempts,
                        "rejected_count": t.rejected_count,
                        "download": f"/api/tiles/{tid}/download"
                        if t.state == DELIVERED
                        else None,
                    }
                )

            workers_out = []
            for wid, w in self.workers.items():
                workers_out.append(
                    {
                        "worker_id": wid,
                        "name": w.name,
                        "state": w.state,
                        "delay_seconds": w.delay_seconds,
                        "queue_length": len(w.queue),
                        "in_flight": w.in_flight,
                        "delivered": w.delivered,
                        "rejected": w.rejected,
                        "stolen": w.stolen,
                        "last_heartbeat_age": max(
                            0.0, time.time() - w.last_heartbeat
                        ),
                    }
                )

            total = len(self.tiles)
            selections_out = [
                self._selection_snapshot(self.selections[sid])
                for sid in self.selection_order
                if sid in self.selections
            ]
            bundles_out = [
                self._bundle_snapshot(self.bundles[bid])
                for bid in self.bundle_order
                if bid in self.bundles
            ]
            return {
                "job": {
                    "job_id": self.job_id,
                    "active": self.job_active,
                    "source_filename": self.source_filename,
                    "image_width": self.image_width,
                    "image_height": self.image_height,
                    "total": total,
                    "counts": counts,
                    "progress": round(counts[DELIVERED] / total, 4) if total else 0,
                    "created_at": self.created_at,
                    "finished_at": self.finished_at,
                    "duration": (
                        round(
                            (self.finished_at or time.time())
                            - (self.created_at or time.time()),
                            2,
                        )
                        if self.created_at
                        else None
                    ),
                },
                "workers": workers_out,
                "tiles": tiles_out,
                "selections": selections_out,
                "bundles": bundles_out,
                "events": list(self.events),
                "server_time": time.time(),
            }

    def _selection_snapshot(self, sel: Selection) -> dict:
        return {
            "selection_id": sel.selection_id,
            "job_id": sel.job_id,
            "state": sel.state,
            "row_start": sel.row_start,
            "row_end": sel.row_end,
            "col_start": sel.col_start,
            "col_end": sel.col_end,
            "total": sel.total,
            "delivered_count": sel.delivered_count,
            "remaining": sel.total - sel.delivered_count,
            "tile_ids": [e.tile_id for e in sel.entries],
            "created_at": sel.created_at,
        }

    def _bundle_snapshot(self, bundle: Bundle) -> dict:
        return {
            "bundle_id": bundle.bundle_id,
            "selection_id": bundle.selection_id,
            "job_id": bundle.job_id,
            "state": bundle.state,
            "error": bundle.error,
            "download_name": bundle.download_name,
            "download": f"/api/bundles/{bundle.bundle_id}/download"
            if bundle.state == BUNDLE_READY
            else None,
            "created_at": bundle.created_at,
            "finished_at": bundle.finished_at,
        }
