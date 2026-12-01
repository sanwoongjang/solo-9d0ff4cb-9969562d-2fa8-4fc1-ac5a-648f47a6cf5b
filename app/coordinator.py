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
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .tiler import TileSpec, build_grid

# 瓦片状态
PENDING = "PENDING"        # 尚未派发给任何执行器
ASSIGNED = "ASSIGNED"      # 已派发，等待交付
DELIVERED = "DELIVERED"    # 已交付 PNG

# 执行器状态
ONLINE = "ONLINE"
OFFLINE = "OFFLINE"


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


class Coordinator:
    def __init__(self, heartbeat_timeout: float = 3.0):
        self._lock = threading.RLock()
        self._heartbeat_timeout = heartbeat_timeout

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

        self._reaper_thread: Optional[threading.Thread] = None
        self._reaper_stop = threading.Event()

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
    ) -> str:
        """装入一张新底图：重建瓦片表并按连续瓦片行做初始分工。"""
        with self._lock:
            specs = build_grid(width, height)
            job_id = uuid.uuid4().hex[:12]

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
                "events": list(self.events),
                "server_time": time.time(),
            }
