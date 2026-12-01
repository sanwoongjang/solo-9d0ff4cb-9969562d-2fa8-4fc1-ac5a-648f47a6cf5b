"""本地模拟执行器：每个执行器一个常驻线程。

执行器循环：
  向协调器领任务 -> 按当前速度睡眠（模拟处理耗时，可被调速/唤醒打断）
  -> 用 Pillow 实际切出 PNG -> 回交协调器验收。

掉线语义：
  - 被标记 OFFLINE 后不再领取新任务，心跳停止（协调器看门狗也会判其离线）；
  - 若掉线瞬间手中有正在切割的瓦片，仍会把它切完并尝试交付，
    由协调器按"任务代次"拒收，从而真实演示迟到结果拒收。
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from .coordinator import Coordinator
from .tiler import cut_tile


class SimulatedWorker(threading.Thread):
    def __init__(self, worker_id: str, coordinator: Coordinator):
        super().__init__(name=f"worker-{worker_id}", daemon=True)
        self.worker_id = worker_id
        self.coord = coordinator

    def _interruptible_sleep(self) -> bool:
        """按当前速度睡眠；返回 False 表示线程应退出。

        以 50ms 为粒度轮询，调速 / 唤醒 / 停止均可快速生效，
        睡眠开始后调整速度只影响后续瓦片，避免单瓦片被重复计时。
        """
        w = self.coord.workers[self.worker_id]
        remaining = float(w.delay_seconds)
        while remaining > 0:
            step = min(0.05, remaining)
            if w.stop_event.wait(timeout=step):
                return False
            remaining -= step
        return True

    def run(self) -> None:
        coord = self.coord
        worker_id = self.worker_id
        idle_reported = False

        while True:
            w = coord.workers[worker_id]
            if w.stop_event.is_set():
                return

            task: Optional[tuple] = coord.next_task(worker_id)
            if task is None:
                # 无活可做：等待唤醒（新任务 / 被偷后重新分配 / 恢复在线）
                if not idle_reported:
                    with coord._lock:
                        coord._log(f"{w.name} 空闲，等待任务")
                    idle_reported = True
                if w.wake_event.wait(timeout=0.25):
                    w.wake_event.clear()
                if w.stop_event.is_set():
                    return
                continue
            idle_reported = False

            tile_id, generation, spec = task
            with coord._lock:
                current = coord.workers[worker_id]
                offline_now = current.state == "OFFLINE"

            if offline_now:
                # 离线瞬间领出的任务不应发生（掉线时队列已回收），
                # 兜底：直接停手，由重派流程接管。
                continue

            # 心跳 + 模拟处理耗时
            coord.heartbeat(worker_id)
            if not self._interruptible_sleep():
                return

            try:
                assert coord.job_dir and coord.image_path
                output_path = os.path.join(
                    coord.job_dir, "tiles", spec.filename
                )
                cut_tile(coord.image_path, spec, output_path)
            except Exception as exc:  # pragma: no cover - 防御路径
                coord.task_failed(worker_id, tile_id, generation, str(exc))
                continue

            accepted, reason = coord.deliver(
                worker_id, tile_id, generation, output_path
            )
            if not accepted:
                # 拒收说明协调器已把瓦片重派；删除本机这份迟到产物，避免混淆
                try:
                    if os.path.exists(output_path):
                        os.remove(output_path)
                except OSError:
                    pass
                # 离线执行器交付被拒后进入空转，等待恢复在线
                with coord._lock:
                    if coord.workers[worker_id].state == "OFFLINE":
                        coord.workers[worker_id].in_flight = None
