"""Flask Web 应用：航测底图切片演示页面与 JSON API。"""

from __future__ import annotations

import os
import time
import uuid

from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.exceptions import HTTPException
from PIL import Image

from .coordinator import (
    BUNDLE_FAILED,
    BUNDLE_READY,
    Coordinator,
    OFFLINE,
    ONLINE,
)
from .tiler import TILE_SIZE
from .worker import SimulatedWorker

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}
MAX_CONTENT_LENGTH = 64 * 1024 * 1024  # 64 MiB


def create_app(
    data_dir: str | None = None,
    heartbeat_timeout: float | None = None,
    worker_delay: float | None = None,
    packager=None,
) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    @app.errorhandler(HTTPException)
    def _json_error(err: HTTPException):
        """统一 JSON 错误体，前端 fetch 可直接读取 description。"""
        return (
            jsonify({"error": err.name, "description": err.description}),
            err.code or 500,
        )

    data_dir = data_dir or os.environ.get(
        "TILE_DATA_DIR", os.path.join(os.getcwd(), "data")
    )
    os.makedirs(data_dir, exist_ok=True)
    heartbeat_timeout = (
        heartbeat_timeout
        if heartbeat_timeout is not None
        else float(os.environ.get("HEARTBEAT_TIMEOUT", "3"))
    )
    worker_delay = (
        worker_delay
        if worker_delay is not None
        else float(os.environ.get("WORKER_DELAY", "0.3"))
    )

    coord = Coordinator(heartbeat_timeout=heartbeat_timeout, packager=packager)
    coord.add_worker("worker-1", "执行器 A", worker_delay)
    coord.add_worker("worker-2", "执行器 B", worker_delay)
    app.coord = coord  # type: ignore[attr-defined]
    app.data_dir = data_dir  # type: ignore[attr-defined]

    for wid in coord.workers:
        SimulatedWorker(wid, coord).start()
    coord.start_reaper()

    def _validate_worker(worker_id: str):
        w = coord.workers.get(worker_id)
        if w is None:
            abort(404, description="未知执行器")
        return w

    # ---------------------------------------------------------- 页面
    @app.get("/")
    def index():
        return render_template("index.html", tile_size=TILE_SIZE)

    # ---------------------------------------------------------- 上传
    @app.post("/api/jobs")
    def upload_job():
        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            abort(400, description="缺少 image 图片文件")
        ext = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            abort(400, description=f"不支持的图片格式 .{ext}")

        job_id = uuid.uuid4().hex[:12]
        job_dir = os.path.join(data_dir, "jobs", job_id)
        os.makedirs(os.path.join(job_dir, "tiles"), exist_ok=True)
        image_path = os.path.join(job_dir, f"source.{ext}")
        upload.save(image_path)

        try:
            with Image.open(image_path) as im:
                im.load()
                width, height = im.size
        except Exception:
            abort(400, description="文件无法解析为图片")

        coord.load_job(
            image_path=image_path,
            source_filename=upload.filename,
            job_dir=job_dir,
            width=width,
            height=height,
            job_id=job_id,
        )
        return jsonify(
            {
                "job_id": job_id,
                "source_filename": upload.filename,
                "width": width,
                "height": height,
                "state_url": url_for("get_state"),
            }
        ), 201

    # ---------------------------------------------------------- 状态
    @app.get("/api/state")
    def get_state():
        return jsonify(coord.snapshot())

    # ---------------------------------------------------------- 调速
    @app.post("/api/workers/<worker_id>/speed")
    def set_worker_speed(worker_id: str):
        _validate_worker(worker_id)
        payload = request.get_json(silent=True) or {}
        if "delay_seconds" not in payload:
            abort(400, description="缺少 delay_seconds")
        try:
            delay = float(payload["delay_seconds"])
        except (TypeError, ValueError):
            abort(400, description="delay_seconds 必须是数字")
        if not 0.0 <= delay <= 2.0:
            abort(400, description="delay_seconds 需在 0~2 秒之间")
        coord.set_speed(worker_id, delay)
        return jsonify({"ok": True, "worker_id": worker_id, "delay_seconds": delay})

    # ------------------------------------------------- 掉线 / 恢复
    @app.post("/api/workers/<worker_id>/offline")
    def worker_go_offline(worker_id: str):
        _validate_worker(worker_id)
        coord.set_offline(worker_id, cause="网页手动模拟掉线")
        return jsonify({"ok": True, "worker_id": worker_id, "state": OFFLINE})

    @app.post("/api/workers/<worker_id>/online")
    def worker_go_online(worker_id: str):
        _validate_worker(worker_id)
        coord.set_online(worker_id)
        return jsonify({"ok": True, "worker_id": worker_id, "state": ONLINE})

    # ---------------------------------------------------------- 下载
    @app.get("/api/tiles/<tile_id>/download")
    def download_tile(tile_id: str):
        tile = coord.tiles.get(tile_id)
        if tile is None:
            abort(404, description="未知瓦片")
        if tile.output_path is None or not os.path.exists(tile.output_path):
            abort(409, description="瓦片尚未交付")
        # 路径完全由服务端 tile_id 推导，禁止任何穿越
        safe_root = os.path.realpath(os.path.join(coord.job_dir, "tiles"))
        real_target = os.path.realpath(tile.output_path)
        if os.path.commonpath([safe_root, real_target]) != safe_root:
            abort(400)
        return send_file(
            real_target,
            mimetype="image/png",
            as_attachment=True,
            download_name=tile.spec.filename,
        )

    # ---------------------------------------------------------- 选区
    @app.post("/api/selections")
    def create_selection():
        payload = request.get_json(silent=True) or {}
        try:
            sel = coord.create_selection(
                row_start=payload.get("row_start"),
                row_end=payload.get("row_end"),
                col_start=payload.get("col_start"),
                col_end=payload.get("col_end"),
            )
        except ValueError as exc:
            abort(400, description=str(exc))
        snap = coord.snapshot()
        sel_snap = next(
            s for s in snap["selections"] if s["selection_id"] == sel.selection_id
        )
        return jsonify(sel_snap), 201

    # ---------------------------------------------------------- 打包
    @app.post("/api/selections/<selection_id>/bundle")
    def request_bundle(selection_id: str):
        try:
            bundle = coord.request_bundle(selection_id)
        except KeyError:
            abort(404, description="未知选区")
        except ValueError as exc:
            # 未交齐 / 已失效等业务冲突统一 409，参数语义错误在创建选区时拦
            abort(409, description=str(exc))
        snap = coord.snapshot()
        bundle_snap = next(
            b for b in snap["bundles"] if b["bundle_id"] == bundle.bundle_id
        )
        return jsonify(bundle_snap), 202

    @app.get("/api/bundles/<bundle_id>/download")
    def download_bundle(bundle_id: str):
        bundle = coord.get_bundle(bundle_id)
        if bundle is None:
            abort(404, description="未知打包任务")
        if bundle.state != BUNDLE_READY:
            # 打包中 / 失败：绝不放行残包，前端据 description 展示原因
            abort(
                409,
                description=(
                    "打包失败，无法下载：" + (bundle.error or "未知错误")
                    if bundle.state == BUNDLE_FAILED
                    else "打包进行中，请稍候"
                ),
            )
        # 成品路径完全由服务端 id 推导，限制在数据目录内，禁止穿越
        safe_root = os.path.realpath(data_dir)
        real_target = os.path.realpath(bundle.output_path)
        if os.path.commonpath([safe_root, real_target]) != safe_root:
            abort(400)
        if not os.path.exists(real_target):
            abort(409, description="打包成品缺失，无法下载")
        return send_file(
            real_target,
            mimetype="application/zip",
            as_attachment=True,
            download_name=bundle.download_name,
        )

    # ---------------------------------------------------------- 健康检查
    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True, "time": time.time()})

    return app
