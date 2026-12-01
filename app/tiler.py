"""底图瓦片切割核心逻辑。

将任意尺寸的输入图片按 256x256 的网格切成 PNG 瓦片；
边缘瓦片按实际剩余尺寸裁切（因此右列 / 末行可能小于 256 像素）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from PIL import Image

TILE_SIZE = 256


@dataclass(frozen=True)
class TileSpec:
    """单个瓦片的几何描述（行列号与原图裁切框）。"""

    row: int
    col: int
    left: int
    upper: int
    right: int
    lower: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.lower - self.upper

    @property
    def tile_id(self) -> str:
        return f"r{self.row:04d}_c{self.col:04d}"

    @property
    def filename(self) -> str:
        return f"{self.tile_id}.png"


def build_grid(width: int, height: int, tile_size: int = TILE_SIZE) -> List[TileSpec]:
    """按行列顺序生成全部瓦片描述。

    列表索引即瓦片序号；顺序为行优先（同一行内按列递增）。
    边缘瓦片的 right/lower 不超过图片宽高，从而按实际尺寸裁切。
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"非法图片尺寸: {width}x{height}")

    specs: List[TileSpec] = []
    row = 0
    upper = 0
    while upper < height:
        lower = min(upper + tile_size, height)
        col = 0
        left = 0
        while left < width:
            right = min(left + tile_size, width)
            specs.append(
                TileSpec(
                    row=row,
                    col=col,
                    left=left,
                    upper=upper,
                    right=right,
                    lower=lower,
                )
            )
            left += tile_size
            col += 1
        upper += tile_size
        row += 1
    return specs


def cut_tile(image_path: str, spec: TileSpec, output_path: str) -> str:
    """按 spec 从原图裁切一张瓦片并保存为 PNG，返回输出路径。"""
    with Image.open(image_path) as im:
        im.load()
        box = (spec.left, spec.upper, spec.right, spec.lower)
        with im.crop(box) as tile:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            tile.save(output_path, format="PNG")
    return output_path
