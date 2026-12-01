"""选区 ZIP 打包：逐片读片校验 -> 临时文件压缩 -> 完整性测试 -> 原子落盘。

任何一步失败都抛 :class:`PackageError`，并保证现场只留下 *没有* 最终 ZIP
（残包以 ``.part`` 临时文件存在，失败即删），调用方据此只能下载到完整包。
"""

from __future__ import annotations

import os
import zipfile
from typing import Iterable, Mapping

from PIL import Image


class PackageError(Exception):
    """读片或压缩失败；此时不得提供任何下载。"""


def _remove_quiet(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def build_zip(
    entries: Iterable[Mapping[str, object]], output_path: str
) -> str:
    """把选区瓦片打成一个 ZIP。

    :param entries: 每项含 ``filename``（包内按行列命名的文件名）、
        ``path``（服务端瓦片绝对路径）、``width`` / ``height``（网格规格尺寸）。
        顺序即 ZIP 内条目顺序（行优先）。
    :param output_path: 最终 ZIP 路径；先写 ``output_path + ".part"``，
        全部成功后原子替换。
    :raises PackageError: 瓦片缺失 / 读片失败 / 尺寸不符 / 压缩或校验失败。
    """
    entry_list = list(entries)
    if not entry_list:
        raise PackageError("选区为空，无可打包瓦片")

    part_path = output_path + ".part"
    _remove_quiet(part_path)
    try:
        # 1. 逐片读片校验：文件存在、Pillow 可解码、尺寸与网格规格一致
        for entry in entry_list:
            tile_path = str(entry["path"])
            filename = str(entry["filename"])
            if not os.path.isfile(tile_path):
                raise PackageError(f"瓦片缺失，读片失败：{filename}")
            try:
                with Image.open(tile_path) as im:
                    # verify() 只校验不解码，之后必须重新打开才能 load/取尺寸
                    im.verify()
                with Image.open(tile_path) as im:
                    im.load()
                    actual = im.size
                expected = (int(entry["width"]), int(entry["height"]))
                if actual != expected:
                    raise PackageError(
                        f"瓦片 {filename} 尺寸不符：实际 {actual[0]}x{actual[1]}，"
                        f"预期 {expected[0]}x{expected[1]}"
                    )
            except PackageError:
                raise
            except Exception as exc:  # Pillow 抛出的各类解码错误
                raise PackageError(f"瓦片 {filename} 读片失败：{exc}") from exc

        # 2. 压缩到同级临时文件，避免半成品被当成成品下载
        try:
            with zipfile.ZipFile(part_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for entry in entry_list:
                    zf.write(str(entry["path"]), arcname=str(entry["filename"]))

            # 3. 压缩包完整性测试 + 条目一致性核对
            try:
                with zipfile.ZipFile(part_path) as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        raise PackageError(f"压缩包完整性校验失败：{bad}")
                    actual_names = zf.namelist()
            except PackageError:
                raise
            except Exception as exc:
                raise PackageError(f"压缩包校验失败：{exc}") from exc

            expected_names = [str(e["filename"]) for e in entry_list]
            if actual_names != expected_names:
                raise PackageError(
                    f"压缩包条目与选区不一致：{actual_names} != {expected_names}"
                )

            os.replace(part_path, output_path)
        except PackageError:
            raise
        except Exception as exc:
            raise PackageError(f"压缩失败：{exc}") from exc
    finally:
        # 成功时 .part 已被 os.replace 移走；失败时负责清理残包
        _remove_quiet(part_path)

    return output_path
