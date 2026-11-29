"""按趟读原图：帧列表、按趟坐标取区域。"""
import functools
import os
import re
import bisect
from pathlib import Path

import cv2
import numpy as np

from . import io
from .coords import W, H


def list_frames(src):
    """返回 {帧号: 路径}，帧号取文件名里的数字。"""
    out = {}
    for name in os.listdir(src):
        stem, ext = os.path.splitext(name)
        if ext.lower() == '.jpg' and stem.isdigit():
            out[int(stem)] = os.path.join(src, name)
    return dict(sorted(out.items()))


def list_panels(src):
    out = {}
    for name in os.listdir(src):
        m = re.fullmatch(r'panel_(\d+)\.jpg', name, re.IGNORECASE)
        if m:
            n = int(m.group(1))
            if n < 1 or n in out:
                raise ValueError(f'重复或无效的长图编号: {name}')
            out[n] = os.path.join(src, name)
    return dict(sorted(out.items()))


def _jpeg_size(path):
    """只读取 JPEG 帧头，避免初始化时解码所有长图。"""
    with open(path, 'rb') as f:
        if f.read(2) != b'\xff\xd8':
            raise ValueError(f'不是 JPEG: {path}')
        while True:
            byte = f.read(1)
            if not byte:
                break
            if byte != b'\xff':
                continue
            marker = f.read(1)
            while marker == b'\xff':
                marker = f.read(1)
            if not marker or marker in (b'\xd9', b'\xda'):
                break
            if marker == b'\x00' or marker == b'\x01' or b'\xd0' <= marker <= b'\xd7':
                continue
            size = int.from_bytes(f.read(2), 'big')
            if size < 2:
                break
            if marker in (b'\xc0', b'\xc1', b'\xc2', b'\xc3', b'\xc5', b'\xc6', b'\xc7',
                          b'\xc9', b'\xca', b'\xcb', b'\xcd', b'\xce', b'\xcf'):
                header = f.read(5)
                if len(header) == 5:
                    return int.from_bytes(header[3:5], 'big'), int.from_bytes(header[1:3], 'big')
                break
            f.seek(size - 2, 1)
    raise ValueError(f'无法读取 JPEG 尺寸: {path}')


class Trip:
    """一趟原图。区域读取用趟坐标（时间顺序、不翻转）。缺帧的位置补 0。"""

    def __init__(self, src, cache=24):
        self.src = str(src)
        raw, panels = list_frames(self.src), list_panels(self.src)
        if raw and panels:
            raise ValueError(f'目录同时包含原始帧和长图: {src}')
        self.kind = 'panels' if panels else 'raw'
        self.panels = panels
        if panels:
            if list(panels) != list(range(1, len(panels) + 1)):
                raise ValueError('长图编号必须从 1 开始连续')
            self.spans = []
            x = 0
            for path in panels.values():
                w, h = _jpeg_size(path)
                if h != H or w <= 0:
                    raise ValueError(f'长图尺寸不对: {path} {(w, h)}')
                self.spans.append((x, x + w, path))
                x += w
            self.width = x
            self.n = (x + W - 1) // W
            self._ends = [span[1] for span in self.spans]
            self.frames = {f: self.spans[bisect.bisect_right(self._ends, (f - 1) * W)][2]
                           for f in range(1, self.n + 1)}
            self._read_panel = functools.lru_cache(maxsize=min(max(1, cache), 8))(io.imread)
            self._read = self._read_frame
        else:
            self.frames = raw
            if not raw:
                raise FileNotFoundError(f'没有帧: {src}')
            self.n = max(raw)
            self.width = self.n * W
            self._read = functools.lru_cache(maxsize=cache)(self._read_frame)

    @classmethod
    def from_id(cls, trip, **kw):
        meta = io.read_json(io.trip_dir(trip) / 'trip.json')
        return cls(io.resolve_path(meta['src_dir']), **kw)

    def _read_frame(self, f):
        if self.kind == 'panels':
            if f < 1 or f > self.n:
                return None
            return self._copy_raw((f - 1) * W, f * W, 0, H)
        p = self.frames.get(f)
        if p is None:
            return None
        im = io.imread(p)
        if im.shape != (H, W):
            raise ValueError(f'帧尺寸不对: {p} {im.shape}')
        return im

    def frame(self, f):
        return self._read(f)

    def _copy_raw(self, x0, x1, y0, y1):
        h, w = y1 - y0, x1 - x0
        out = np.zeros((h, w), np.uint8)
        ya, yb = max(y0, 0), min(y1, H)
        if ya >= yb:
            return out
        dy = ya - y0
        xa = max(x0, 0)
        xb = min(x1, self.width)
        while xa < xb:
            if self.kind == 'panels':
                start, end, path = self.spans[bisect.bisect_right(self._ends, xa)]
                stop = min(xb, end)
                im = self._read_panel(path)
                if im.shape != (H, end - start):
                    raise ValueError(f'长图尺寸不对: {path} {im.shape}')
                out[dy:dy + yb - ya, xa - x0:stop - x0] = im[ya:yb, xa - start:stop - start]
                xa = stop
                continue
            f = xa // W + 1
            c0 = xa % W
            c1 = min(W, c0 + (xb - xa))
            im = self._read(f)
            if im is not None:
                out[dy:dy + (yb - ya), xa - x0: xa - x0 + (c1 - c0)] = im[ya:yb, c0:c1]
            xa += c1 - c0
        return out

    def region(self, x0, x1, y0=0, y1=H, step=1):
        """取趟坐标 [x0, x1) × [y0, y1) 的区域，step>1 时按步长缩小（区域平均）。越界补 0。"""
        x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
        step = max(1, int(step))
        h, w = y1 - y0, x1 - x0
        if h <= 0 or w <= 0:
            return np.zeros((max(0, h), max(0, w)), np.uint8)
        if step == 1:
            return self._copy_raw(x0, x1, y0, y1)
        dw, dh = max(1, w // step), max(1, h // step)
        if w * h <= 4_000_000 or dw <= 1:
            out = self._copy_raw(x0, x1, y0, y1)
            return cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
        # 大跨度降采样：按目标列分块边读边缩写入目标缓冲，降低内存峰值
        dst = np.zeros((dh, dw), np.uint8)
        chunk_dw = max(1, W // step)
        for j0 in range(0, dw, chunk_dw):
            j1 = min(dw, j0 + chunk_dw)
            sx0 = x0 + (j0 * w) // dw
            sx1 = x0 + (j1 * w) // dw
            if sx1 <= sx0:
                sx1 = sx0 + 1
            chunk = self._copy_raw(sx0, sx1, y0, y1)
            dst[:, j0:j1] = cv2.resize(chunk, (j1 - j0, dh), interpolation=cv2.INTER_AREA)
        return dst

    def strip(self, f0, f1, step):
        """帧 f0..f1（含）按时间顺序拼成的缩小条带，缺帧补 0。"""
        w, h = W // step, H // step
        out = np.zeros((h, w * (f1 - f0 + 1)), np.uint8)
        for k, f in enumerate(range(f0, f1 + 1)):
            im = self._read(f)
            if im is not None:
                out[:, k * w:(k + 1) * w] = im if step == 1 else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        return out
