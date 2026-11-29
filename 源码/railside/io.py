"""读写工具：非 ASCII 路径的图片读写、带版本信息的 JSON、项目路径。"""
import datetime
import functools
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

def _default_root():
    env_root = os.environ.get('RAILSIDE_ROOT')
    if env_root:
        return Path(env_root)
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


ROOT = _default_root()
DATA = Path(os.environ['RAILSIDE_DATA']) if os.environ.get('RAILSIDE_DATA') else ROOT / '数据'
MID = DATA / '中间'
OUT = DATA / '成品'


def set_data_dir(data_dir):
    """切换当前进程的数据根目录（数据/），并同步 MID、OUT 与 RAILSIDE_DATA。"""
    global DATA, MID, OUT
    p = Path(data_dir).expanduser().resolve()
    DATA = p
    MID = p / '中间'
    OUT = p / '成品'
    os.environ['RAILSIDE_DATA'] = str(p)
    return p


def cli_command(*argv):
    """子进程调用 railside CLI 的命令列表（兼容 PyInstaller 冻结运行与源码解释器）。"""
    strs = [str(a) for a in argv]
    if getattr(sys, 'frozen', False):
        return [sys.executable, '--cli', *strs]
    return [sys.executable, '-m', 'railside.cli', *strs]


def resolve_path(path):
    """解析可能含 `数据/...` 前缀的相对路径：优先 ROOT，其次回退到当前切换后的 DATA 目录。"""
    p = Path(path)
    if p.is_absolute():
        return p
    cand = ROOT / p
    if cand.exists():
        return cand
    parts = p.parts
    if len(parts) >= 2 and parts[0] == '数据':
        alt = DATA.joinpath(*parts[1:])
        if alt.exists():
            return alt
        alt2 = DATA.parent.joinpath(*parts)
        if alt2.exists():
            return alt2
    alt_data = DATA / p
    return alt_data if alt_data.exists() else cand
JPEG_MAX = 65500
TRIP_RE = re.compile(r'^[A-Za-z0-9_-]{1,32}$')
_replace_lock = threading.Lock()


def imread(path, flags=cv2.IMREAD_GRAYSCALE):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)
    if im is None:
        raise IOError(f'读不了: {path}')
    return im


def imwrite(path, im, quality=92):
    """写图片；JPG 超过 65500 px 时自动改存 PNG。返回实际路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in ('.jpg', '.jpeg') and max(im.shape[:2]) > JPEG_MAX:
        path, ext = path.with_suffix('.png'), '.png'
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in ('.jpg', '.jpeg') else []
    ok, buf = cv2.imencode(ext, np.ascontiguousarray(im), params)
    if not ok:
        raise IOError(f'编码失败: {path}')
    buf.tofile(str(path))
    return path


@functools.lru_cache(maxsize=1)
def code_ver():
    """当前代码的 git commit；工作区有未提交改动时加 -dirty。"""
    try:
        h = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', '源码'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return h + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def _atomic_replace(tmp, dst, retries=8, delay=0.02):
    """原子替换目标文件；Windows 上短暂占用时做有限次重试。"""
    with _replace_lock:
        for attempt in range(retries):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(delay * (attempt + 1))


def write_json(path, obj):
    """写 JSON，自动带 code_ver、created_at。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {**obj, 'code_ver': code_ver(), 'created_at': now()}
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jsonable), encoding='utf-8')
        _atomic_replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


def emit(summary):
    """结束时在 stdout 打一行 JSON 摘要。"""
    if sys.stdout is None:
        return
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass
    print(json.dumps(summary, ensure_ascii=False, default=_jsonable), flush=True)


def rel(path):
    """项目内路径转成相对项目根的 posix 字符串，项目外的原样返回。"""
    p = Path(os.path.abspath(path))  # 不解析链接：worktree 里的 数据/ 是 junction
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def is_valid_trip(trip):
    """判断趟次号是否合法（1–32 位字母、数字、-、_）。"""
    return isinstance(trip, str) and bool(TRIP_RE.fullmatch(trip))


def validate_trip(trip):
    """校验趟次号；不合法抛 ValueError。"""
    if not is_valid_trip(trip):
        raise ValueError(f'趟次号不合法：{trip!r}（只许 1–32 位字母、数字、- 和 _）')
    return trip


def trip_dir(trip):
    validate_trip(trip)
    base = MID.resolve()
    p = MID / trip
    rp = p.resolve()
    try:
        rp.relative_to(base)
    except ValueError:
        raise ValueError(f'趟次路径越界：{trip!r}') from None
    if rp == base:
        raise ValueError(f'趟次路径越界：{trip!r}')
    return p
