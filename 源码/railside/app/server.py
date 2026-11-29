"""FastAPI 路由。接口一览见同目录 README.md。出错一律返回 {"error": "..."}。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hmac
import ipaddress
import os
from pathlib import Path
import re
import sys

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import data, dzi, jobs
from .. import io

STATIC = Path(__file__).parent / 'static'
TILE_CACHE = {'Cache-Control': 'public, max-age=86400'}
ALLOWED_WEIGHT_EXTS = {'.pt', '.onnx'}
_PICK_POOL = ThreadPoolExecutor(max_workers=1)


class Unauthorized(Exception):
    pass


class Forbidden(Exception):
    pass


def is_loopback_host(host: str) -> bool:
    h = (host or '').strip().lower().strip('[]')
    if h in ('localhost', '127.0.0.1', '::1'):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _is_unc_path(raw: str) -> bool:
    s = (raw or '').strip().strip('"').strip("'")
    return s.startswith('\\\\') or s.startswith('//')


def _allowed_models_dirs() -> list[Path]:
    dirs = []
    env_dirs = (os.environ.get('RAILSIDE_MODELS_DIR') or '').strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            if part.strip():
                dirs.append(Path(part.strip()).expanduser().resolve())
    dirs.append((io.ROOT / 'models').resolve())
    data_models = (io.DATA / 'models').resolve()
    if data_models not in dirs:
        dirs.append(data_models)
    return dirs


def _validate_weights(raw: str, picked_weights: set[Path] | None = None) -> str:
    if _is_unc_path(raw):
        raise data.BadRequest('分割权重路径不允许使用网络共享/UNC 路径')
    s = raw.strip().strip('"').strip("'")
    wp = Path(s)
    wp = wp if wp.is_absolute() else io.resolve_path(wp)
    if wp.suffix.lower() not in ALLOWED_WEIGHT_EXTS:
        raise data.BadRequest(f'分割权重仅支持 .pt 或 .onnx 文件：{wp.name}')
    rp = wp.resolve()
    allowed = _allowed_models_dirs()
    in_picked = picked_weights is not None and rp in picked_weights
    if not in_picked and not any(rp.is_relative_to(d) for d in allowed):
        raise data.BadRequest(f'分割权重必须位于允许的模型目录内（models/ 或 RAILSIDE_MODELS_DIR）：{wp}')
    if not rp.is_file():
        raise data.BadRequest(f'分割权重文件不存在：{wp}')
    return str(rp)


def _clear_caches():
    data._read.cache_clear()
    data._crop.cache_clear()
    dzi._pyramid.cache_clear()
    dzi._reader.cache_clear()


def _list_templates() -> list[str]:
    tpl_root = io.OUT / '模板'
    if not tpl_root.is_dir():
        return []
    vers = [p.name for p in tpl_root.glob('v*') if re.fullmatch(r'v\d+', p.name) and (p / 'template.json').is_file()]
    return sorted(vers, key=lambda v: int(v[1:]), reverse=True)


def _maybe_unwrap_nested_data():
    """若用户解压时误把 `数据/` 多套了一层（`数据/数据/成品` 或 `数据/数据/中间`），自动切换进去。"""
    nested = io.DATA / '数据'
    if not nested.is_dir():
        return
    has_cur = _list_templates() or any(io.MID.glob('*/manifest.json'))
    has_nested = (nested / '成品' / '模板').is_dir() or any((nested / '中间').glob('*/manifest.json'))
    if not has_cur and has_nested:
        io.set_data_dir(nested)


def _list_models() -> list[str]:
    found: dict[Path, str] = {}
    roots = [io.ROOT / 'models']
    if (io.DATA / 'models').resolve() != (io.ROOT / 'models').resolve():
        roots.append(io.DATA / 'models')
    for mdir in roots:
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ALLOWED_WEIGHT_EXTS:
                continue
            rp = p.resolve()
            if rp in found:
                continue
            try:
                found[rp] = p.relative_to(io.ROOT).as_posix()
            except ValueError:
                found[rp] = str(rp)
    return sorted(found.values(), key=lambda s: (0 if s.lower().endswith('.onnx') else 1, s.lower()))


_SKIP_SCAN = {
    '中间', '成品', 'models', '主数据', '_internal', '源码', 'docs', 'build', 'dist',
    'dzi', 'parts', '预览', 'static', '__pycache__',
}


def _count_numeric_jpg(p: Path) -> int:
    try:
        return sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() == '.jpg' and f.stem.isdigit())
    except OSError:
        return 0


def _has_numeric_jpg(p: Path) -> bool:
    try:
        return any(f.is_file() and f.suffix.lower() == '.jpg' and f.stem.isdigit() for f in p.iterdir())
    except OSError:
        return False


def _source_info(p: Path) -> dict:
    from ..frames import list_frames, list_panels
    try:
        raw, panels = list_frames(p), list_panels(p)
        if raw and panels:
            return {}
        if raw:
            return {'kind': 'raw', 'n_frames': len(raw), 'n_labels': 0}
        if panels:
            count = 0
            for path in panels.values():
                label = Path(path).with_suffix('.json')
                if label.is_file():
                    try:
                        count += sum(s.get('shape_type') == 'polygon' for s in io.read_json(label).get('shapes', []))
                    except (OSError, ValueError):
                        pass
            return {'kind': 'panels', 'n_frames': len(panels), 'n_labels': count}
    except (OSError, ValueError):
        pass
    return {}


def _sanitize_trip_id(raw: str) -> str:
    # 将全角括号/字符转半角后再清洗为 [A-Za-z0-9_-]
    tr = str.maketrans('０１２３４５６７８９（）－＿　', '0123456789()__ ')
    s = re.sub(r'[^A-Za-z0-9_-]+', '_', (raw or '').translate(tr))
    s = re.sub(r'_+', '_', s).strip('_-')
    return s[:32]


def _suggest_trip(src_dir: Path) -> str:
    cand = src_dir.parent.name if src_dir.name.lower() == 'camimg' and src_dir.parent else src_dir.name
    if data.TRIP_RE.fullmatch(cand or ''):
        return cand
    return _sanitize_trip_id(cand)


def _discover_raw_sources(max_depth: int = 3) -> list[dict]:
    """自动扫描 DATA（尤其是 `原始/`）及桌面软件同级目录下的原始相机帧文件夹（含 1.jpg..N.jpg）。"""
    processed: dict[Path, str] = {}
    if io.MID.is_dir():
        for mp in io.MID.glob('*/trip.json'):
            tj = data.load(mp)
            if tj and tj.get('src_dir'):
                try:
                    processed[io.resolve_path(tj['src_dir']).resolve()] = mp.parent.name
                except OSError:
                    pass

    roots: list[tuple[Path, int]] = [(io.DATA / '原始', max_depth), (io.DATA, max_depth)]
    if getattr(sys, 'frozen', False):
        roots.append((io.ROOT, 2))
    elif (io.ROOT / '原始').is_dir():
        roots.append((io.ROOT / '原始', max_depth))

    seen_dirs: set[Path] = set()
    found: list[dict] = []
    used_ids: set[str] = set()

    def _walk(cur: Path, depth: int):
        try:
            rp = cur.resolve()
        except OSError:
            return
        if rp in seen_dirs or not cur.is_dir():
            return
        if depth < max_depth and (cur.name.startswith('.') or cur.name in _SKIP_SCAN):
            return
        seen_dirs.add(rp)
        source = _source_info(cur)
        if source:
            base_id = processed.get(rp) or _suggest_trip(cur) or 'T01'
            sid = base_id
            if sid not in processed.values():
                k = 2
                while sid in used_ids:
                    suffix = f'_{k}'
                    sid = base_id[: 32 - len(suffix)] + suffix
                    k += 1
            used_ids.add(sid)
            found.append({
                'path': str(rp),
                'name': rp.parent.name if rp.name.lower() == 'camimg' and rp.parent else rp.name,
                **source,
                'suggested_trip': sid,
                'processed_trip': processed.get(rp),
            })
            return
        if depth <= 0:
            return
        try:
            children = sorted(c for c in cur.iterdir() if c.is_dir())
        except OSError:
            return
        for c in children:
            if c.name.startswith('.') or c.name in _SKIP_SCAN:
                continue
            _walk(c, depth - 1)

    for base, dmax in roots:
        if not base.is_dir():
            continue
        if base == io.DATA:
            try:
                for c in sorted(base.iterdir()):
                    if c.is_dir() and not c.name.startswith('.') and c.name not in _SKIP_SCAN:
                        _walk(c, dmax - 1)
            except OSError:
                pass
        else:
            _walk(base, dmax)

    return found


def _workspace_info() -> dict:
    _maybe_unwrap_nested_data()
    return {
        'root': str(io.ROOT),
        'data_dir': str(io.DATA),
        'frozen': bool(getattr(sys, 'frozen', False)),
        'templates': _list_templates(),
        'models': _list_models(),
        'raw_sources': _discover_raw_sources(),
        'trips': data.list_trips(),
    }


def _pick_dialog_tk(kind: str, initial_dir: str | None = None) -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        try:
            root.attributes('-topmost', True)
        except tk.TclError:
            pass
        if kind == 'weights':
            chosen = filedialog.askopenfilename(
                parent=root,
                title='选择分割模型权重（.onnx / .pt）',
                initialdir=initial_dir or str(io.ROOT),
                filetypes=[('模型权重 (*.onnx, *.pt)', '*.onnx *.pt'),
                           ('ONNX 模型 (*.onnx)', '*.onnx'),
                           ('PyTorch 权重 (*.pt)', '*.pt'),
                           ('所有文件', '*.*')],
            )
        else:
            title = '选择工作区数据目录（包含 中间/ 与 成品/）' if kind == 'data_dir' else '选择原图目录（含数字帧或 panel 长图）'
            chosen = filedialog.askdirectory(parent=root, title=title, initialdir=initial_dir or str(io.ROOT))
        return chosen or ''
    finally:
        root.destroy()


def _pick_dialog(kind: str, initial_dir: str | None = None) -> str:
    return _PICK_POOL.submit(_pick_dialog_tk, kind, initial_dir).result()


class RunReq(BaseModel):
    src: str
    trip: str
    weights: str | None = None
    template: str | None = None


class AgentReq(BaseModel):
    trip: str
    message: str


class WorkspaceReq(BaseModel):
    data_dir: str


class DemoReq(BaseModel):
    force: bool = True


class PickReq(BaseModel):
    kind: str


def _err(status):
    def handler(_req: Request, exc: Exception):
        return JSONResponse({'error': str(exc)}, status_code=status)
    return handler


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    jobs.shutdown()


def create_app(host: str = '127.0.0.1', token: str | None = None):
    is_local = is_loopback_host(host)
    expected_token = (token if token is not None else (os.environ.get('RAILSIDE_APP_TOKEN') or '')).strip()

    def _check_write_auth(request: Request):
        if is_local and not expected_token:
            return
        if not is_local and not expected_token:
            raise Forbidden('非回环地址监听未配置 RAILSIDE_APP_TOKEN，已禁止写操作；请设置环境变量 RAILSIDE_APP_TOKEN 后重启')
        auth = request.headers.get('authorization') or ''
        supplied = ''
        if auth.lower().startswith('bearer '):
            supplied = auth[7:].strip()
        if not supplied:
            supplied = (request.headers.get('x-railside-token') or '').strip()
        if not supplied or not hmac.compare_digest(supplied, expected_token):
            raise Unauthorized('需要有效的访问令牌（Authorization: Bearer 或 X-Railside-Token）')

    app = FastAPI(title='railside 走行部侧面巡检', docs_url='/api/docs', redoc_url=None,
                  openapi_url='/api/openapi.json', lifespan=_lifespan)
    picked_weights: set[Path] = set()
    app.add_exception_handler(data.BadRequest, _err(400))
    app.add_exception_handler(Unauthorized, _err(401))
    app.add_exception_handler(Forbidden, _err(403))
    app.add_exception_handler(data.NotFound, _err(404))
    app.add_exception_handler(dzi.TileMissing, _err(404))
    app.add_exception_handler(jobs.Conflict, _err(409))
    app.add_exception_handler(jobs.Unavailable, _err(501))

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})

    @app.get('/api/trips')
    def trips():
        return {'trips': data.list_trips()}

    @app.get('/api/trips/{trip}')
    def trip_info(trip: str):
        return data.trip_info(trip)

    @app.get('/api/trips/{trip}/summary')
    def summary(trip: str):
        return data.summary(trip)

    @app.get('/api/trips/{trip}/dzi.dzi')
    def dzi_xml(trip: str):
        data.check_trip(trip)
        return Response(dzi.pyramid(trip).dzi_xml(), media_type='application/xml')

    @app.get('/api/trips/{trip}/dzi_files/{level}/{tile}')
    def dzi_tile(trip: str, level: int, tile: str):
        data.check_trip(trip)
        try:
            col, row = (int(v) for v in tile.removesuffix('.jpg').split('_'))
        except ValueError:
            raise data.BadRequest(f'瓦片名应为 <列>_<行>.jpg：{tile}')
        return Response(dzi.tile_bytes(trip, level, col, row), media_type='image/jpeg', headers=TILE_CACHE)

    @app.get('/api/trips/{trip}/overview.jpg')
    def overview(trip: str, w: int = 2400, h: int = 64):
        data.check_trip(trip)
        w, h = min(max(w, 16), 8000), min(max(h, 8), 512)
        return Response(dzi.overview_bytes(trip, w, h), media_type='image/jpeg', headers=TILE_CACHE)

    @app.get('/api/trips/{trip}/overlay')
    def overlay(trip: str):
        return data.overlay(trip)

    @app.get('/api/trips/{trip}/alarms')
    def alarms(trip: str):
        return data.alarms(trip)

    @app.get('/api/trips/{trip}/parts/{code}')
    def part(trip: str, code: str):
        return data.part_detail(trip, code)

    @app.get('/api/trips/{trip}/parts/{code}/crop.jpg')
    def part_crop(trip: str, code: str, side: str = 'trip'):
        return Response(data.crop(trip, code, side), media_type='image/jpeg', headers=TILE_CACHE)

    @app.get('/api/trips/{trip}/foreign/{idx}/crop.jpg')
    def foreign_crop(trip: str, idx: int, side: str = 'trip'):
        return Response(data.foreign_crop(trip, idx, side), media_type='image/jpeg', headers=TILE_CACHE)

    @app.get('/api/jobs')
    def job_list():
        return {'jobs': [j.view(tail=40) for j in jobs.all_jobs()]}

    @app.get('/api/jobs/{job_id}')
    def job(job_id: str):
        j = jobs.get(job_id)
        if j is None:
            raise data.NotFound(f'没有任务 {job_id}')
        return j.view()

    @app.delete('/api/jobs/{job_id}')
    def cancel_job(job_id: str, request: Request):
        _check_write_auth(request)
        j = jobs.cancel(job_id)
        if j is None:
            raise data.NotFound(f'没有任务 {job_id}')
        return j.view()

    @app.post('/api/run')
    def run_trip(req: RunReq, request: Request):
        _check_write_auth(request)
        trip = req.trip.strip()
        if not data.TRIP_RE.match(trip):
            raise data.BadRequest(f'趟次号不合法：{trip!r}（如 T03）')
        if _is_unc_path(req.src):
            raise data.BadRequest('原图目录不允许使用网络共享/UNC 路径')
        src = Path(req.src.strip().strip('"').strip("'"))
        if not src.is_dir():
            raise data.BadRequest(f'原图目录不存在：{src}')
        template = (req.template or '').strip()  # 空：交给 railside run 取最新的模板
        if template and not data.TRIP_RE.fullmatch(template):
            raise data.BadRequest(f'模板版本不合法：{template!r}（如 v1）')
        weights_raw = (req.weights or '').strip().strip('"').strip("'")
        weights = _validate_weights(weights_raw, picked_weights) if weights_raw else ''
        argv = [str(src), '--trip', trip] + (['--template', template] if template else [])
        if weights:
            argv += ['--weights', weights]
        return jobs.start('run', 'run', argv, trip,
                          {'src': str(src), 'weights': weights or None, 'template': template or None}).view()

    @app.get('/api/workspace')
    def get_workspace():
        return _workspace_info()

    @app.post('/api/workspace')
    def set_workspace(req: WorkspaceReq, request: Request):
        _check_write_auth(request)
        if _is_unc_path(req.data_dir):
            raise data.BadRequest('工作区数据目录不允许使用网络共享/UNC 路径')
        p = Path(req.data_dir.strip().strip('"').strip("'"))
        if not p.is_dir():
            raise data.BadRequest(f'工作区数据目录不存在：{p}')
        io.set_data_dir(p)
        _clear_caches()
        return _workspace_info()

    @app.post('/api/demo')
    def start_demo(req: DemoReq, request: Request):
        _check_write_auth(request)
        argv = ['--force'] if req.force else []
        return jobs.start('run', 'demo', argv, 'DEMO', {'demo': True, 'force': req.force}).view()

    @app.post('/api/pick')
    def pick_path(req: PickReq, request: Request):
        _check_write_auth(request)
        if not is_local:
            raise Forbidden('非回环远程访问不支持弹出本机文件选择框，请直接填写本机路径')
        kind = (req.kind or '').strip()
        if kind not in ('src', 'weights', 'data_dir'):
            raise data.BadRequest(f'不支持的选择类型：{kind!r}')
        init = str(io.DATA if kind == 'data_dir' else (io.ROOT / 'models' if kind == 'weights' and (io.ROOT / 'models').is_dir() else io.ROOT))
        try:
            chosen = _pick_dialog(kind, init)
        except Exception as e:
            raise data.BadRequest(f'无法打开系统文件选择框：{e}')
        if not chosen:
            return {'cancelled': True, 'path': ''}
        if _is_unc_path(chosen):
            raise data.BadRequest('不允许选择网络共享/UNC 路径')
        rp = Path(chosen).resolve()
        if kind == 'weights':
            if rp.suffix.lower() not in ALLOWED_WEIGHT_EXTS:
                raise data.BadRequest(f'分割权重仅支持 .pt 或 .onnx 文件：{rp.name}')
            if not rp.is_file():
                raise data.BadRequest(f'分割权重文件不存在：{rp}')
            picked_weights.add(rp)
            return {'cancelled': False, 'path': str(rp)}
        if not rp.is_dir():
            raise data.BadRequest(f'所选目录不存在：{rp}')
        if kind == 'src':
            suggested_dir = rp
            if not _source_info(rp):
                children = [c for c in rp.iterdir() if c.is_dir() and _source_info(c)]
                if len(children) == 1:
                    suggested_dir = children[0].resolve()
            return {'cancelled': False, 'path': str(suggested_dir), 'suggested_trip': _suggest_trip(suggested_dir),
                    **_source_info(suggested_dir)}
        return {'cancelled': False, 'path': str(rp)}

    @app.post('/api/agent')
    def agent(req: AgentReq, request: Request):
        _check_write_auth(request)
        msg = req.message.strip()
        if not msg:
            raise data.BadRequest('消息是空的')
        data.check_trip(req.trip)
        return jobs.start('agent', 'agent', ['--trip', req.trip, '--message', msg], req.trip, {'message': msg}).view()

    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    return app

