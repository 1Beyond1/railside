"""v0.1.2 桌面便携版、轻量 ONNX 推理、无模板分割可视化与工作区/文件选择接口回归测试。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fixtures.two_trips import make_project
from railside import cli, desktop, io, match, segment
from railside.app import jobs, server
from railside.app.server import create_app
from railside.coords import H, W


def test_io_frozen_root_cli_command_and_set_data_dir(tmp_path, monkeypatch):
    fake_exe = tmp_path / 'portable' / 'Railside.exe'
    fake_exe.parent.mkdir(parents=True)
    monkeypatch.setattr(sys, 'executable', str(fake_exe))
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.delenv('RAILSIDE_ROOT', raising=False)

    assert io._default_root() == fake_exe.parent.resolve()
    assert io.cli_command('ingest', tmp_path) == [str(fake_exe), '--cli', 'ingest', str(tmp_path)]

    data_dir = tmp_path / 'custom_data'
    data_dir.mkdir()
    monkeypatch.setattr(io, 'DATA', io.DATA)
    monkeypatch.setattr(io, 'MID', io.MID)
    monkeypatch.setattr(io, 'OUT', io.OUT)
    io.set_data_dir(data_dir)
    assert io.DATA == data_dir.resolve()
    assert io.MID == data_dir.resolve() / '中间'
    assert io.OUT == data_dir.resolve() / '成品'

    monkeypatch.setattr(sys, 'stdout', None)
    io.emit({'ok': True})


def test_desktop_entrypoint_dispatch(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'main', lambda argv=None: seen.append(list(argv)))
    desktop.main([])
    desktop.main(['--cli', 'ingest', 'camImg', '--trip', 'T09'])
    desktop.main(['demo', '--force'])
    assert seen == [
        ['app', '--open'],
        ['ingest', 'camImg', '--trip', 'T09'],
        ['demo', '--force'],
    ]


def test_match_cls_aliases_and_no_cross_axle_confusion():
    assert match._cls_matches('AXLE_BLIND', 'AXLE_END')
    assert match._cls_matches('AXLE_SPEED', 'AXLE_END')
    assert match._cls_matches('AXLE_GROUND', 'AXLE_END')
    assert match._cls_matches('LINKAGE', 'LINK')
    assert match._cls_matches('BOLT', 'BOLT')
    assert not match._cls_matches('AXLE_BLIND', 'AXLE_SPEED')
    assert not match._cls_matches('DAMPER', 'BOLT')


def test_decode_yolo_seg_and_onnx_segment_without_ultralytics(tmp_path, monkeypatch):
    # 验证 _decode_yolo_seg 对标准 YOLO-seg 输出形状的掩膜与框解码
    size, nm, nc, n_anc = 64, 4, 2, 16
    out0 = np.zeros((4 + nc + nm, n_anc), np.float32)
    out0[:4, 3] = [32.0, 32.0, 24.0, 24.0]  # cx, cy, w, h
    out0[4 + 1, 3] = 0.91                    # cls=1 高置信度
    out0[4 + nc:, 3] = [1.0, 0.0, 0.0, 0.0]
    out1 = np.zeros((nm, 16, 16), np.float32)
    out1[0, 5:11, 5:11] = 8.0                # sigmoid(8) ≈ 1，仅掩膜中心高亮
    ms, cids, cs = segment._decode_yolo_seg(out0, out1, conf=0.5, cls_ids=[1], size=size)
    assert len(cs) == 1 and cids == [1] and cs[0] == pytest.approx(0.91, abs=1e-4)
    assert ms.shape == (1, size, size) and ms[0, 30, 30] and not ms[0, 2, 2]

    # 验证 .onnx 分支可在完全不导入 ultralytics 的环境下跑通 run_segment
    root = make_project(tmp_path, monkeypatch)
    src = root / '数据' / '原始' / 'T09' / 'camImg'
    src.mkdir(parents=True)
    img = np.full((H, W), 80, np.uint8)
    for f in (1, 2):
        io.imwrite(src / f'{f}.jpg', img, quality=85)
    io.write_json(io.trip_dir('T09') / 'trip.json', {'trip': 'T09', 'src_dir': str(src)})
    io.write_json(io.trip_dir('T09') / 'manifest.json', {
        'trip': 'T09', 'train_x0': 0, 'train_x1': 256, 'head_x': 0, 'frame_h': 256, 'train_panels': []
    })
    onnx_file = root / 'models' / 'demo.onnx'
    onnx_file.parent.mkdir(parents=True)
    onnx_file.write_bytes(b'dummy-onnx')

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path

        def get_inputs(self):
            return [SimpleNamespace(name='images', shape=[1, 3, 256, 256])]

        def get_outputs(self):
            return [SimpleNamespace(shape=[1, 4 + 2 + 4, 16]), SimpleNamespace(shape=[1, 4, 16, 16])]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={'names': "{0: 'BOLT', 1: 'DAMPER'}"})

        def run(self, _outputs, feed):
            b = next(iter(feed.values())).shape[0]
            o0 = np.zeros((b, 10, 16), np.float32)
            o1 = np.zeros((b, 4, 16, 16), np.float32)
            o0[0, :4, 0] = [128.0, 128.0, 40.0, 40.0]
            o0[0, 4 + 1, 0] = 0.88
            o0[0, 6:, 0] = [1.0, 0.0, 0.0, 0.0]
            o1[0, 0, 6:10, 6:10] = 8.0
            return o0, o1

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(InferenceSession=FakeSession))
    res = segment.run_segment(SimpleNamespace(
        trip='T09', weights=str(onnx_file), imgsz=256, conf=0.5, x0=None, x1=None, out=None, device='auto'
    ))
    assert res['dets'] >= 1
    seg_out = io.read_json(io.trip_dir('T09') / 'seg.json')
    assert seg_out['model']['names'] == ['BOLT', 'DAMPER']
    assert seg_out['dets'][0]['cls'] == 'DAMPER'


def test_seg_only_overlay_detail_and_crop_without_template(tmp_path, monkeypatch):
    root = tmp_path / 'seg_proj'
    monkeypatch.setattr(io, 'ROOT', root)
    monkeypatch.setattr(io, 'DATA', root / '数据')
    monkeypatch.setattr(io, 'MID', root / '数据' / '中间')
    monkeypatch.setattr(io, 'OUT', root / '数据' / '成品')
    src = root / 'camImg'
    src.mkdir(parents=True)
    io.imwrite(src / '1.jpg', np.full((H, W), 110, np.uint8), quality=85)
    io.write_json(io.MID / 'T08' / 'trip.json', {'trip': 'T08', 'src_dir': str(src)})
    io.write_json(io.MID / 'T08' / 'manifest.json', {
        'trip': 'T08', 'train_x0': 0, 'train_x1': W, 'head_x': 0, 'frame_h': H, 'train_panels': []
    })
    io.write_json(io.MID / 'T08' / 'seg.json', {
        'trip': 'T08',
        'dets': [{
            'cls': 'AXLE_BLIND', 'scale': 4, 'score': 0.92,
            'bbox_xy': [300, 1200, 620, 1520],
            'poly_xy': [[300, 1200], [620, 1200], [620, 1520], [300, 1520]],
        }],
    })

    c = TestClient(create_app())
    ov = c.get('/api/trips/T08/overlay').json()
    assert ov['source'] == 'seg' and len(ov['boxes']) == 1
    b = ov['boxes'][0]
    assert b['code'] == 'SEG-0001' and b['type_name'] == '盲盖轴' and b['poly']
    det = c.get('/api/trips/T08/parts/SEG-0001').json()
    assert det['instance']['found_by'] == 'seg' and det['crops'] == {'template': False, 'trip': True}
    crop_res = c.get('/api/trips/T08/parts/SEG-0001/crop.jpg?side=trip')
    assert crop_res.status_code == 200 and crop_res.content[:2] == b'\xff\xd8'


def test_workspace_demo_and_native_picker_security(tmp_path, monkeypatch):
    root = make_project(tmp_path, monkeypatch)
    outside_onnx = tmp_path / 'external_yolo.onnx'
    outside_onnx.write_bytes(b'onnx')
    trip_parent = tmp_path / 'T77'
    cam = trip_parent / 'camImg'
    cam.mkdir(parents=True)
    io.imwrite(cam / '1.jpg', np.full((H, W), 90, np.uint8), quality=85)

    alt_data = tmp_path / 'teacher_data'
    (alt_data / '中间' / 'T55').mkdir(parents=True)
    io.write_json(alt_data / '中间' / 'T55' / 'manifest.json', {
        'trip': 'T55', 'train_x0': 0, 'train_x1': W, 'head_x': 0, 'frame_h': H, 'train_panels': []
    })

    started = []

    class FakeJob:
        def __init__(self, kind, step, argv, trip, meta=None):
            self.payload = {'id': f'{kind}-1', 'step': step, 'argv': argv, 'trip': trip, 'meta': meta, 'status': 'running'}
            started.append(self.payload)

        def view(self):
            return self.payload

    monkeypatch.setattr(jobs, 'start', lambda kind, step, argv, trip, meta=None: FakeJob(kind, step, argv, trip, meta))

    def fake_pick(kind, _init=None):
        if kind == 'src':
            return str(trip_parent)
        if kind == 'weights':
            return str(outside_onnx)
        if kind == 'data_dir':
            return str(alt_data)
        return ''

    monkeypatch.setattr(server, '_pick_dialog', fake_pick)

    c = TestClient(create_app())
    ws0 = c.get('/api/workspace').json()
    assert ws0['templates'] == ['v1']

    # 通过原生选择框选原图父目录：自动落进 camImg/ 并推断趟号 T77
    p_src = c.post('/api/pick', json={'kind': 'src'}).json()
    assert Path(p_src['path']).resolve() == cam.resolve() and p_src['suggested_trip'] == 'T77'

    # 未通过原生选择框的目录外权重仍被拒绝；通过原生选择框选中的目录外权重允许放行
    assert c.post('/api/run', json={'src': str(cam), 'trip': 'T77', 'weights': str(outside_onnx)}).status_code == 400
    p_w = c.post('/api/pick', json={'kind': 'weights'}).json()
    assert Path(p_w['path']).resolve() == outside_onnx.resolve()
    r_run = c.post('/api/run', json={'src': p_src['path'], 'trip': 'T77', 'weights': p_w['path']})
    assert r_run.status_code == 200 and started[-1]['trip'] == 'T77'

    # 一键合成演示
    r_demo = c.post('/api/demo', json={'force': True})
    assert r_demo.status_code == 200 and started[-1]['step'] == 'demo' and started[-1]['argv'] == ['--force']

    # 切换工作区数据目录
    ws1 = c.post('/api/workspace', json={'data_dir': str(alt_data)}).json()
    assert Path(ws1['data_dir']) == alt_data.resolve()
    assert [t['trip'] for t in ws1['trips']] == ['T55']

    # 非回环地址严禁弹出本机文件选择框
    monkeypatch.setenv('RAILSIDE_APP_TOKEN', 'tok')
    c_remote = TestClient(create_app(host='0.0.0.0'))
    assert c_remote.post('/api/pick', json={'kind': 'src'}, headers={'X-Railside-Token': 'tok'}).status_code == 403


def test_cross_workspace_resolve_path_and_auto_discovery(tmp_path, monkeypatch):
    # 模拟软件位于 app_root，但数据在外部 ext_data（类似切换工作区或拷贝老数据目录）
    app_root = tmp_path / 'app_root'
    app_root.mkdir()
    monkeypatch.setattr(io, 'ROOT', app_root)

    ext_data = tmp_path / 'ext_data'
    raw_dir = ext_data / '原始' / '列车（2）' / 'camImg'
    raw_dir.mkdir(parents=True)
    for f in (1, 2):
        io.imwrite(raw_dir / f'{f}.jpg', np.full((H, W), 100, np.uint8), quality=85)

    # 嵌套 数据/数据 误解压目录也应自动解开并发现模板与原始帧
    nested_wrap = tmp_path / 'accidental_nest'
    (nested_wrap / '数据' / '成品' / '模板' / 'v2').mkdir(parents=True)
    io.write_json(nested_wrap / '数据' / '成品' / '模板' / 'v2' / 'template.json', {
        'version': 'v2', 'trip': 'T01', 'head_x': 0, 'anchors': [], 'parts': [],
    })
    (nested_wrap / '数据' / 'models').mkdir(parents=True)
    (nested_wrap / '数据' / 'models' / 'seg.onnx').write_bytes(b'onnx')

    c = TestClient(create_app())
    ws_nested = c.post('/api/workspace', json={'data_dir': str(nested_wrap)}).json()
    assert Path(ws_nested['data_dir']) == (nested_wrap / '数据').resolve()
    assert ws_nested['templates'] == ['v2']
    assert any(m.endswith('seg.onnx') for m in ws_nested['models'])

    # 切换到 ext_data 后，相对 `数据/原始/...` 的 trip.json 与已发现未处理目录都能正确工作
    io.write_json(ext_data / '中间' / 'T02' / 'trip.json', {
        'trip': 'T02', 'src_dir': '数据/原始/列车（2）/camImg',
    })
    io.write_json(ext_data / '中间' / 'T02' / 'manifest.json', {
        'trip': 'T02', 'train_x0': 0, 'train_x1': 2 * W, 'head_x': 0, 'frame_h': H, 'train_panels': [],
    })
    io.write_json(ext_data / '中间' / 'T02' / 'seg.json', {
        'trip': 'T02', 'dets': [{'cls': 'BOLT', 'score': 0.9, 'bbox_xy': [100, 100, 160, 160]}],
    })
    # 再放一个尚未处理的目录（含全角括号命名）
    new_raw = ext_data / '原始' / 'ZXB（3）' / 'camImg'
    new_raw.mkdir(parents=True)
    io.imwrite(new_raw / '1.jpg', np.full((H, W), 95, np.uint8), quality=85)

    ws_ext = c.post('/api/workspace', json={'data_dir': str(ext_data)}).json()
    by_name = {r['name']: r for r in ws_ext['raw_sources']}
    assert by_name['列车（2）']['processed_trip'] == 'T02' and by_name['列车（2）']['n_frames'] == 2
    assert by_name['ZXB（3）']['processed_trip'] is None and by_name['ZXB（3）']['suggested_trip'] == 'ZXB_3'

    # 跨工作区也能正常读取原图裁局部图（不再报 FileNotFoundError: app_root/数据/原始/...）
    crop_res = c.get('/api/trips/T02/parts/SEG-0001/crop.jpg?side=trip')
    assert crop_res.status_code == 200 and crop_res.content[:2] == b'\xff\xd8'
