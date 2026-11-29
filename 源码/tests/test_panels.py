import json
from types import SimpleNamespace

import numpy as np

from railside import frames, io, pipeline, stitch
from railside.app import data, server


def test_panel_spans_and_annotation(tmp_path, monkeypatch):
    monkeypatch.setattr(frames, 'W', 4)
    monkeypatch.setattr(frames, 'H', 4)
    for n, arr in [(1, np.full((4, 6), 40, np.uint8)), (2, np.full((4, 3), 180, np.uint8))]:
        io.imwrite(tmp_path / f'panel_{n:02}.jpg', arr)
    (tmp_path / 'panel_02.json').write_text(json.dumps({'shapes': [
        {'label': '螺栓', 'shape_type': 'polygon', 'points': [[0, 0], [2, 0], [2, 2]]}
    ]}, ensure_ascii=False), encoding='utf-8')
    trip = frames.Trip(tmp_path)
    assert (trip.kind, trip.n, trip.width) == ('panels', 3, 9)
    assert trip.frame(2)[0].tolist() == [40, 40, 180, 180]
    assert trip.frame(3)[0].tolist() == [180, 0, 0, 0]
    assert trip._read_panel.cache_info().maxsize <= 8
    manifest = {'train_panels': [{'car': 1, 'x0': 0, 'x1': 6}, {'car': 2, 'x0': 6, 'x1': 9}]}
    stitch.import_panel_annotations(trip, manifest, tmp_path)
    part = io.read_json(tmp_path / 'annotations.json')['parts'][0]
    assert part['poly_xy'] == [[6, 0], [8, 0], [8, 2]]
    assert (part['car'], part['type']) == (2, 'BOLT')
    assert server._source_info(tmp_path)['n_labels'] == 1


def test_alignment_rejects_different_car_count(tmp_path, monkeypatch):
    monkeypatch.setattr(io, 'trip_dir', lambda _: tmp_path)
    monkeypatch.setattr(pipeline, '_template', lambda *_: ('v1', {'train_panels': [{}]}))
    io.write_json(tmp_path / 'manifest.json', {'train_panels': [{}, {}]})
    assert '不一致' in pipeline.prereq('align', 'T01', 'v1')
