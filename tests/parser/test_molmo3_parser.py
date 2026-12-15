# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import numpy as np
import pytest

import vllm.model_executor.models.molmo3_grounding as mg
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.molmo3 import parse_molmo3_grounding as parse_g
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.molmo3_reasoning_parser import Molmo3ReasoningParser
from vllm.tokenizers import get_tokenizer


@pytest.fixture(scope="module")
def molmo3_tokenizer():
    return get_tokenizer("allenai/Molmo3-4B")


def _pt(x=50.0, y=25.0, **kw) -> str:
    d = {"x": x, "y": y, "x_norm": 0.25, "y_norm": 0.125, "confidence": 0.95, **kw}
    return mg.format_point_text(d)


def test_parse_molmo3_grounding_tags():
    p0, p1 = _pt(10, 20, image_index=0), _pt(30, 40, image_index=1)
    v0, v1 = _pt(timestamp=0.5), _pt(timestamp=1.0)
    b0, b1 = _pt(510, 40), _pt(302, 201)

    d = parse_g(f'<points coords="{p0}1; {p1}2">cups</points>')
    assert d["text"] == '<points id="1">cups</points>'
    assert [c["mm_ix"] for c in d["multi_modal"][0]["coordinates"]] == [0, 1]

    dv = parse_g(f'<points coords="{v0}1; {v1}2">p</points>')
    assert dv["multi_modal"][0]["type"] == "video_points"
    assert [c["time"] for c in dv["multi_modal"][0]["coordinates"]] == [0.5, 1.0]

    dt = parse_g(f'<tracks coords="{v0} 1; {v1} 2">t</tracks>')
    assert [c["object_id"] for c in dt["multi_modal"][0]["coordinates"]] == [1, 2]
    assert parse_g(f'<points3d coords="{p0} 1 0.83">c</points3d>')["multi_modal"][0][
        "depth"
    ] == pytest.approx([0.83])
    dn = parse_g(f'<pointsn coords="{p0} 1 0.07 -0.49 -0.87">t</pointsn>')
    assert dn["multi_modal"][0]["normals"] == [[0.07, -0.49, -0.87]]

    b_s = f'<box3d coords="{b0}{b1} 1.25 0.12 0.1 0.12 1 0 0 0 1 0">m</box3d>'
    box = parse_g(b_s)["multi_modal"][0]["boxes"][0]
    assert box["depth"] == pytest.approx(1.25) and box["reference_point"]["x"] == 510.0
    assert box["rotation"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    dc = parse_g('<camera coords="hfov=60.0 vfov=45.0"/>')
    assert dc["multi_modal"][0]["cameras"] == [{"mm_ix": 0, "hfov": 60.0, "vfov": 45.0}]

    mask = np.random.default_rng(123).random((48, 64)) > 0.45
    rle = mg.encode_rle_mask(mask)
    assert any(ch in rle["counts"] for ch in "<>;\\")
    mp = mg.format_mask_text({**rle, "confidence": 0.91})
    ds = parse_g(f'<seg coords="{_pt(32, 24)}{mp}1">cat</seg>')
    assert ds["multi_modal"][0]["type"] == "segmentation"
    assert np.array_equal(mg.decode_rle_mask(ds["multi_modal"][0]["masks"][0]), mask)
    plain = "A mug where x < 5 and <b>bold</b>."
    assert parse_g(plain) == {"text": plain, "multi_modal": []}


def test_molmo3_reasoning_parser(molmo3_tokenizer):
    tok = molmo3_tokenizer
    rp_cls = ReasoningParserManager.get_reasoning_parser("molmo3")
    pcls = ParserManager.get_parser(reasoning_parser_name="molmo3", tokenizer=tok)
    assert rp_cls is Molmo3ReasoningParser and pcls is not None
    msg = [{"role": "user", "content": "hi"}]
    req = ChatCompletionRequest.model_validate({"model": "m3", "messages": msg})
    plain = "A cat where x < 5 and <b>bold</b>."
    single = f'<points coords="{_pt(10, 20)}1">cat</points>'
    r, content, tools = pcls(tok).parse(single, req)
    assert r is None and tools == [] and content is not None
    expected = json.loads(content)
    assert expected["text"] == '<points id="1">cat</points>'
    assert pcls(tok).parse(plain, req) == (None, plain, [])

    def _stream(text: str, pids: list[int] | None) -> str:
        sp, out = pcls(tok), []
        for i, ch in enumerate(text):
            ids = tok.encode(ch, add_special_tokens=False)
            d = sp.parse_delta(ch, ids, req, pids, finished=i == len(text) - 1)
            if d and d.content:
                out.append(d.content)
        return "".join(out)

    assert json.loads(_stream(single, [1, 2])) == expected
    assert _stream(plain, None) == plain
    multi = _stream(f'A {single} and <camera coords="hfov=60 vfov=45"/>.', [1])
    assert multi.startswith("A ") and '"grounding_id": 2' in multi
    part, sp = f'<points coords="{_pt(10, 20)}1">cat', pcls(tok)
    pids = tok.encode(part, add_special_tokens=False)
    assert sp.parse_delta(part, pids, req, [1], finished=False) is None
    fin = sp.parse_delta("", [], req, [1], finished=True)
    assert fin and fin.content == part
