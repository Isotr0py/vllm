# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Molmo3 inline grounding tag parser."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import pybase64 as base64
import regex as re

_TAGS = "points3d|pointsn|points|seg|tracks|box3d|camera"
_OPENERS = tuple(f"<{t}" for t in _TAGS.split("|"))
_TAG_RE = re.compile(
    rf"<(?P<tag>{_TAGS})\b(?P<attrs>[^<>]*?)(?:/>|>(?P<label>.*?)</(?P=tag)>)",
    re.DOTALL,
)
_OPEN_HEAD_RE = re.compile(rf"<(?:{_TAGS})(?=[\s/>])")
_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_PT_RE, _MASK_RE = re.compile(r"\{pt:([^}]+)\}"), re.compile(r"\{mask:([^}]+)\}")
_NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_FLOAT_RE = re.compile(_NUM)
_KV_FLOAT_RE = re.compile(rf"\b([A-Za-z_]\w*)\s*=\s*({_NUM})")


def _kv(body: str) -> dict[str, str]:
    ps = (item.partition("=") for item in body.split(","))
    return {k.strip(): v.strip() for k, sep, v in ps if sep}


def _rot6d(r6: Sequence[float]) -> list[list[float]]:
    def _u(v: Sequence[float], fb: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(x / n for x in v) if (n := math.hypot(*v)) > 1e-12 else fb

    b1 = _u(r6[:3], (1.0, 0.0, 0.0))
    dot = sum(x * y for x, y in zip(b1, r6[3:6]))
    b2 = _u([y - dot * x for x, y in zip(b1, r6[3:6])], (0.0, 1.0, 0.0))
    b3 = (
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    )
    return [[round(v, 6) for v in row] for row in (b1, b2, b3)]


def _tail_float(tail: str, keys: tuple[str, ...], idx: int) -> float | None:
    named = dict(_KV_FLOAT_RE.findall(tail))
    if (hit := next((named[k] for k in keys if k in named), None)) is not None:
        return float(hit)
    return float(nums[idx]) if (nums := _FLOAT_RE.findall(tail)) else None


def _parse_cameras(attrs: dict[str, str]) -> list[dict[str, Any]]:
    def _cam(src: dict[str, str], mm: int) -> dict[str, Any]:
        c: dict[str, Any] = {"mm_ix": int(float(src.get("mm_ix", str(mm))))}
        return c | {k: float(src[k]) for k in ("hfov", "vfov") if k in src}

    if "hfov" in attrs or "vfov" in attrs:
        return [_cam(attrs, 0)]
    cams: list[dict[str, Any]] = []
    for i, raw in enumerate(attrs.get("coords", "").split(";")):
        named = dict(_KV_FLOAT_RE.findall(raw))
        if "hfov" in named or "vfov" in named:
            cams.append(_cam(named, i))
        elif len(ns := [float(x) for x in _FLOAT_RE.findall(raw)]) >= 2:
            mm, hf, vf = (int(ns[0]), *ns[1:3]) if len(ns) >= 3 else (i, *ns[:2])
            cams.append({"mm_ix": mm, "hfov": hf, "vfov": vf})
    return cams


def _parse_tag_match(match: re.Match[str], gid: int) -> tuple[str, dict[str, Any]]:
    tag, lbl, raw_a = match["tag"], match["label"], match["attrs"] or ""
    attrs = {m[1]: m[2] if m[2] is not None else m[3] for m in _ATTR_RE.finditer(raw_a)}
    clean = (
        f'<{tag} id="{gid}"/>' if lbl is None else f'<{tag} id="{gid}">{lbl}</{tag}>'
    )
    elem: dict[str, Any] = {"type": tag, "label": lbl or attrs.get("alt") or None}
    elem |= {"grounding_id": gid, "confidence": 1.0}
    if tag == "camera":
        return clean, elem | {"cameras": _parse_cameras(attrs)}
    cs = attrs.get("coords", "")
    ms, pts, conf = list(_PT_RE.finditer(cs)), [], None
    for i, m in enumerate(ms):
        kv = _kv(m[1])
        c: dict[str, Any] = {"mm_ix": int(kv.get("mm", "0")), "x": float(kv["x"])}
        c["y"] = float(kv["y"])
        for s, d in (("xn", "x_norm"), ("yn", "y_norm"), ("t", "time")):
            if s in kv:
                c[d] = float(kv[s])
        conf = float(kv["c"]) if conf is None and "c" in kv else conf
        pts.append((c, cs[m.end() : ms[i + 1].start() if i + 1 < len(ms) else len(cs)]))
    elem["confidence"], coords = 1.0 if conf is None else conf, [p for p, _ in pts]
    if tag == "points":
        tp = "video_points" if any("time" in c for c in coords) else "points"
        elem.update(type=tp, coordinates=coords)
    elif tag == "points3d":
        ds = [_tail_float(t, ("depth", "d"), -1) for _, t in pts]
        for c, d in zip(coords, ds):
            if d is not None:
                c["depth"] = d
        elem.update(type="points_3d", coordinates=coords, depth=ds)
    elif tag == "pointsn":
        ns: list[list[float] | None] = []
        for c, (_, t) in zip(coords, pts):
            fs = _FLOAT_RE.findall(t)
            n = [float(x) for x in fs[-3:]] if len(fs) >= 3 else None
            ns.append(n)
            if n is not None:
                c["normal"] = n
        elem.update(type="points_normal", coordinates=coords, normals=ns)
    elif tag == "seg":
        kvs, b64 = [_kv(m[1]) for m in _MASK_RE.finditer(cs)], base64.urlsafe_b64decode
        ms_l = [
            {
                "mm_ix": int(k.get("mm", "0")),
                "size": [int(k["h"]), int(k["w"])],
                "counts": b64(k["rle"].encode()).decode(),
            }
            for k in kvs
        ]
        mc = next((float(k["c"]) for k in kvs if "c" in k), elem["confidence"])
        elem.update(type="segmentation", confidence=mc, masks=ms_l)
        if coords:
            elem["coordinates"] = coords
    elif tag == "tracks":
        for c, (_, t) in zip(coords, pts):
            if (v := _tail_float(t, ("object_id", "obj", "id"), 0)) is not None:
                c["object_id"] = int(v)
        elem.update(type="video_tracks", coordinates=coords)
    else:
        boxes, pend = [], []
        for i, (coord, tail) in enumerate(pts):
            pend.append(coord)
            nums = [float(x) for x in _FLOAT_RE.findall(tail)]
            if not nums and i < len(pts) - 1:
                continue
            box: dict[str, Any] = {"mm_ix": pend[-1]["mm_ix"], "center": pend[-1]}
            if len(pend) >= 2:
                box["reference_point"] = pend[-2]
            pend, ps = [], nums[1:] if len(nums) == 11 else nums
            if len(ps) >= 4:
                box["depth"], box["size"] = ps[0], ps[1:4]
                if rot := ps[4:]:
                    box["rotation"] = _rot6d(rot) if len(rot) == 6 else rot
            elif ps:
                box["params"] = ps
            boxes.append(box)
        elem.update(type="boxes_3d", boxes=boxes)
    return clean, elem


def parse_molmo3_grounding(text: str) -> dict[str, Any]:
    mm: list[dict[str, Any]] = []

    def _repl(m: re.Match[str]) -> str:
        clean, elem = _parse_tag_match(m, len(mm) + 1)
        mm.append(elem)
        return clean

    return {"text": _TAG_RE.sub(_repl, text), "multi_modal": mm}


def format_molmo3_grounding(text: str) -> str:
    p = parse_molmo3_grounding(text)
    return json.dumps(p, ensure_ascii=False) if p["multi_modal"] else text


class _Molmo3GroundingStream:
    def __init__(self) -> None:
        self._buf, self._next_id = "", 1

    def feed(self, text: str, finished: bool = False) -> str:
        buf, self._buf, out, pos = self._buf + text, "", [], 0
        while (lt := buf.find("<", pos)) != -1:
            out.append(buf[pos:lt])
            pos = lt
            if (m := _TAG_RE.match(buf, pos)) is not None:
                clean, elem = _parse_tag_match(m, self._next_id)
                self._next_id += 1
                doc = {"text": clean, "multi_modal": [elem]}
                out.append(json.dumps(doc, ensure_ascii=False))
                pos = m.end()
                continue
            tail = buf[pos:]
            if finished:
                return "".join((*out, tail))
            head = _OPEN_HEAD_RE.match(tail)
            pend = any(op.startswith(tail) for op in _OPENERS)
            if not pend and head is not None:
                nxt, gt = tail.find("<", head.end()), tail.find(">", head.end())
                pend = nxt == -1 or (gt != -1 and nxt > gt)
            if pend:
                self._buf = tail
                return "".join(out)
            out.append("<")
            pos += 1
        return "".join((*out, buf[pos:]))
