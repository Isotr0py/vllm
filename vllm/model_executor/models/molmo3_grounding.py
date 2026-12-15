# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Molmo3 pointing and segmentation grounding head, ModelState, and decoders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pybase64 as base64
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.transformers_utils.configs.molmo3 import Molmo3Config
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SMALL_VALUE = -1_000_000.0
MASK_EDGES = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_M1 = ("x_norm", "subpatch_hidden", "subpatch_conv", "mask_affinity")
_M2 = ("patch_k", "patch_q", "subpatch_loc_k", "subpatch_q", "loc_q", "mask_q")
_M3 = ("build_subpatch_embeddings", "build_location_embeddings")
GROUNDING_WEIGHT_PREFIXES = tuple(f"model.{k}." for k in (*_M1, *_M2, *_M3))


def _lin(m: nn.Linear, x: Tensor) -> Tensor:
    return m(x.to(m.weight.dtype))


def _dot(k: Tensor, q: Tensor) -> Tensor:
    return (k.float() @ q.float()) / math.sqrt(q.shape[-1])


def _to_2d(feat: Tensor, gh: int, gw: int, dtype: torch.dtype) -> Tensor:
    b, n, d = feat.shape
    return feat.to(dtype).reshape(b * (n // (gh * gw)), gh, gw, d).permute(0, 3, 1, 2)


def apply_pointer_rope(x: Tensor, pos: Tensor, theta: float) -> Tensor:
    d, xf = x.shape[-1], x.float()
    ar = torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
    freqs = pos.float()[..., None] / (theta**ar)
    emb, (x1, x2) = torch.cat((freqs, freqs), dim=-1), xf.chunk(2, dim=-1)
    return (xf * emb.cos() + torch.cat((-x2, x1), dim=-1) * emb.sin()).to(x.dtype)


class Molmo3MlpMerge(nn.Module):
    def __init__(self, in1: int, in2: int, hidden: int, out: int) -> None:
        super().__init__()
        self.w_in1 = nn.Linear(in1, hidden * 2, bias=False)
        self.w_in2 = nn.Linear(in2, hidden * 2, bias=False)
        self.w_out = nn.Linear(hidden, out)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        x, gate = (self.w_in1(x1) + self.w_in2(x2)).chunk(2, dim=-1)
        return self.w_out(x * F.silu(gate))


class Molmo3SubpatchConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, 1)
        self.conv = nn.Conv2d(out_dim, out_dim, kernel, padding=kernel // 2)

    def forward(self, feat: Tensor, gh: int, gw: int) -> Tensor:
        x = _to_2d(feat, gh, gw, self.proj.weight.dtype)
        y = self.conv(F.gelu(self.proj(x))).permute(0, 2, 3, 1)
        return y.reshape(*feat.shape[:2], -1)


class Molmo3MaskAffinity(nn.Module):
    def __init__(self, in_dim: int, n_locs: int) -> None:
        super().__init__()
        self.upscale = int(round(math.sqrt(n_locs)))
        self.conv = nn.Conv2d(in_dim, len(MASK_EDGES) * n_locs, 3, padding=1)

    def forward(self, feat: Tensor, gh: int, gw: int) -> Tensor:
        x = _to_2d(feat, gh, gw, self.conv.weight.dtype)
        return F.pixel_shuffle(self.conv(x), self.upscale)


def diffuse_mask(mask: Tensor, weights: Tensor, steps: int) -> Tensor:
    h, w, bw = mask.shape[-2], mask.shape[-1], torch.tanh(weights) / len(MASK_EDGES)
    for _ in range(steps):
        pad, delta = F.pad(mask, (1, 1, 1, 1), mode="replicate"), torch.zeros_like(mask)
        for i, (dy, dx) in enumerate(MASK_EDGES):
            sh = pad[..., 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            delta += bw[:, i : i + 1] * (sh - mask)
        mask = mask + delta
    return mask


def encode_rle_mask(mask: np.ndarray) -> dict[str, Any]:
    h, w = mask.shape
    flat = np.asarray(mask, dtype=bool).reshape(-1, order="F")
    idx = np.concatenate([[0], np.flatnonzero(flat[1:] != flat[:-1]) + 1, [flat.size]])
    runs = ([0] if flat.size and flat[0] else []) + np.diff(idx).tolist()
    chars: list[str] = []
    for i, x in enumerate(runs):
        x, more = int(x) - (int(runs[i - 2]) if i > 2 else 0), True
        while more:
            c, x = x & 0x1F, x >> 5
            more = x != -1 if c & 0x10 else x != 0
            chars.append(chr((c | 0x20 if more else c) + 48))
    return {"size": [int(h), int(w)], "counts": "".join(chars)}


def decode_rle_mask(rle: Mapping[str, Any]) -> np.ndarray:
    h, w, s = int(rle["size"][0]), int(rle["size"][1]), str(rle["counts"])
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x, more, p, k = x | ((c & 0x1F) << (5 * k)), bool(c & 0x20), p + 1, k + 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        counts.append(x + (counts[-2] if len(counts) > 2 else 0))
    flat, pos = np.zeros(h * w, dtype=bool), 0
    for i, c in enumerate(counts):
        flat[pos : pos + c], pos = i % 2 == 1, pos + c
    return flat.reshape((h, w), order="F")


@dataclass
class GroundingMediaFeatures:
    vit_features: Tensor
    key_features: Tensor
    diffusion_weights: Tensor
    image_features: Tensor
    token_pooling: Tensor
    image_grid: tuple[int, ...]
    original_size: tuple[int, ...]
    timestamps: list[float] | None = None
    is_video: bool = False
    mapping_shape: tuple[int, int] = (0, 0)
    inverse: dict[int, tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if self.is_video or self.image_grid[2] <= 0:
            return
        lh, lw, gh, gw = self.image_grid
        pool = int(round(math.sqrt(self.token_pooling.shape[1])))
        m = self.token_pooling[lh * lw :].reshape(gh, gw, pool, pool)
        m = m.permute(0, 2, 1, 3).reshape(gh * pool, gw * pool)
        m = m[: int((~(m == -1).all(1)).sum()), : int((~(m == -1).all(0)).sum())]
        self.mapping_shape = (int(m.shape[0]), int(m.shape[1]))
        vals = m.reshape(-1).tolist()
        self.inverse = {v: divmod(i, m.shape[1]) for i, v in enumerate(vals) if v >= 0}


_Media = GroundingMediaFeatures


def _find_media(
    items: Sequence[_Media], idx: int, *, clamp: bool = False
) -> tuple[int, _Media, int] | None:
    off = 0
    for i, m in enumerate(items):
        if idx < off + len(m.token_pooling) or (clamp and i == len(items) - 1):
            return i, m, off
        off += len(m.token_pooling)
    return None


def decode_point_triple(
    triple: tuple[int, int, int], items: Sequence[_Media], loc_sz: int, g: int, c: float
) -> dict[str, Any] | None:
    patch, sub, loc = map(int, triple)
    if not items or patch < 0 or (hit := _find_media(items, patch)) is None:
        return None
    img_idx, m, off = hit
    tp = m.token_pooling
    if not (0 <= sub < tp.shape[1]) or (vp := int(tp[patch - off, sub])) < 0:
        return None
    dx, dy = (loc // loc_sz + 0.5) / loc_sz, (loc % loc_sz + 0.5) / loc_sz
    ts: float | None = None
    if m.is_video:
        frame, rem = divmod(vp, g * g)
        y, x = divmod(rem, g)
        xn, yn, tl = (x + dx) / g, (y + dy) / g, m.timestamps
        ts = float(tl[frame]) if tl and frame < len(tl) else 0.0
    elif (rc := (m.inverse or {}).get(vp)) is not None:
        xn, yn = (rc[1] + dx) / m.mapping_shape[1], (rc[0] + dy) / m.mapping_shape[0]
    else:
        return None
    w, h = m.original_size
    out: dict[str, Any] = {"x": float(xn * w), "y": float(yn * h), "timestamp": ts}
    out.update(x_norm=float(xn), y_norm=float(yn), image_index=img_idx)
    return out | {"confidence": float(c)}


def decode_segmentation_mask(
    scores: Tensor, anchor: int, items: Sequence[_Media], loc_sz: int, conf: float
) -> dict[str, Any] | None:
    if not items or items[0].is_video:
        return None
    hit = _find_media(items, anchor, clamp=True)
    assert hit is not None
    img_idx, m, off = hit
    (lh, lw, gh, gw), (ph, pw), (w, h) = m.image_grid, m.mapping_shape, m.original_size
    pool, r, lo = int(round(math.sqrt(m.token_pooling.shape[1]))), loc_sz, off + lh * lw
    sc = scores[lo : lo + gh * gw, : pool * pool].float()
    sc = sc.reshape(gh, gw, pool, pool, r, r).permute(0, 2, 4, 1, 3, 5)
    sc = sc.reshape(gh * pool * r, gw * pool * r)[: ph * r, : pw * r]
    sc = F.interpolate(sc[None, None], (h, w), mode="bilinear", align_corners=False)
    rle = encode_rle_mask((sc[0, 0] > 0.5).cpu().numpy())
    return {**rle, "image_index": img_idx, "confidence": float(conf)}


def format_point_text(pt: Mapping[str, Any]) -> str:
    mm = int(pt.get("image_index", pt.get("mm_ix", 0)))
    ps = [f"mm={mm}", f"x={round(float(pt['x']), 2)}", f"y={round(float(pt['y']), 2)}"]
    opt = (("x_norm", "xn", 4), ("y_norm", "yn", 4), ("timestamp", "t", 3))
    for k, tag, n in (*opt, ("confidence", "c", 4)):
        if pt.get(k) is not None:
            ps.append(f"{tag}={round(float(pt[k]), n)}")
    return "{pt:" + ",".join(ps) + "}"


def format_mask_text(mask: Mapping[str, Any]) -> str:
    h, w = int(mask["size"][0]), int(mask["size"][1])
    b64 = base64.urlsafe_b64encode(str(mask["counts"]).encode("ascii")).decode("ascii")
    mm = int(mask.get("image_index", mask.get("mm_ix", 0)))
    ps = [f"mm={mm}", f"h={h}", f"w={w}"]
    if mask.get("confidence") is not None:
        ps.append(f"c={round(float(mask['confidence']), 4)}")
    return "{mask:" + ",".join([*ps, f"rle={b64}"]) + "}"


@dataclass
class GroundingRequestState:
    keys: tuple[Tensor, ...] | None = None
    media_items: list[_Media] = field(default_factory=list)
    point_labels: Tensor | None = None
    list_started: bool = False
    list_point_count: int = 0
    last_patch_token: int | None = None
    first_no_point: float | None = None
    pos_offset: int = 0
    last_image_position: int = -1
    history: dict[int, tuple[int, Tensor]] = field(default_factory=dict)

    def drop_media_tensors(self) -> None:
        self.keys = self.point_labels = self.last_patch_token = None
        self.media_items.clear()
        self.list_started, self.pos_offset, self.last_image_position = False, 0, -1


_State = GroundingRequestState


class Molmo3GroundingHead(nn.Module):
    """Molmo3 pointing and segmentation head (26 checkpoint weights)."""

    def __init__(self, cfg: Molmo3Config) -> None:
        super().__init__()
        self.config, d = cfg, cfg.text_config.hidden_size
        n_v = len(cfg.adapter_config.vision_feature_layer)
        d_vit = cfg.vision_config.hidden_size * n_v
        sub, (q, s, l_dim) = cfg.subpatch_hidden_size, cfg.point_query_dims
        n_locs = self.n_locations = cfg.subpatch_location_size**2
        self.x_norm = RMSNorm(d, eps=cfg.text_config.rms_norm_eps)
        self.subpatch_hidden = nn.Linear(d_vit, sub)
        self.subpatch_conv = Molmo3SubpatchConv(d_vit, sub, cfg.subpatch_conv_kernel)
        self.mask_affinity = Molmo3MaskAffinity(d_vit, n_locs)
        self.patch_k, self.patch_q = nn.Linear(d, q), nn.Linear(d, q)
        self.subpatch_loc_k = Molmo3MlpMerge(sub, d, sub * 2, s + l_dim * n_locs)
        self.subpatch_q, self.loc_q = nn.Linear(d, s), nn.Linear(d, n_locs)
        self.mask_q = nn.Linear(d, q + s + l_dim)
        self.build_subpatch_embeddings = nn.Linear(sub, d)
        self.build_location_embeddings = nn.Embedding(n_locs, d)
        ts = (cfg.point_patch_id, cfg.point_subpatch_id, cfg.point_loc_id)
        all_t = (*ts, cfg.seg_mask_id, cfg.center_patch_id)
        self.grounding_token_ids = [t for t in all_t if t is not None]
        pt = (cfg.point_patch_id, cfg.center_patch_id)
        self.patch_token_ids = tuple(t for t in pt if t is not None)

    @torch.no_grad()
    def extract_batch(
        self,
        out: tuple[Tensor, Tensor, Tensor],
        inp: Mapping[str, Any],
        n_pooled: Tensor,
        video_ts: Any = None,
    ) -> list[_Media]:
        feats, vit_feats, raster = out
        g, raw_tp = self.config.vision_config.grid_size, inp["token_pooling"]
        comp = _lin(self.subpatch_hidden, vit_feats)
        conv = self.subpatch_conv(raster, g, g)[0]
        diff = self.mask_affinity(raster, g, g)
        grids, orig_sz = inp.get("image_grids"), inp["original_sizes"]
        is_video, res, p0, q0, c0 = grids is None, [], 0, 0, 0
        counts = zip(n_pooled.tolist(), inp["num_crops"].tolist())
        for i, (nq, nc) in enumerate(counts):
            np_i, tp = nc * g * g, raw_tp[q0 : q0 + nq]
            ci = conv[p0 : p0 + np_i][tp.to(conv.device, torch.long).clamp_min(0)]
            ci = ci * (tp >= 0).to(ci.device, ci.dtype)[..., None]
            gr = tuple(map(int, grids[i].tolist())) if grids is not None else (0,) * 4
            sz = tuple(map(int, orig_sz[i].tolist())) if orig_sz is not None else (0, 0)
            ts = None
            if isinstance(video_ts, Tensor) and video_ts.ndim == 1:
                ts = video_ts[c0 : c0 + nc].tolist()
            elif video_ts is not None and i < len(video_ts):
                t = video_ts[i]
                ts = t.tolist() if isinstance(t, Tensor) else list(t)
            c_i, d_i = comp[q0 : q0 + nq], diff[c0 : c0 + nc]
            k_i, f_i = c_i + ci.to(c_i.device, c_i.dtype), feats[q0 : q0 + nq]
            res.append(
                _Media(c_i, k_i, d_i, f_i, tp.cpu().long(), gr, sz, ts, is_video)
            )
            p0, q0, c0 = p0 + np_i, q0 + nq, c0 + nc
        return res

    @torch.no_grad()
    def prime_media(
        self, st: _State, ids: Tensor, pre_norm: Tensor, media: _Media, last_pos: int
    ) -> None:
        cfg, dev = self.config, pre_norm.device
        is_high, n = ids == cfg.image_patch_id, len(media.token_pooling)
        if st.point_labels is None:
            st.point_labels = torch.full((6,), -1, dtype=torch.long, device=dev)
        loc_pos = (torch.cumsum(is_high.long(), dim=0) - 1).clamp_min(0)
        pos_ids = loc_pos + st.pos_offset
        if loc_pos.numel():
            st.pos_offset += int(loc_pos[-1]) + 1
        st.last_image_position = max(st.last_image_position, last_pos)
        xn = self.x_norm(pre_norm)
        pk = apply_pointer_rope(_lin(self.patch_k, xn), pos_ids, cfg.pointer_rope_theta)
        pkm = (media.token_pooling.to(dev) >= 0) & is_high[:, None]
        md = self.subpatch_loc_k.w_out.weight.dtype
        keys = self.subpatch_loc_k(media.key_features.to(dev, md), xn[:, None].to(md))
        s_d, l_d = cfg.point_query_dims[1], cfg.point_query_dims[2]
        sk, lk = keys.split([s_d, l_d * self.n_locations], dim=-1)
        nk = (pk, sk, lk.reshape(n, -1, self.n_locations, l_d), pkm, pos_ids)
        st.media_items.append(media)
        st.keys = (
            nk if st.keys is None else tuple(torch.cat(p) for p in zip(st.keys, nk))
        )

    @torch.no_grad()
    def resolve_patch(self, st: _State, logits: Tensor, tok: int) -> bool:
        cfg, pl = self.config, st.point_labels
        assert pl is not None
        st.last_patch_token, logits, eop = tok, logits.clone(), logits.shape[-1] - 1
        if tok == cfg.center_patch_id:
            ix = int(logits[:-1].argmax())
        else:
            np_p = float(torch.softmax(logits.float(), dim=-1)[-1])
            st.first_no_point = np_p if st.first_no_point is None else st.first_no_point
            if not (tok == cfg.point_patch_id and st.list_started):
                sl = -1 if 1.0 - np_p > cfg.presence_threshold else slice(-1)
                logits[sl] = SMALL_VALUE
            ix = int(logits.argmax())
        if tok == cfg.point_patch_id:
            st.list_started = ix != eop
            if ix != eop:
                pl[4] = ix
        if ix == eop:
            pl[:], pl[-1] = 0, -1
            return True
        pl[0], pl[-1] = ix, 1
        return False

    @torch.no_grad()
    def step(
        self, st: _State, h_2d: Tensor, tok: int
    ) -> tuple[bool, bool, tuple[int, int, int] | None, Tensor | None]:
        cfg = self.config
        assert st.point_labels is not None and st.keys is not None
        pl, (pk, sk, lk, pkm, pos_ids) = st.point_labels, st.keys
        h, chosen = self.x_norm(h_2d)[0], int(pl[0].clamp_min(0))
        if tok in self.patch_token_ids:
            rot = pos_ids[int(pl[4].clamp_min(0))]
            q = apply_pointer_rope(_lin(self.patch_q, h), rot, cfg.pointer_rope_theta)
            logits = F.pad(torch.where(pkm.any(-1), _dot(pk, q), SMALL_VALUE), (0, 1))
            return self.resolve_patch(st, logits, tok), False, None, None
        if tok == cfg.point_subpatch_id:
            logits = _dot(sk[chosen], _lin(self.subpatch_q, h))
            pl[1] = int(torch.where(pkm[chosen], logits, SMALL_VALUE).argmax())
            return False, False, None, None
        if tok == cfg.point_loc_id:
            pl[2] = int(_lin(self.loc_q, h).argmax())
            t = (int(pl[0]), int(pl[1]), int(pl[2]))
            return False, st.last_patch_token == cfg.center_patch_id, t, None
        if tok != cfg.seg_mask_id:
            return False, False, None, None
        mq = _lin(self.mask_q, h).float()
        tq, vq, lq = mq.split(cfg.point_query_dims, dim=-1)
        tq = apply_pointer_rope(tq, pos_ids[chosen], cfg.pointer_rope_theta)
        s2 = torch.einsum("d,psd->ps", vq, sk.float()) / math.sqrt(vq.shape[-1])
        s3 = torch.einsum("d,psld->psl", lq, lk.float()) / math.sqrt(lq.shape[-1])
        sc = _dot(pk, tq)[:, None, None] + s2[..., None] + s3
        if steps := cfg.mask_diffusion_steps:
            g, r, s0 = cfg.vision_config.grid_size, cfg.subpatch_location_size, 0
            for m in st.media_items:
                e0, nc = s0 + len(m.token_pooling), m.diffusion_weights.shape[0]
                p = m.token_pooling.to(sc.device, torch.long)
                keep, ras = p >= 0, sc.new_zeros(nc * g * g, self.n_locations)
                ras[p[keep]] = sc[s0:e0][keep]
                x = ras.reshape(nc, g, g, r, r).permute(0, 1, 3, 2, 4)
                w = m.diffusion_weights.to(x.device, x.dtype)
                x = diffuse_mask(x.reshape(nc, 1, g * r, g * r), w, steps)
                x = x.reshape(nc, g, r, g, r).permute(0, 1, 3, 2, 4)
                sc[s0:e0][keep], s0 = x.reshape(nc * g * g, -1)[p[keep]], e0
        return False, False, None, torch.where(pkm[..., None], torch.sigmoid(sc), -1.0)

    @torch.no_grad()
    def constrain(
        self, tok: int, row: Tensor, eop: bool = False, forbid_center: bool = False
    ) -> None:
        cfg, fi = self.config, torch.finfo(row.dtype)
        small, large = max(SMALL_VALUE, float(fi.min) / 2), min(1e5, float(fi.max) / 2)
        if cfg.corresponding_patch_id is not None:
            row[cfg.corresponding_patch_id] = small
        if tok in self.patch_token_ids:
            kept = None if eop else row[self.grounding_token_ids].clone()
            if kept is not None:
                row.fill_(small)
            row[self.grounding_token_ids] = small if kept is None else kept
        elif tok == cfg.point_subpatch_id and cfg.point_loc_id is not None:
            row[cfg.point_loc_id] = large
        elif tok == cfg.point_loc_id and forbid_center and cfg.center_patch_id:
            row[cfg.center_patch_id] = small
        elif tok != cfg.seg_mask_id:
            ban = (cfg.seg_mask_id, cfg.point_subpatch_id, cfg.point_loc_id)
            row[[t for t in ban if t is not None]] = small

    @torch.no_grad()
    def feedback_delta(
        self, prev_tok: int, reg: Tensor, st: _State, chunk_media: Sequence[_Media] = ()
    ) -> Tensor | None:
        cfg = self.config
        if prev_tok == cfg.point_loc_id:
            dev = self.build_location_embeddings.weight.device
            return self.build_location_embeddings(torch.tensor(int(reg[2]), device=dev))
        is_patch = prev_tok in self.patch_token_ids and int(reg[-1]) >= 1
        if not is_patch and prev_tok != cfg.point_subpatch_id:
            return None
        i = int(reg[0])
        for m in (*st.media_items, *chunk_media):
            t = m.image_features if is_patch else m.vit_features
            if i < t.shape[0]:
                if is_patch:
                    return t[i]
                return _lin(self.build_subpatch_embeddings, t[i, int(reg[1])])
            i -= t.shape[0]
        raise IndexError(f"Grounding feedback index {int(reg[0])} out of range")

    @torch.no_grad()
    def restore_register(
        self, st: _State, pos: int, *, inclusive: bool = False
    ) -> None:
        earlier = [p for p in st.history if (p <= pos if inclusive else p < pos)]
        if not earlier or st.point_labels is None:
            return
        st.point_labels.copy_(st.history[max(earlier)][1].to(st.point_labels.device))
        patches = [p for p in earlier if st.history[p][0] in self.patch_token_ids]
        st.last_patch_token = st.history[max(patches)][0] if patches else None
        pp = [p for p in earlier if st.history[p][0] == self.config.point_patch_id]
        st.list_started = int(st.history[max(pp)][1][-1]) >= 1 if pp else False


class Molmo3ModelState(DefaultModelState):
    """Per-request grounding state, encoder feature cache, and inline text injection."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._req_states: dict[str, _State] = {}
        self._preempted_states: dict[str, _State] = {}
        self._just_preempted: set[str] = set()
        self._mm_grounding_cache: dict[str, _Media] = {}
        self._current_input_batch: InputBatch | None = None
        self._step_text_injections: dict[str, str] = {}

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        return AttentionCGSupport.NEVER, "molmo3_grounding"

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        rid = new_req_data.req_id
        self._just_preempted.discard(rid)
        self._req_states[rid] = self._preempted_states.pop(rid, None) or _State()

    def on_request_preempted(self, req_id: str) -> None:
        if (st := self._req_states.pop(req_id, None)) is not None:
            st.drop_media_tensors()
            if st.history:
                self._preempted_states[req_id] = st
        self._just_preempted.add(req_id)

    def remove_request(self, req_id: str) -> None:
        if req_id in self._just_preempted:
            self._just_preempted.discard(req_id)
        else:
            self._req_states.pop(req_id, None)
            self._preempted_states.pop(req_id, None)
        if self._mm_grounding_cache and self.supports_mm_inputs:
            mm_f = self.encoder_cache.mm_features
            live = {f.identifier for r, fs in mm_f.items() if r != req_id for f in fs}
            live |= self.encoder_cache.encoder_outputs.keys()
            for h in list(self._mm_grounding_cache.keys() - live):
                self._mm_grounding_cache.pop(h, None)
        super().remove_request(req_id)

    def execute_mm_encoder(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> None:
        er = self.encoder_runner
        mm_hashes, mm_kwargs = er.prepare_mm_inputs(scheduled_encoder_inputs)
        if not mm_kwargs:
            return
        order = sorted(range(len(mm_kwargs)), key=lambda i: mm_kwargs[i][0])
        self.model._grounding_media_buf = []
        try:
            with er.timed_encoder_operation(scheduled_encoder_inputs.keys()):
                enc_out = er.execute_mm_encoder(mm_kwargs)
        finally:
            media_out = self.model._grounding_media_buf
            self.model._grounding_media_buf = None
        for h, e, i in zip(mm_hashes, enc_out, np.argsort(order)):
            self.encoder_cache.encoder_outputs[h] = e
            self._mm_grounding_cache[h] = media_out[i]

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> Tensor:
        embeds = super().prepare_inputs_embeds(
            scheduled_encoder_inputs, input_batch, req_states
        )
        self._current_input_batch = input_batch
        self._step_text_injections.clear()
        if not self.supports_mm_inputs or input_batch.num_tokens == 0:
            return embeds
        g: Molmo3GroundingHead = self.model.grounding
        qs, nc = input_batch.query_start_loc_np, input_batch.num_computed_tokens_np
        cache, mm_f = self._mm_grounding_cache, self.encoder_cache.mm_features
        for i, rid in enumerate(input_batch.req_ids):
            st, s, e = self._req_states.get(rid), int(qs[i]), int(qs[i + 1])
            if st is None or not st.history or e <= s:
                continue
            p0, n_s = int(nc[i]), e - s
            fs = mm_f.get(rid, ()) if n_s > 1 else ()
            c_m = [cache[f.identifier] for f in fs if f.identifier in cache]
            for p, (prev_tok, reg) in st.history.items():
                if (
                    p0 <= p + 1 < p0 + n_s
                    and (d := g.feedback_delta(prev_tok, reg, st, c_m)) is not None
                ):
                    embeds[s + p + 1 - p0] += d.to(embeds.device, embeds.dtype)
        return embeds

    def _step_grounding(
        self, item: tuple[int, str, _State, int, int], tok: int, pre_norm: Tensor
    ) -> tuple[bool, bool]:
        _, rid, st, row, pos = item
        g: Molmo3GroundingHead = self.model.grounding
        cfg = g.config
        if pos in st.history:
            g.restore_register(st, pos, inclusive=True)
            assert st.point_labels is not None
            eop = tok in g.patch_token_ids and int(st.point_labels[-1]) < 1
            fc = tok == cfg.point_loc_id and st.last_patch_token == cfg.center_patch_id
            return eop, fc
        if st.history and max(st.history) < pos:
            g.restore_register(st, pos)
        eop, fc, triple, mask_sc = g.step(st, pre_norm[row : row + 1], tok)
        assert st.point_labels is not None
        st.history[int(pos)] = (int(tok), st.point_labels.detach().cpu().clone())
        if eop or tok == cfg.center_patch_id:
            st.list_point_count = 0
        conf, loc_sz = 1.0 - (st.first_no_point or 0.0), cfg.subpatch_location_size
        items = st.media_items
        if triple is not None:
            grid = cfg.vision_config.grid_size
            if pt := decode_point_triple(triple, items, loc_sz, grid, conf):
                sep = "; " if st.list_point_count else ""
                self._step_text_injections[rid] = f"{sep}{format_point_text(pt)}"
                st.list_point_count += 1
        elif mask_sc is not None:
            anchor = int(st.point_labels[0])
            if md := decode_segmentation_mask(mask_sc, anchor, items, loc_sz, conf):
                self._step_text_injections[rid] = format_mask_text(md)
        return eop, fc

    def compute_sample_logits(self, hidden_states: Tensor) -> Tensor:
        logits = super().compute_sample_logits(hidden_states)
        ib, pre_norm = self._current_input_batch, self.model.pre_norm_hidden_states
        if not self.supports_mm_inputs or ib is None or pre_norm is None:
            return logits
        if int(ib.cu_num_logits_np[-1]) != logits.shape[0]:
            return logits
        g: Molmo3GroundingHead = self.model.grounding
        cfg, phase_b = g.config, []
        for i, rid in enumerate(ib.req_ids):
            s, e = int(ib.query_start_loc_np[i]), int(ib.query_start_loc_np[i + 1])
            st = self._req_states.get(rid)
            if st is None or e <= s:
                continue
            p0, first = int(ib.num_computed_tokens_np[i]), True
            p_end = p0 + e - s
            for f in self.encoder_cache.mm_features.get(rid, ()):
                mp = f.mm_position
                end = mp.offset + mp.length
                if mp.offset < p0 or end > p_end:
                    continue
                if (media := self._mm_grounding_cache.get(f.identifier)) is None:
                    continue
                if first and mp.offset <= st.last_image_position:
                    st.drop_media_tensors()
                first = False
                r0, r1 = s + mp.offset - p0, s + end - p0
                f_ids = ib.input_ids[r0:r1]
                mask = (f_ids == cfg.image_patch_id) | (f_ids == cfg.image_low_res_id)
                rows = mask.nonzero(as_tuple=True)[0]
                g.prime_media(st, f_ids[rows], pre_norm[r0:r1][rows], media, end - 1)
            l0, l1 = int(ib.cu_num_logits_np[i]), int(ib.cu_num_logits_np[i + 1])
            if st.keys is not None and p_end >= int(ib.prefill_len_np[i]) and l1 > l0:
                phase_b.append((l1 - 1, rid, st, e - 1, p_end - 1))
        if not phase_b:
            return logits
        for item, tok in zip(phase_b, ib.input_ids[[x[3] for x in phase_b]].tolist()):
            eop = fc = False
            if tok in g.grounding_token_ids:
                eop, fc = self._step_grounding(item, tok, pre_norm)
            g.constrain(tok, logits[item[0]], eop, fc)
        return logits

    def collect_text_injections(self, input_batch: InputBatch) -> dict[str, str] | None:
        self._current_input_batch = self.model.pre_norm_hidden_states = None
        out, self._step_text_injections = self._step_text_injections or None, {}
        return out
