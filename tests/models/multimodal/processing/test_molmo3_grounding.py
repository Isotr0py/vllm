# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

import vllm.config as vcfg
import vllm.model_executor.models.config as mcfg
import vllm.model_executor.models.molmo3_grounding as mg
from vllm.transformers_utils.configs.molmo3 import Molmo3Config


def _tiny_cfg() -> Molmo3Config:
    b = {"hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2}
    v = b | {"head_dim": 8, "num_hidden_layers": 2, "image_size": [28, 28]}
    a = b | {"head_dim": 8, "vision_feature_layer": [1, 0]}
    t = b | {"head_dim": 8, "num_key_value_heads": 2, "num_hidden_layers": 1}
    kw: dict = {"architectures": ["Molmo3ForConditionalGeneration"]}
    kw |= {"subpatch_hidden_size": 8, "subpatch_location_size": 2}
    return Molmo3Config(v, a, t | {"max_position_embeddings": 64}, **kw)


def _media(p, grid, sz, ts=None, vid=False, f=None):
    z, w = torch.randn(len(p), 4, 8), torch.zeros(2, 8, 4, 4)
    img_f = torch.randn(len(p), 16) if f is None else f
    return mg.GroundingMediaFeatures(z, z, w, img_f, p, grid, sz, ts, vid)


def test_rle_and_decoding():
    rng = np.random.default_rng(42)
    for m in (np.zeros((8, 12), bool), rng.random((37, 53)) > 0.6):
        assert np.array_equal(mg.decode_rle_mask(mg.encode_rle_mask(m)), m)
    p0 = torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13], [14, -1, 15, -1]])
    p1 = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    m0, m1 = _media(p0, (1, 1, 1, 2), (300, 200)), _media(p1, (1, 1, 1, 1), (32, 16))
    mv = _media(p1, (0, 0, 0, 0), (320, 240), [0.0, 0.5], True)
    pt0 = mg.decode_point_triple((1, 2, 6), [m0], 4, 2, 0.9)
    pt1 = mg.decode_point_triple((4, 3, 0), [m0, m1], 2, 2, 0.8)
    ptv = mg.decode_point_triple((1, 2, 3), [mv], 2, 2, 0.75)
    assert pt0 and pt0["x_norm"] == pytest.approx(0.375 / 3)
    assert pt1 and pt1["image_index"] == 1 and ptv and ptv["timestamp"] == 0.5
    sc = torch.zeros(5, 4, 4)
    sc[4, 0, :] = 0.95
    md = mg.decode_segmentation_mask(sc, 4, [m0, m1], 2, 0.85)
    assert md and md["image_index"] == 1 and md["size"] == [16, 32]
    dec, ptxt = mg.decode_rle_mask(md), mg.format_point_text(pt0)
    assert dec[:4, :8].all() and not dec[-4:, -8:].any()
    assert ptxt.startswith("{pt:") and "<" not in mg.format_mask_text(md)


@pytest.mark.usefixtures("default_vllm_config")
def test_grounding_head_and_config_hook():
    cfg = _tiny_cfg()
    p_id, s_id, l_id = cfg.point_patch_id, cfg.point_subpatch_id, cfg.point_loc_id
    head = mg.Molmo3GroundingHead(cfg)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    y = mg.apply_pointer_rope(x, torch.tensor([0, 2, 5]), 10_000.0)
    assert y.dtype == torch.bfloat16 and torch.allclose(y[0], x[0])
    const, imp = torch.full((1, 1, 4, 4), 0.75), torch.zeros(1, 1, 4, 4)
    w, imp[0, 0, 1, 1] = torch.full((1, 8, 4, 4), 2.0), 1.0
    assert torch.allclose(mg.diffuse_mask(const, w, 3), const)
    assert mg.diffuse_mask(imp, w, 2)[0, 0, 1, 2] > 0.0
    img_f = torch.randn(3, 16)
    tp = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, -1, -1]])
    media, st = _media(tp, (1, 1, 1, 2), (64, 32), f=img_f), mg.GroundingRequestState()
    m_ids = torch.tensor([cfg.image_low_res_id, cfg.image_patch_id, cfg.image_patch_id])
    head.prime_media(st, m_ids, torch.randn(3, 16), media, 10)
    pl, cl = torch.tensor([-1e6, 0.2, 0.1, 0.3]), torch.tensor([-1e6, 0.1, 0.5, 1e2])
    assert not head.resolve_patch(st, pl, p_id) and head.resolve_patch(st, pl, p_id)
    assert not head.resolve_patch(st, cl, cfg.center_patch_id)
    head.step(st, torch.randn(1, 16), s_id)
    _, forbid, triple, _ = head.step(st, torch.randn(1, 16), l_id)
    assert triple and triple[0] == 2 and forbid and st.point_labels is not None
    r = torch.zeros(cfg.text_config.vocab_size + cfg.text_config.additional_vocab_size)
    cs = [(p_id, 0, 0, 0, 0), (p_id, 1, 0, p_id, 0), (s_id, 0, 0, l_id, 1)]
    for tok, eop, fc, idx, hi in [*cs, (l_id, 0, 1, cfg.center_patch_id, 0)]:
        r.zero_()
        head.constrain(tok, r, bool(eop), bool(fc))
        assert r[idx] > 1e4 if hi else r[idx] < -1e5
    reg = st.point_labels.detach().cpu()
    sub_e = head.build_subpatch_embeddings(media.vit_features[2, int(reg[1])])
    d_p, d_s = head.feedback_delta(p_id, reg, st), head.feedback_delta(s_id, reg, st)
    assert d_p is not None and torch.allclose(d_p, img_f[2])
    assert d_s is not None and torch.allclose(d_s, sub_e)
    cls = mcfg.MODELS_CONFIG_MAP["Molmo3ForConditionalGeneration"]
    mc = vcfg.ModelConfig("allenai/Molmo3-4B", hf_overrides=cfg.to_dict())
    cc = vcfg.CacheConfig(enable_prefix_caching=True)
    sk = {"max_model_len": 64, "is_encoder_decoder": False, "async_scheduling": True}
    sc = vcfg.SchedulerConfig(**sk)
    vc = vcfg.VllmConfig(model_config=mc, cache_config=cc, scheduler_config=sc)
    assert not (cc.enable_prefix_caching or sc.async_scheduling)
    vc.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(NotImplementedError, match="pipeline_parallel_size=1"):
        cls.verify_and_update_config(vc)
    vc.parallel_config.pipeline_parallel_size = 1
    sp_k = {"method": "ngram", "num_speculative_tokens": 2}
    vc.speculative_config = vcfg.SpeculativeConfig(**sp_k)
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        cls.verify_and_update_config(vc)
