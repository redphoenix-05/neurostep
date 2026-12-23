"""Model-level tests (Qwen2.5-0.5B-Instruct, CPU OK, ~1 min). These are the four correctness checks the controller depends on."""
import torch

from adaptive_fover.config import SegmentConfig
from adaptive_fover.engine import Engine
from adaptive_fover.models import LayerHooks
from adaptive_fover.prm import FoVerPRM
from adaptive_fover.segment import StreamingSegmenter

PROMPT = "<|im_start|>user\nWhat is 12 times 7? Think step by step.<|im_end|>\n<|im_start|>assistant\n"


def test_crop_equivalence(tiny):
    """After rewinding the KV-cache to n tokens, greedy generation equals generation from re-encoding."""
    model, tok = tiny
    eng = Engine(model, tok)
    st = eng.start(PROMPT)
    n = len(st.ids)
    eng.generate_until(st, 0.0, 1.0, 20)
    eng.rewind(st, n)
    assert st.cache.get_seq_length() == n and len(st.ids) == n
    a, _ = eng.generate_until(st, 0.0, 1.0, 15)
    fresh = eng.start(PROMPT)
    b, _ = eng.generate_until(fresh, 0.0, 1.0, 15)
    assert a == b


def test_rewind_logits_match(tiny):
    model, tok = tiny
    eng = Engine(model, tok)
    st = eng.start(PROMPT)
    ref = st.logits.clone()
    n = len(st.ids)
    eng.generate_until(st, 0.0, 1.0, 10)
    eng.rewind(st, n)
    assert torch.allclose(st.logits, ref, atol=1e-3)


def test_steering_zero_is_identity(tiny):
    model, tok = tiny
    d = model.config.hidden_size
    n_layers = model.config.num_hidden_layers
    x = torch.tensor([tok.encode(PROMPT)], device=model.device)
    with torch.no_grad():
        base = model(input_ids=x).logits
    hooks = LayerHooks(model, torch.randn(n_layers, d), capture_layers=[3])
    hooks.set_strength(0.0)
    with torch.no_grad():
        same = model(input_ids=x).logits
    hooks.set_strength(2.0)
    with torch.no_grad():
        steered = model(input_ids=x).logits
    hooks.remove()
    assert torch.allclose(base, same, atol=1e-5)
    assert not torch.allclose(base, steered, atol=1e-2)


def test_capture_matches_hidden_states(tiny):
    model, tok = tiny
    x = torch.tensor([tok.encode(PROMPT)], device=model.device)
    hooks = LayerHooks(model, None, capture_layers=[5])
    with torch.no_grad():
        out = model(input_ids=x, output_hidden_states=True)
    hooks.remove()
    assert torch.allclose(hooks.captured[5][0], out.hidden_states[5][0, -1].float().cpu(), atol=1e-4)


def test_prm_incremental_equals_full(tiny):
    model, tok = tiny
    prm = FoVerPRM(model, tok)
    problem = "Calculate (1+1)*(1+2)"
    steps = ["Step 1: 1 + 1 = 2", "Step 2: 1 + 2 = 3", "Step 3: 2 * 3 = 8"]
    inc = prm.score_trace(problem, steps)
    full = prm.score_trace_full(problem, steps)
    assert all(abs(a - b) < 1e-3 for a, b in zip(inc, full)), (inc, full)
    # scoring a rejected candidate must not change the next score
    prm.reset(problem); prm.score_candidate(steps[0]); prm.commit(steps[0])
    prm.score_candidate("Step 2: nonsense 1 + 2 = 9")
    assert abs(prm.score_candidate(steps[1]) - full[1]) < 1e-3


def test_determinism(tiny):
    model, tok = tiny
    eng = Engine(model, tok)
    outs = []
    for _ in range(2):
        eng.reseed(7)
        st = eng.start(PROMPT)
        outs.append(eng.generate_until(st, 0.7, 0.95, 20)[0])
    assert outs[0] == outs[1]


def test_generate_step_cuts(tiny):
    model, tok = tiny
    eng = Engine(model, tok)
    st = eng.start(PROMPT)
    seg = StreamingSegmenter(SegmentConfig(min_tokens=4, max_tokens=12))
    step, reason = eng.generate_step(st, seg, 0.0, 1.0, 100)
    assert reason in ("step", "eos") and len(tok.encode(step)) <= 14
