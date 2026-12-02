import numpy as np

from bench.zeroshot import PROMPTS, prompt_probs


def test_prompts_balanced():
    assert len(PROMPTS[0]) == len(PROMPTS[1]) > 0


def test_prompt_probs_prefers_closer_class():
    k = len(PROMPTS[0])
    made_like = np.r_[np.full(k, 0.20), np.full(k, 0.30)]
    missed_like = np.r_[np.full(k, 0.30), np.full(k, 0.20)]
    p = prompt_probs(np.stack([made_like, missed_like]))
    assert p[0] > 0.99 and p[1] < 0.01


def test_prompt_probs_tie_is_half():
    k = len(PROMPTS[0])
    p = prompt_probs(np.full((3, 2 * k), 0.25))
    np.testing.assert_allclose(p, 0.5)
