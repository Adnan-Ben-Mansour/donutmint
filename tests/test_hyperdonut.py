from dataclasses import replace

import pytest
import torch


def test_padding_right(hdonut):
    assert hdonut.model.processor.tokenizer.padding_side == "right", "padding should be set to right for batching"


def test_batch_matches_single(hdonut, examples):
    batched, ppl_batch, _ = hdonut.model.forward_prompt(examples, "first")
    for i, ex in enumerate(examples):
        single, ppl_single, _ = hdonut.model.forward_prompt([ex], "first")
        assert single[0] == batched[i]
        torch.testing.assert_close(ppl_single[0], ppl_batch[i], rtol=1e-3, atol=1e-3)


@pytest.mark.skip(reason="redundant with other tests")
def test_smoke_donut_methods_run(hdonut, examples):
    hdonut.model.forward_prompt(examples)
    hdonut.model.teacher_forcing(examples)
    hdonut.model.generate(examples)


def test_positions_agree(hdonut, examples):
    _, _, positions_fp = hdonut.model.forward_prompt(examples)
    _, positions_tf = hdonut.model.teacher_forcing(examples)
    assert torch.equal(positions_fp, positions_tf)


def test_generate_starts_with_first_token(hdonut, examples):
    predicted, _, _ = hdonut.model.forward_prompt(examples)
    generated = hdonut.model.generate(examples)
    for token, answer in zip(predicted, generated):
        assert answer.startswith(token.strip()), (token, answer)


def test_teacher_forcing_reproduces_generation(hdonut, examples):
    generated = hdonut.model.generate(examples)
    forced = [replace(ex, answers=[answer]) for ex, answer in zip(examples, generated)]
    texts, _ = hdonut.model.teacher_forcing(forced, "first")
    assert texts == generated


def test_hook_identities(hdonut, examples):
    hdonut.clear()
    pairs = [
        ("SO0", "CI0"),
        ("CO0", "MI0"),
        ("MO0", "SI1"),
        ("SO1", "CI1"),
        ("CO1", "MI1"),
        ("MO1", "SI2"),
        ("SO2", "CI2"),
        ("CO2", "MI2"),
        ("MO2", "SI3"),
        ("SO3", "CI3"),
        ("CO3", "MI3"),
    ]
    hdonut.set_hooks([k for p in pairs for k in p])
    hdonut.model.forward_prompt(examples, "first")
    for k1, k2 in pairs:
        x1 = hdonut.cache.get(k1)
        x2 = hdonut.cache.get(k2)
        assert len(x1) == len(x2)
        for t1, t2 in zip(x1, x2):
            torch.testing.assert_close(x1, x2)
    hdonut.clear()
