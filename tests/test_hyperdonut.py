from dataclasses import replace

import pytest
import torch

from src.interp.hyperdonut import HyperDonut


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


@pytest.mark.parametrize("key", HyperDonut.all_modules)
def test_hook_edit_identity(hdonut, examples, key):
    hdonut.clear()
    hdonut.set_hooks([key, "OUT"])
    hdonut.model.forward_prompt(examples, "first")
    activations = list(hdonut.cache[key])
    reference = list(hdonut.cache["OUT"])

    hdonut.clear()
    hdonut.set_hooks([key, "OUT"])
    hdonut.overwrite[key] = activations
    hdonut.model.forward_prompt(examples, "first")
    edited = hdonut.cache["OUT"]

    assert len(edited) == len(reference)
    torch.testing.assert_close(edited[0], reference[0])


@pytest.mark.parametrize("key", HyperDonut.all_modules)
def test_hook_edit_effect(hdonut, examples, key):
    if key == "OUT":
        return

    hdonut.clear()
    hdonut.set_hooks([key, "OUT"])
    hdonut.model.forward_prompt(examples, "first")
    activations = list(hdonut.cache[key])
    reference = list(hdonut.cache["OUT"])

    hdonut.clear()
    hdonut.set_hooks([key, "OUT"])
    hdonut.overwrite[key] = [torch.zeros_like(a) for a in activations]
    hdonut.model.forward_prompt(examples, "first")
    edited = hdonut.cache["OUT"]

    assert len(edited) == len(reference)
    assert not torch.allclose(edited[0], reference[0]), f"{key}: overwrite had no effect"


@pytest.mark.parametrize("layer", range(4))
@pytest.mark.parametrize(
    ("branch_in", "branch_out", "resid_out"),
    [
        ("SI", "SAV", "CI"),
        ("CI", "CAV", "MI"),
        ("MI", "MX", "MO"),
    ],
)
def test_prenorm_write_only_changes_branch(hdonut, examples, layer, branch_in, branch_out, resid_out):
    k, o, r = (f"{code}{layer}" for code in (branch_in, branch_out, resid_out))

    hdonut.clear()
    hdonut.set_hooks([k])
    hdonut.model.forward_prompt(examples, "first")
    h = hdonut.cache[k][0]
    y = torch.randn_like(h) * h.std()

    hdonut.clear()
    hdonut.set_hooks([k, o, r])
    hdonut.overwrite[k] = [y]
    hdonut.model.forward_prompt(examples, "first")
    h_orig = hdonut.cache[k][0]
    branch = hdonut.cache[o][0]
    resid = hdonut.cache[r][0]

    torch.testing.assert_close(resid, h_orig + branch)
    assert not torch.allclose(resid, y + branch)


@pytest.mark.parametrize("key2", HyperDonut.all_modules)
@pytest.mark.parametrize("key1", HyperDonut.all_modules)
def test_before(hdonut, before_tab, key1, key2):
    hdonut_before = hdonut.before(key1, key2)
    tab_before = before_tab[key1][key2]
    assert hdonut_before == tab_before, f"hdonut.before({key1}, {key2}) = {hdonut_before} != {tab_before}"
