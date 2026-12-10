"""Per-group learning-rate multipliers in the optimizer ingredients.

`param_groups` rules put the parameters whose names match in their own group at
`lr * lr_mult`. The first matching rule takes a parameter, the rest go to the
default group (last, at `lr`), frozen parameters go nowhere, and a rule that
takes nothing is an error unless it allows it. `initial_lr` is set so a
LambdaLR-style scheduler keeps every group at its multiple.
"""
from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

from blut_core import build_ingredient  # noqa: E402
from blut_core.registry import get_spec, list_ingredients  # noqa: E402
from blut_core.spec import coerce_config  # noqa: E402

OPTIMIZERS = ("adamw", "sgd", "adam8bit", "soap", "muon")
HEAD_AND_BIASES = [
    {"match": "head.", "lr_mult": 10.0},
    {"match": r".*\.bias$", "lr_mult": 0.5, "weight_decay": 0.0},
]


class Net(torch.nn.Module):
    """A body, a head, a head_proj whose name starts like the head's, and a
    frozen part."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.body = torch.nn.Linear(4, 8)
        self.head = torch.nn.Linear(8, 3)
        self.head_proj = torch.nn.Linear(3, 2)
        self.frozen = torch.nn.Linear(2, 2)
        for p in self.frozen.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.frozen(self.head_proj(torch.tanh(self.head(torch.tanh(self.body(x))))))


def _names(model, group):
    by_id = {id(p): n for n, p in model.named_parameters()}
    return [by_id[id(p)] for p in group["params"]]


def _build(name, config, model=None):
    model = model or Net()
    opt = build_ingredient("optimizer", name, config,
                           named_params=model.named_parameters())
    return model, opt


def _groups(name, config, model=None):
    """The groups an optimizer spec routes, without constructing it (adam8bit
    needs bitsandbytes only to construct)."""
    model = model or Net()
    spec = get_spec("optimizer", name)
    cfg = coerce_config(config, spec.config_cls)
    return model, spec.build_param_groups(list(model.named_parameters()), cfg)


def _train_steps(model, optimizer, scheduler, steps):
    """`steps` real optimizer steps; each group's LR as it trained each step."""
    trace = []
    x = torch.randn(5, 4, generator=torch.Generator().manual_seed(1))
    for _ in range(steps):
        trace.append([g["lr"] for g in optimizer.param_groups])
        optimizer.zero_grad()
        model(x).square().mean().backward()
        optimizer.step()
        scheduler.step()
    return trace


def test_each_rule_has_a_group_at_its_multiple_and_the_default_group_comes_last():
    model, opt = _build("adamw", {"lr": 1e-3, "weight_decay": 0.01,
                                  "param_groups": HEAD_AND_BIASES})
    groups = opt.param_groups
    assert [_names(model, g) for g in groups] == [
        ["head.weight", "head.bias"],          # head.bias: the first rule wins
        ["body.bias", "head_proj.bias"],
        ["body.weight", "head_proj.weight"],   # the default group
    ]
    assert [g["lr"] for g in groups] == [1e-3 * 10.0, 1e-3 * 0.5, 1e-3]
    assert [g["initial_lr"] for g in groups] == [g["lr"] for g in groups]
    assert [g["lr_mult"] for g in groups] == [10.0, 0.5, 1.0]
    assert [g["weight_decay"] for g in groups] == [0.01, 0.0, 0.01]


def test_frozen_parameters_are_in_no_group():
    model, opt = _build("adamw", {"param_groups": HEAD_AND_BIASES})
    routed = [n for g in opt.param_groups for n in _names(model, g)]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert sorted(routed) == sorted(trainable)
    assert not any(n.startswith("frozen.") for n in routed)


def test_a_plain_name_is_a_literal_prefix_and_anything_else_a_regex():
    def taken(match):
        model, groups = _groups(
            "adamw", {"param_groups": [{"match": match, "lr_mult": 2.0}]})
        return _names(model, groups[0])

    # `head.` is literal: head_proj is not under it, as a regex `.` would allow.
    assert taken("head.") == ["head.weight", "head.bias"]
    assert taken("head") == ["head.weight", "head.bias",
                             "head_proj.weight", "head_proj.bias"]
    # A regex matches from the start of the name.
    assert taken(r"head\.") == ["head.weight", "head.bias"]
    assert taken("body|head_proj") == ["body.weight", "body.bias",
                                       "head_proj.weight", "head_proj.bias"]
    assert taken(r".*weight$") == ["body.weight", "head.weight", "head_proj.weight"]


def test_a_rule_that_takes_nothing_is_refused():
    with pytest.raises(ValueError, match=r"param_groups\[0\].*'decoder\.'.*no trainable"):
        _build("adamw", {"param_groups": [{"match": "decoder.", "lr_mult": 2.0}]})
    # Matching only frozen parameters is still nothing to train.
    with pytest.raises(ValueError, match=r"2 of its matches are frozen"):
        _build("adamw", {"param_groups": [{"match": "frozen.", "lr_mult": 2.0}]})
    # Neither is matching only what an earlier rule took.
    with pytest.raises(ValueError, match=r"param_groups\[1\].*earlier rule"):
        _build("adamw", {"param_groups": [{"match": "head.", "lr_mult": 2.0},
                                          {"match": "head.bias", "lr_mult": 3.0}]})


def test_allow_empty_leaves_the_empty_group_out():
    model, opt = _build("adamw", {"lr": 1.0, "param_groups": [
        {"match": "decoder.", "lr_mult": 2.0, "allow_empty": True},
        {"match": "frozen.", "lr_mult": 3.0, "allow_empty": True},
        {"match": "head.", "lr_mult": 4.0}]})
    assert [g["lr"] for g in opt.param_groups] == [4.0, 1.0]
    assert _names(model, opt.param_groups[0]) == ["head.weight", "head.bias"]


def test_the_default_group_is_left_out_when_the_rules_take_everything():
    model, opt = _build("adamw", {"lr": 1.0, "param_groups": [
        {"match": "head.", "lr_mult": 4.0}, {"match": ".*", "lr_mult": 0.5}]})
    assert [g["lr"] for g in opt.param_groups] == [4.0, 0.5]


def test_lambda_lr_keeps_every_group_at_its_multiple_for_ten_steps():
    base = 1e-3
    model, opt = _build("adamw", {"lr": base, "param_groups": HEAD_AND_BIASES})
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    def factor(step):  # warmup over 3 steps, then linear decay to 0 at step 10
        return (step + 1) / 3 if step < 3 else max(0.0, (10 - step) / 7)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    trace = _train_steps(model, opt, sched, 10)
    for step, lrs in enumerate(trace):
        assert lrs == pytest.approx([base * 10.0 * factor(step),
                                     base * 0.5 * factor(step),
                                     base * factor(step)], rel=1e-12)
    assert trace[0][0] != trace[3][0] != trace[9][0]  # the schedule did move
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]) is n.startswith("frozen."), n
    # initial_lr is what lets a scheduler start mid-run (last_epoch >= 0) on a
    # fresh optimizer: it lands on the same per-group LRs.
    _model, fresh = _build("adamw", {"lr": base, "param_groups": HEAD_AND_BIASES})
    torch.optim.lr_scheduler.LambdaLR(fresh, factor, last_epoch=4)
    assert [g["lr"] for g in fresh.param_groups] == pytest.approx(trace[5], rel=1e-12)


def test_get_scheduler_keeps_every_group_at_its_multiple():
    # transformers.get_scheduler is what KnightLM's loops step per optimizer step.
    transformers = pytest.importorskip("transformers")
    model, opt = _build("adamw", {"lr": 2e-4, "param_groups": HEAD_AND_BIASES})
    sched = transformers.get_scheduler(
        "cosine", opt, num_warmup_steps=math.ceil(0.03 * 10), num_training_steps=10)
    for head, bias, default in _train_steps(model, opt, sched, 10)[1:]:
        assert head == pytest.approx(10.0 * default, rel=1e-12)
        assert bias == pytest.approx(0.5 * default, rel=1e-12)
        assert default > 0.0


def test_soap_trains_each_group_at_its_multiple():
    base = 3e-3
    model, opt = _build("soap", {"lr": base, "weight_decay": 0.01,
                                 "precondition_frequency": 2,
                                 "param_groups": HEAD_AND_BIASES})
    assert [g["lr"] for g in opt.param_groups] == [base * 10.0, base * 0.5, base]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0, 0.01]
    # SOAP's own settings ride in every group.
    assert {g["precondition_frequency"] for g in opt.param_groups} == {2}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / 10)
    for step, lrs in enumerate(_train_steps(model, opt, sched, 10)):
        f = 1.0 - step / 10
        assert lrs == pytest.approx([base * 10.0 * f, base * 0.5 * f, base * f],
                                    rel=1e-12)
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]) is n.startswith("frozen."), n


def test_sgd_and_adam8bit_route_the_same_groups():
    _model, opt = _build("sgd", {"lr": 0.1, "param_groups": HEAD_AND_BIASES})
    assert [g["lr"] for g in opt.param_groups] == [0.1 * 10.0, 0.1 * 0.5, 0.1]
    assert [g["momentum"] for g in opt.param_groups] == [0.9] * 3
    model, groups = _groups("adam8bit", {"lr": 0.1, "param_groups": HEAD_AND_BIASES})
    assert [_names(model, g) for g in groups] == [
        ["head.weight", "head.bias"], ["body.bias", "head_proj.bias"],
        ["body.weight", "head_proj.weight"]]
    assert [g["lr"] for g in groups] == [0.1 * 10.0, 0.1 * 0.5, 0.1]


def test_muon_scales_both_of_its_rates_within_a_rule():
    model, opt = _build("muon", {
        "lr": 0.02, "adamw_lr": 1e-3, "weight_decay": 0.1, "adamw_weight_decay": 0.2,
        "param_groups": [{"match": "head.", "lr_mult": 10.0},
                         {"match": "body.", "lr_mult": 0.5, "weight_decay": 0.0}]})
    got = [(_names(model, g), g["use_muon"], g["lr"], g["weight_decay"])
           for g in opt.param_groups]
    assert got == [
        (["head.weight"], True, 0.02 * 10.0, 0.1),
        (["head.bias"], False, 1e-3 * 10.0, 0.2),
        (["body.weight"], True, 0.02 * 0.5, 0.0),
        (["body.bias"], False, 1e-3 * 0.5, 0.0),
        (["head_proj.weight"], True, 0.02, 0.1),
        (["head_proj.bias"], False, 1e-3, 0.2),
    ]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 ** s)
    for step, lrs in enumerate(_train_steps(model, opt, sched, 3)):
        assert lrs == pytest.approx([g * 0.5 ** step for g in
                                     [0.2, 0.01, 0.01, 5e-4, 0.02, 1e-3]], rel=1e-12)


def test_every_optimizer_in_the_folder_takes_param_groups():
    assert set(OPTIMIZERS) <= set(list_ingredients("optimizer"))
    for name in list_ingredients("optimizer"):
        model, groups = _groups(
            name, {"param_groups": [{"match": "head.", "lr_mult": 3.0}]})
        head = [g for g in groups if "head.weight" in _names(model, g)]
        assert head and all(g["lr_mult"] == 3.0 for g in head), name
        assert all(g["initial_lr"] == g["lr"] for g in groups), name


def test_without_rules_each_optimizer_builds_the_groups_it_always_did():
    model = Net()
    trainable = [p for p in model.parameters() if p.requires_grad]
    for name in ("adamw", "sgd", "adam8bit", "soap"):
        _m, groups = _groups(name, {}, model)
        assert groups == [{"params": trainable}], name
    _m, groups = _groups("muon", {}, model)
    assert groups == [
        dict(params=[p for p in trainable if p.ndim >= 2], lr=0.02, momentum=0.95,
             weight_decay=0.0, use_muon=True),
        dict(params=[p for p in trainable if p.ndim < 2], lr=1e-3, betas=(0.95, 0.95),
             eps=1e-8, weight_decay=0.0, use_muon=False),
    ]


def test_adamw_takes_eps():
    _model, opt = _build("adamw", {"eps": 1e-6})
    assert opt.defaults["eps"] == 1e-6
    _model, opt = _build("adamw", {})
    assert opt.defaults["eps"] == 1e-8  # torch's default, as before


@pytest.mark.parametrize("param_groups, message", [
    ({"match": "head.", "lr_mult": 2.0}, "must be a list"),
    ("head.", "must be a list"),
    (["head."], r"param_groups\[0\] must be a mapping"),
    ([{"match": "head."}], r"missing \['lr_mult'\]"),
    ([{"lr_mult": 2.0}], r"missing \['match'\]"),
    ([{"match": "head.", "lr_mult": 2.0, "mult": 3.0}], r"unknown keys \['mult'\]"),
    ([{"match": "", "lr_mult": 2.0}], "non-empty string"),
    ([{"match": 3, "lr_mult": 2.0}], "non-empty string"),
    ([{"match": "head(", "lr_mult": 2.0}], "not a valid regular expression"),
    ([{"match": "head.", "lr_mult": 0}], "must be positive"),
    ([{"match": "head.", "lr_mult": -1.0}], "must be positive"),
    ([{"match": "head.", "lr_mult": float("nan")}], "must be finite"),
    ([{"match": "head.", "lr_mult": True}], "must be a number"),
    ([{"match": "head.", "lr_mult": "10"}], "must be a number"),
    ([{"match": "head.", "lr_mult": 2.0, "weight_decay": -0.1}], "must not be negative"),
    ([{"match": "head.", "lr_mult": 2.0, "allow_empty": "yes"}], "true or false"),
])
@pytest.mark.parametrize("name", OPTIMIZERS)
def test_malformed_rules_are_refused_when_the_config_is_built(name, param_groups, message):
    spec = get_spec("optimizer", name)
    with pytest.raises(ValueError, match=message):
        coerce_config({"param_groups": param_groups}, spec.config_cls)


def test_prebuilt_groups_cannot_bypass_the_rules():
    model = Net()
    with pytest.raises(ValueError, match="bypass"):
        build_ingredient("optimizer", "adamw", {"param_groups": HEAD_AND_BIASES},
                         param_groups=[{"params": list(model.head.parameters())}])


def test_the_trainer_builds_the_groups_from_its_json_config():
    import blut_core.trainer as trainer

    config = json.loads(json.dumps({
        "optimizer": {"kind": "optimizer", "name": "adamw",
                      "config": {"lr": 2e-4, "weight_decay": 0.01,
                                 "param_groups": [{"match": "head.", "lr_mult": 10.0}]}},
        "scheduler": {"kind": "scheduler", "name": "constant",
                      "config": {"warmup_epochs": 0}},
    }))
    model = Net()
    opt, _sched = trainer.build_optimization(config, model)
    assert [_names(model, g) for g in opt.param_groups] == [
        ["head.weight", "head.bias"],
        ["body.weight", "body.bias", "head_proj.weight", "head_proj.bias"]]
    assert [g["lr"] for g in opt.param_groups] == [2e-4 * 10.0, 2e-4]
