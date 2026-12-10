"""Generic optimizer ingredient specs (ADR 0050 / 0051).

Provides the standard optimizers any ML training needs: AdamW, SGD,
Adam8bit, SOAP, and Muon. Domain cookbooks override with domain-specific
optimizers (e.g. LamQuant's ESOAP with suffix routing).

Every one takes ``param_groups``, rules ``{match, lr_mult, weight_decay?,
allow_empty?}`` that put the parameters whose names match in their own group
at ``lr * lr_mult`` (see ``param_groups.py``). Without rules each builds the
groups it always has.
"""
from __future__ import annotations

from dataclasses import dataclass

from blut_core.ingredients.optimizer.param_groups import (
    RuledConfig, refuse_prebuilt, route, ruled_groups, scaled_group)
from blut_core.registry import register_ingredient
from blut_core.spec import IngredientSpec


# ---- AdamW --------------------------------------------------------------
def _torch_optimizer(name):
    import torch

    return getattr(torch.optim, name)


@dataclass(frozen=True)
class AdamwConfig(RuledConfig):
    lr: float = 1e-3
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    fused: bool = False
    param_groups: tuple = ()


def _construct_adamw(groups, cfg):
    refuse_prebuilt(groups, cfg)
    return _torch_optimizer("AdamW")(
        groups, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas,
        eps=cfg.eps, fused=cfg.fused)


@register_ingredient
def _adamw():
    return IngredientSpec(
        name="adamw", kind="optimizer", config_cls=AdamwConfig,
        build_param_groups=ruled_groups,
        construct=_construct_adamw,
    )


# ---- SGD ----------------------------------------------------------------
@dataclass(frozen=True)
class SgdConfig(RuledConfig):
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0
    nesterov: bool = False
    param_groups: tuple = ()


def _construct_sgd(groups, cfg):
    refuse_prebuilt(groups, cfg)
    return _torch_optimizer("SGD")(
        groups, lr=cfg.lr, momentum=cfg.momentum,
        weight_decay=cfg.weight_decay, nesterov=cfg.nesterov)


@register_ingredient
def _sgd():
    return IngredientSpec(
        name="sgd", kind="optimizer", config_cls=SgdConfig,
        build_param_groups=ruled_groups,
        construct=_construct_sgd,
    )


# ---- Adam 8-bit (bitsandbytes) -----------------------------------------
@dataclass(frozen=True)
class Adam8bitConfig(RuledConfig):
    lr: float = 1e-3
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    param_groups: tuple = ()


def _construct_adam8bit(groups, cfg):
    refuse_prebuilt(groups, cfg)
    import bitsandbytes.optim

    return bitsandbytes.optim.Adam8bit(
        groups, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas,
        eps=cfg.eps)


@register_ingredient
def _adam8bit():
    return IngredientSpec(
        name="adam8bit", kind="optimizer", config_cls=Adam8bitConfig,
        requires=("pkg:bitsandbytes",),
        build_param_groups=ruled_groups,
        construct=_construct_adam8bit,
    )


# ---- SOAP ---------------------------------------------------------------
@dataclass(frozen=True)
class SoapConfig(RuledConfig):
    lr: float = 3e-3
    betas: tuple = (0.95, 0.95)
    shampoo_beta: float = -1.0
    eps: float = 1e-8
    weight_decay: float = 0.01
    precondition_frequency: int = 10
    max_precond_dim: int = 10000
    merge_dims: bool = False
    precondition_1d: bool = False
    correct_bias: bool = True
    cautious_wd: bool = False
    param_groups: tuple = ()


def _construct_soap(groups, cfg):
    from blut_core.ingredients.optimizer.soap_optimizer import SOAP

    refuse_prebuilt(groups, cfg)
    return SOAP(
        groups, lr=cfg.lr, betas=cfg.betas, shampoo_beta=cfg.shampoo_beta,
        eps=cfg.eps, weight_decay=cfg.weight_decay,
        precondition_frequency=cfg.precondition_frequency,
        max_precond_dim=cfg.max_precond_dim, merge_dims=cfg.merge_dims,
        precondition_1d=cfg.precondition_1d, correct_bias=cfg.correct_bias,
        cautious_wd=cfg.cautious_wd)


@register_ingredient
def _soap():
    return IngredientSpec(
        name="soap", kind="optimizer", config_cls=SoapConfig,
        build_param_groups=ruled_groups,
        construct=_construct_soap,
    )


# ---- Muon ---------------------------------------------------------------
@dataclass(frozen=True)
class MuonConfig(RuledConfig):
    lr: float = 0.02
    momentum: float = 0.95
    weight_decay: float = 0.0
    adamw_lr: float = 1e-3
    adamw_betas: tuple = (0.95, 0.95)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.0
    param_groups: tuple = ()


def _muon_pair(params, cfg, lr_mult=None, weight_decay=None):
    """Muon's two groups over ``params``: matrices (ndim >= 2) under Muon at
    ``lr``, the rest under its AdamW at ``adamw_lr``. With an ``lr_mult`` (a
    ``param_groups`` rule or the default group) both rates are scaled, a group
    left empty is dropped, and ``weight_decay`` overrides both."""
    muon_p = [q for q in params if q.ndim >= 2]
    adamw_p = [q for q in params if q.ndim < 2]
    if lr_mult is None:
        return [
            dict(params=muon_p, lr=cfg.lr, momentum=cfg.momentum,
                 weight_decay=cfg.weight_decay, use_muon=True),
            dict(params=adamw_p, lr=cfg.adamw_lr, betas=cfg.adamw_betas,
                 eps=cfg.adamw_eps, weight_decay=cfg.adamw_weight_decay,
                 use_muon=False),
        ]
    muon_extra = dict(momentum=cfg.momentum, use_muon=True)
    adamw_extra = dict(betas=cfg.adamw_betas, eps=cfg.adamw_eps, use_muon=False)
    groups = []
    if muon_p:
        groups.append(scaled_group(
            muon_p, cfg.lr, lr_mult,
            cfg.weight_decay if weight_decay is None else weight_decay,
            **muon_extra))
    if adamw_p:
        groups.append(scaled_group(
            adamw_p, cfg.adamw_lr, lr_mult,
            cfg.adamw_weight_decay if weight_decay is None else weight_decay,
            **adamw_extra))
    return groups


def _muon_groups(named, cfg):
    named = list(named)
    if not cfg.param_groups:
        return _muon_pair([q for _n, q in named if q.requires_grad], cfg)
    taken, default = route(named, cfg.param_groups)
    groups = []
    for rule, params in zip(cfg.param_groups, taken):
        groups += _muon_pair(params, cfg, rule.lr_mult, rule.weight_decay)
    return groups + _muon_pair(default, cfg, 1.0)


def _construct_muon(groups, cfg):
    from blut_core.ingredients.optimizer.muon_optimizer import Muon

    refuse_prebuilt(groups, cfg)
    return Muon(groups)


@register_ingredient
def _muon():
    return IngredientSpec(
        name="muon", kind="optimizer", config_cls=MuonConfig,
        build_param_groups=_muon_groups,
        construct=_construct_muon,
    )
