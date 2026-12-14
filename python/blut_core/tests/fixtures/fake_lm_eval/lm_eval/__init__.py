"""A stand-in for EleutherAI lm-evaluation-harness, for tests.

``simple_evaluate`` returns results shaped like lm-eval 0.4's with
``log_samples=True``, from fixed tables, without a model, torch or the network.
It writes its keyword arguments to ``$FAKE_LM_EVAL_RECORD`` when that is set.

Tasks:

- ``fake_mc``: four documents; ``acc`` and ``acc_norm`` are per-sample 0/1
  whose mean is the reported value; ``f1`` has per-sample numbers too, but its
  reported value is a corpus-level score that is not their mean;
- ``fake_gen``: three documents under two filters, ``strict-match`` and
  ``flexible-extract``;
- ``fake_ppl``: two documents whose ``word_perplexity`` and ``bits_per_byte``
  samples are (loglikelihood, count) pairs, as lm-eval's are;
- ``fake_group``: a group, in ``results`` with no samples of its own.

Samples are listed in reverse document order, as nothing promises an order.
"""
from __future__ import annotations

import json
import math
import os

__version__ = "0.4.13+fake"

_MC = {"acc": [1, 0, 1, 1], "acc_norm": [1, 1, 0, 1], "f1": [1.0, 0.0, 1.0, 1.0]}
_GEN = {"strict-match": [1.0, 0.0, 0.0], "flexible-extract": [1.0, 1.0, 0.0]}
_PPL = [(-12.5, 5), (-30.25, 9)]
_PPL_BYTES = [20, 41]


def _mean(values):
    return math.fsum(float(v) for v in values) / len(values)


def _sample(doc_id, filter_name, metrics):
    sample = {
        "doc_id": doc_id,
        "doc": {"id": doc_id},
        "target": "x",
        "arguments": [],
        "resps": [],
        "filtered_resps": [],
        "filter": filter_name,
        "metrics": sorted(metrics),
        "doc_hash": f"hash-{doc_id}",
    }
    sample.update(metrics)
    return sample


def simple_evaluate(**kwargs):
    record = os.environ.get("FAKE_LM_EVAL_RECORD")
    if record:
        with open(record, "w") as f:
            json.dump(kwargs, f, default=str, sort_keys=True)
    tasks = kwargs["tasks"]
    limit = kwargs.get("limit")
    results, samples, versions, n_shot, n_samples, higher = {}, {}, {}, {}, {}, {}

    def take(n):
        return n if limit is None else min(n, int(limit))

    shots = kwargs.get("num_fewshot")
    shots = 0 if shots is None else shots
    if "fake_mc" in tasks:
        n = take(4)
        docs = list(range(n))
        samples["fake_mc"] = [
            _sample(d, "none", {m: _MC[m][d] for m in _MC}) for d in reversed(docs)]
        results["fake_mc"] = {
            "alias": "fake_mc",
            "acc,none": _mean(_MC["acc"][:n]),
            "acc_stderr,none": 0.25,
            "acc_norm,none": _mean(_MC["acc_norm"][:n]),
            "acc_norm_stderr,none": "N/A",
            "f1,none": 0.857,
            "f1_stderr,none": "N/A",
        }
        versions["fake_mc"] = 1.0
        n_shot["fake_mc"] = shots
        n_samples["fake_mc"] = {"original": 4, "effective": n}
        higher["fake_mc"] = {"acc": True, "acc_norm": True, "f1": True}
    if "fake_gen" in tasks:
        n = take(3)
        docs = list(range(n))
        samples["fake_gen"] = [
            _sample(d, f, {"exact_match": _GEN[f][d]})
            for f in _GEN for d in reversed(docs)]
        results["fake_gen"] = {
            "alias": "fake_gen",
            "exact_match,strict-match": _mean(_GEN["strict-match"][:n]),
            "exact_match_stderr,strict-match": 0.3,
            "exact_match,flexible-extract": _mean(_GEN["flexible-extract"][:n]),
            "exact_match_stderr,flexible-extract": 0.3,
        }
        versions["fake_gen"] = 3
        n_shot["fake_gen"] = shots
        n_samples["fake_gen"] = {"original": 3, "effective": n}
        higher["fake_gen"] = {"exact_match": True}
    if "fake_ppl" in tasks:
        n = take(2)
        docs = list(range(n))
        samples["fake_ppl"] = [
            _sample(d, "none", {"word_perplexity": list(_PPL[d]),
                                "bits_per_byte": [_PPL[d][0], _PPL_BYTES[d]]})
            for d in reversed(docs)]
        ll = sum(p[0] for p in _PPL[:n])
        words = sum(p[1] for p in _PPL[:n])
        nbytes = sum(_PPL_BYTES[:n])
        results["fake_ppl"] = {
            "alias": "fake_ppl",
            "word_perplexity,none": math.exp(-ll / words),
            "word_perplexity_stderr,none": "N/A",
            "bits_per_byte,none": -ll / nbytes / math.log(2),
            "bits_per_byte_stderr,none": "N/A",
        }
        versions["fake_ppl"] = "2.0"
        n_shot["fake_ppl"] = shots
        n_samples["fake_ppl"] = {"original": 2, "effective": n}
        higher["fake_ppl"] = {"word_perplexity": False, "bits_per_byte": False}
    if "fake_group" in tasks:
        results["fake_group"] = {"alias": "fake_group", "acc,none": 0.7}
        versions["fake_group"] = 0
        higher["fake_group"] = {"acc": True}
    return {
        "results": results,
        "configs": {},
        "versions": versions,
        "n-shot": n_shot,
        "higher_is_better": higher,
        "n-samples": n_samples,
        "samples": samples,
    }
