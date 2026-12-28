"""Reproduce offline ablations and the native timing matrix on CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.haunted_arch.bench import challenge
from tools.haunted_arch.blood import LAB

from .blood import instrument
from .data import HERE, OUT, TEST, TRAIN, archive, fit_mask, wave
from .evaluate import (
    aliases,
    attractors,
    compare_gates,
    count,
    episode,
    initial_gates,
    policies,
    regressions,
)
from .link import compile_cart
from .model import Net, attend
from .train import book, corrupt, fit_read
from .verify import RUNNER, measure

MODELS = ("small", "sparse", "large", "wide", "compact", "lean", "transfer")


def load(name):
    path = OUT / f"{name}.npz"
    return Net.load(path if path.exists() else HERE / "checkpoints" / path.name)


def settings(net):
    return dict(
        bits=net.bits,
        latches=net.latches,
        slots=net.slots,
        experts=len(net.expert),
        k=len(net.keys),
        top=net.top,
        support=count(net.keys[0]),
    )


def native():
    instrument(compile_cart(load("small"), OUT / "small.gb").build.symbols, RUNNER)
    for name in MODELS:
        net = load(name)
        cart = compile_cart(net, OUT / f"{name}.gb")
        for state in (None, LAB):
            for row in measure(net, cart, challenge(4800), state=state):
                yield dict(kind="native", model=name, **settings(net), **row)


def sweep(t, matches, run_native=True):
    """Isolate retrieval. Keep encoder, gates, router and experts frozen.

    Use exactly the same H3 fit and evaluation rows for every codebook.
    Control for capacity by reporting duplicate and unvisited keys.
    """
    rng = np.random.default_rng(346)
    use = fit_mask(len(t.x))
    fit = rng.choice(np.flatnonzero(use), 16384, replace=False)
    test = rng.choice(np.flatnonzero(~use), 4096, replace=False)
    if run_native:
        instrument(compile_cart(load("small"), OUT / "small.gb").build.symbols, RUNNER)
    for name in ("small", "large"):
        template = load(name)
        train = template.split(template.project(t.x[fit]))[0]
        queries = []
        for pct in (0, 10, 20, 30):
            noisy = corrupt(t.x[test], pct, np.random.default_rng(71))
            queries.append((pct, template.split(template.project(noisy))[0]))
        for k in (64, 256, 512, 1024):
            for support in (16, template.bits):
                keys, values = book(train, t.action[fit], k, support, 1989)
                for top in (1, 2):
                    net = replace(template, keys=keys, values=values, top=top)
                    config = settings(net)
                    original, clean = attend(queries[0][1], keys, values, top)
                    for pct, h in queries:
                        index, output = attend(h, keys, values, top)
                        command = output.argmax(1)
                        yield dict(
                            kind="retrieval",
                            **config,
                            pct=pct,
                            n=len(test),
                            unchanged=count(index == original),
                            same_action=count(command == clean.argmax(1)),
                            exact=count(command == t.action[test]),
                            equivalent=count(matches[test, command]),
                            distinct=len(np.unique(keys, axis=0)),
                            visited=len(np.unique(index)),
                        )
                    if run_native:
                        cart = compile_cart(net, OUT / "sweep.gb")
                        for row in measure(net, cart, challenge(2400)):
                            yield dict(kind="cost", **config, **row)


def offline(t, matches, empty):
    nets = [load("small"), load("large")]
    traces = {name: wave(name) for name in (TRAIN, *TEST)}
    yield dict(
        kind="input",
        n=len(t.x),
        h3_sha256=hashlib.sha256(t.x.tobytes()).hexdigest(),
        matches_sha256=hashlib.sha256(matches.tobytes()).hexdigest(),
        trace_sha256={
            k: hashlib.sha256(v.x.tobytes()).hexdigest() for k, v in traces.items()
        },
    )
    yield from initial_gates(traces[TRAIN], traces)
    yield from aliases(t, matches, empty, nets)
    yield from compare_gates(nets[0], t, traces[TRAIN], {"kanto": t, **traces})
    for name in MODELS:
        net = load(name)
        yield from policies(net, name, t, matches)
        for trace in TEST:
            yield from policies(net, name, traces[trace], name=trace)
        yield from regressions(net, name)
        yield dict(
            kind="weights",
            model=name,
            **settings(net),
            distinct=len(np.unique(net.keys, axis=0)),
            latch_router=count(net.router[:, net.bits : -4]),
            latch_expert=count(net.expert[:, :, net.bits : -4]),
            ring_router=count(net.router[:, -4:]),
            ring_expert=count(net.expert[:, :, -4:]),
        )
    for net in [*nets, load("compact")]:
        yield from episode(net, t, {name: traces[name] for name in TEST})
    compact = load("compact")
    noisy = replace(compact, read=fit_read(compact, t, 1989, augment=True))
    yield from episode(noisy, t, {name: traces[name] for name in TEST}, augment=True)
    yield from attractors(nets[0], t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("offline", "sweep", "native"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.out or OUT / f"{args.part}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.part == "native":
        stream = native()
    else:
        t, m, empty = archive()
        stream = sweep(t, m) if args.part == "sweep" else offline(t, m, empty)
    with path.open("w") as f:
        for row in stream:
            print(
                json.dumps(row, sort_keys=True, separators=(",", ":")),
                file=f,
                flush=True,
            )
    print(path)


if __name__ == "__main__":
    main()
