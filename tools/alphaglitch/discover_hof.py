"""Goal-directed Go-Explore over button movies, using only in-game observations.

Each invocation is one resumable GPU burst. The pool is a cache. The durable
archive contains parent indices and input deltas, never emulator images.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.search import (
    BEDROOM,
    CACHE,
    HALL,
    SELECT,
    START,
    A,
    B,
    D,
    L,
    R,
    U,
    Work,
    batch,
    expand,
    hold,
    load,
    mash,
    movie,
    opening,
    runs,
    save,
)

STAGES = ["walk", "party", "bag", "door", "ending", "evolve"]
GAME = (
    "cur_map",
    "x",
    "y",
    "party_count",
    "bag_count",
    "text_box_id",
    "menu_cursor",
    "menu_swap",
    "pc_region_mask",
    "badges",
    "hof_flag",
    "credits_mons",
    "wram_hash",
)
EXTRA = {
    "keys": 0xCC29,
    "scroll": 0xCC36,
    "max": 0xCC28,
    "last": 0xD365,
    "warp_count": 0xD3AE,
    "warp_y": 0xD3AF,
    "warp_x": 0xD3B0,
    "arrival": 0xD3B1,
    "target": 0xD3B2,
    "target2": 0xD3B6,
    "id_hi": 0xD359,
    "id_lo": 0xD35A,
    "lead": 0xD164,
    "script": 0xD64B,
    "block": 0xD364,
}
DEX = 0xD2F7
POPCOUNT = np.array([x.bit_count() for x in range(256)], np.uint8)


def observations(gpu, n):
    raw = gpu.peek_wram([*EXTRA.values(), *range(DEX, DEX + 19)])[:n]
    extra = dict(zip(EXTRA, raw.T[: len(EXTRA)], strict=True))
    extra["owned"] = POPCOUNT[raw[:, len(EXTRA) :]].sum(axis=1)
    return extra


def state(t, extra, i):
    return {
        **{k: int(t[k][i]) for k in GAME},
        **{k: int(v[i]) for k, v in extra.items()},
    }


def events(nodes, i):
    chunks = []
    while i >= 0:
        node = nodes[i]
        chunks.append(node["delta"])
        i = node["parent"]
    return [e for chunk in reversed(chunks) for e in chunk]


def choose(indices, key, limit):
    """Select the fastest in each coarse niche before taking near duplicates."""
    groups = {}
    for i in indices:
        groups.setdefault(key(i), []).append(i)
    picked = []
    queues = list(groups.values())
    for j in range(limit):
        picked.extend(g[j] for g in queues)
        if len(picked) >= limit:
            break
        queues = [g for g in queues if len(g) > j + 1]
        if not queues:
            break
    return picked[:limit]


class Archive:
    def __init__(self, gpu, stage, rng):
        self.gpu, self.stage, self.rng = gpu, stage, rng
        self.n = gpu.count
        self.work = Work()
        number = STAGES.index(stage)
        rows = []
        if number:
            prev = load(CACHE / (STAGES[number - 1] + ".json"))
            self.nodes = prev["nodes"]
            self.active = prev["active"]
            if stage == "evolve":
                self.active = sorted(
                    {
                        j
                        for i in load(CACHE / "candidates.json")
                        for j in lineage(self.nodes, i)
                        if self.nodes[j]["stage"] == "approach"
                    }
                )
            scripts = [{"events": events(self.nodes, i)} for i in self.active]
        else:
            self.nodes = []
            rows = load(CACHE / "reboot.json")["rows"]
            scripts = [
                movie(bytes.fromhex(row["first"]), bytes.fromhex(row["second"]))
                for row in rows
            ]
            self.active = list(range(len(rows)))
        boots = [opening(s) for s in scripts]
        ids = np.arange(len(boots))
        self.work.play(gpu, [s[0] for s in boots], setup=True)
        gpu.power_cycle(ids)
        t = self.work.play(gpu, [s[1] for s in boots], setup=True)
        extra = observations(gpu, len(boots))
        for j, i in enumerate(self.active):
            obs = state(t, extra, j)
            if number:
                assert obs == self.nodes[i]["state"], (i, obs, self.nodes[i]["state"])
            else:
                self.nodes.append(
                    {
                        "state": obs,
                        "parent": -1,
                        "delta": scripts[i]["events"],
                        "stage": "root",
                        "total": rows[j]["total"],
                        "variant": rows[j]["variant"],
                    }
                )
        gpu.snapshot_to_pool(ids, ids)
        self.slots = dict(zip(self.active, ids.tolist(), strict=True))
        self.cells = {
            tuple(node["state"].values()): i for i, node in enumerate(self.nodes)
        }
        self.stats = []

    def assign(self, parents, count=None):
        # Sort siblings together to reduce SIMT divergence on menu/warp delays.
        n = self.n if count is None else count
        return np.repeat(parents, (n + len(parents) - 1) // len(parents))[:n]

    def grow(self, parents, seqs, label, tags=None):
        """Fork a whole generation, discard traps and reduce by minimum cost."""
        gpu = self.gpu
        n = len(seqs)
        slots = [self.slots[i] for i in parents]
        if n == self.n:
            gpu.fork(slots)
        else:
            gpu.restore_from_pool(slots, np.arange(n))
        data, lengths = batch(seqs)
        initial = gpu.telemetry()["frame"][:n].copy()
        gpu.play(data, lengths)
        t = gpu.telemetry()[:n]
        elapsed = t["frame"] - initial
        assert np.all((elapsed == lengths) | (t["trapped"] != 0))
        self.work.frames += int(elapsed.sum())
        self.work.trajectories += n
        e = observations(gpu, n)
        costs = np.array([self.nodes[i]["total"] for i in parents]) + elapsed
        seen = set()
        # WRAM hash disambiguates otherwise identical menus. Keep raw coordinates
        # even beyond map bounds. Retain old nodes as immutable trace ancestors.
        cols = [t[k].tolist() for k in GAME] + [v.tolist() for v in e.values()]
        keys = list(zip(*cols, strict=True))
        order = []
        for j in np.argsort(costs, kind="stable"):
            key = keys[j]
            if t["trapped"][j] or key in seen:
                continue
            seen.add(key)
            old = self.cells.get(key)
            if old is None or self.nodes[old]["total"] > costs[j]:
                order.append(int(j))
        self.stats.append(
            {
                "stage": label,
                "lanes": n,
                "distinct": len(seen),
                "traps": int(t["trapped"].sum()),
                "maps": dict(Counter(t["cur_map"].tolist()).most_common(20)),
            }
        )
        print(self.stats[-1], flush=True)
        self.pending = (parents, seqs, label, t, e, costs, tags)
        return order, t, e

    def archive(self, order, key, goal, beam=128):
        """Store diverse elites on device and return promising parents for a fork."""
        parents, seqs, label, t, e, costs, tags = self.pending
        candidates = [i for i in order if goal(i)]
        if not candidates:
            raise RuntimeError(f"No {label} survivors")
        chosen = choose(candidates, key, beam)
        # Keep off-goal cells too, including novel maps and menu states.
        slots = choose(order, key, min(len(order), self.gpu.pool_size))
        lanes = list(dict.fromkeys(chosen + slots))[: self.gpu.pool_size]
        self.gpu.snapshot_to_pool(lanes, np.arange(len(lanes)))
        self.slots = {}
        self.source_lanes = {}
        for slot, j in enumerate(lanes):
            parent = int(parents[j])
            obs = state(t, e, j)
            node = {
                "parent": parent,
                "stage": label,
                "state": obs,
                "total": int(costs[j]),
                "delta": runs(seqs[j]),
                "variant": self.nodes[parent]["variant"],
            }
            if tags is not None:
                node["action"] = tags[j]
            index = len(self.nodes)
            self.nodes.append(node)
            self.cells[tuple(obs.values())] = index
            self.slots[index] = slot
            self.source_lanes[index] = j
        self.active = list(self.slots)[: len(chosen)]
        self.stats[-1].update(
            survivors=len(candidates), archived=len(lanes), expanded=len(chosen)
        )
        print(
            label,
            len(candidates),
            "survivors",
            len(lanes),
            "archived",
            self.nodes[self.active[0]]["total"],
            "ticks",
            flush=True,
        )
        return self.active

    def checkpoint(self):
        save(
            CACHE / (self.stage + ".json"),
            {
                "nodes": self.nodes,
                "active": self.active,
                "work": self.work.report(),
                "stats": self.stats,
            },
        )
        print(self.stage, self.work.report(), flush=True)

    def obs(self, i):
        return self.nodes[i]["state"]


def walk(q):
    """Explore approaches to the stairs, then the newly observed exterior doors."""
    parents = q.assign(q.active)
    seqs = []
    for i, p in enumerate(parents):
        s = q.obs(p)
        dx = s["warp_x"] - s["x"]
        dy = s["y"] - s["warp_y"]
        split = int(q.rng.integers(0, max(dx, 1) + 1))
        a, b, c = map(int, q.rng.integers(-8, 14, 3))
        movement = hold(R, max(0, 16 * split + a)) + hold(U, max(1, 16 * dy + b))
        movement += hold(R, max(0, 16 * (dx - split) + c))
        if i % 8 == 0:
            movement = hold(U, abs(a)) + movement + hold(D, abs(b))
        seqs.append(movement + bytes(int(q.rng.integers(29, 91))))
    order, t, e = q.grow(parents, seqs, "stairs")

    def interior(j):
        return (
            t["cur_map"][j] != BEDROOM
            and e["target"][j] == 255
            and e["warp_count"][j] > 0
        )

    stairs = q.archive(
        order,
        lambda j: (t["cur_map"][j], t["x"][j], t["y"][j], e["id_hi"][j], e["id_lo"][j]),
        interior,
        96,
    )
    parents = q.assign(stairs)
    seqs = []
    for p in parents:
        s = q.obs(p)
        dy = s["warp_y"] - s["y"]
        dx = s["x"] - s["warp_x"]
        a, b, c = map(int, q.rng.integers([-8, -52, 0], [40, 18, 26]))
        seqs.append(
            hold(D, max(2, dy * 17 + a)) + hold(L, max(1, dx * 17 + b)) + bytes(c)
        )
    order, t, e = q.grow(parents, seqs, "approach")

    def near_door(j):
        return (
            e["target"][j] == 255
            and e["warp_y"][j] == t["y"][j]
            and int(t["x"][j]) - int(e["warp_x"][j]) in range(5)
        )

    q.archive(
        order,
        lambda j: (t["cur_map"][j], t["x"][j], t["y"][j], e["id_hi"][j], e["id_lo"][j]),
        near_door,
        160,
    )


def scroll(count, period=5):
    return (hold(D if count >= 0 else U, 2) + bytes(period - 2)) * abs(count)


def party(q):
    """Search slot pairs and timings across out-of-bounds party records."""
    parents = q.assign(q.active)
    seqs, tags = [], []
    for i in range(q.n):
        a, b, c, d = map(int, q.rng.integers(1, 14, 4))
        # Bias towards overlapping WRAM fields without fixing any successful
        # pair. A party record is 44 bytes, nicknames and OT names are 11.
        if i % 5:
            b = int(q.rng.integers(9, 12))
            c = int(q.rng.choice([b - 1, b, b + 1]))
            d = int(q.rng.choice([b, c + 1, c - 1, d]))
            a = min(a, 9)
        if a == b:
            a = 2
        if c == d:
            d = c - 1
        if i % 8 == 0:
            c = d = b
        period = 5 if i % 6 else int(q.rng.choice([3, 4, 6]))
        delay = int(q.rng.integers(29, 46))

        def swap(start, end, step=period):
            return (
                hold(A, 4)
                + hold(D, 4)
                + hold(A, 15)
                + scroll(end - start, step)
                + hold(A, 4)
            )

        seq = hold(START, int(q.rng.integers(20, 26))) + hold(A, 26) + bytes(1)
        seq += scroll(a - 1, period) + swap(a, b) + bytes(delay)
        if c != d:
            seq += scroll(c - b, period) + swap(c, d) + bytes(delay)
        seq += (
            hold(B, int(q.rng.integers(38, 48)))
            + hold(D, 4)
            + hold(A, int(q.rng.integers(23, 42)))
        )
        seqs.append(seq)
        tags.append([a, b, c, d] if c != d else [a, b])
    order, t, e = q.grow(parents, seqs, "switches", tags)

    def viable(j):
        # The dex rating table falls off the end at 152. The first FF
        # terminates the Hall presentation instead of showing glitch monsters.
        return (
            t["bag_count"][j] >= 36
            and e["keys"][j] == 7
            and e["owned"][j] <= 151
            and e["lead"][j] == 255
            and t["menu_cursor"][j] == 0
            and t["cur_map"][j] != BEDROOM
        )

    def niche(j):
        return (
            t["x"][j],
            e["owned"][j],
            e["id_hi"][j],
            e["id_lo"][j],
            t["bag_count"][j],
            tuple(tags[j]),
        )

    q.archive(order, niche, viable, 256)


def bag(q):
    """Discover the scroll and selection schedule from exposed inventory bytes."""
    parents = q.assign(q.active)
    seqs = []
    for _ in range(q.n):
        # Red's list auto-repeat is faster with a new edge for the first
        # two items. Glitch names make a fixed frames-per-slot model unreliable.
        start = scroll(int(q.rng.integers(0, 3)))
        seqs.append(start + hold(D, int(q.rng.integers(136, 592))))
    order, t, e = q.grow(parents, seqs, "inventory")
    cursor = t["menu_cursor"].astype(int) + e["scroll"]
    # Read only the highlighted item and quantity, no edits or assumed index.
    bag = q.gpu.peek_wram(np.arange(0xD31E, 0xD31E + 512)).reshape(q.n, 256, 2)
    contents = bag[np.arange(q.n), cursor % 256]

    def useful(j):
        return (
            e["keys"][j] == 7
            and 0 < cursor[j] < t["bag_count"][j]
            and HALL in contents[j]
        )

    def diversity(j):
        return (
            t["x"][j],
            e["block"][j],
            cursor[j],
            *contents[j],
            e["owned"][j],
            e["id_hi"][j],
        )

    eligible = q.archive(order, diversity, useful, 192)
    items = {k: contents[q.source_lanes[k]] for k in eligible}
    parents = q.assign(eligible)
    seqs, tags = [], []
    for i, p in enumerate(parents):
        selected = items[p]
        item = q.obs(p)["menu_cursor"] + q.obs(p)["scroll"]
        select = int(q.rng.integers(4, 27))
        # The last-map byte is a quantity. Warp destinations occupy item
        # IDs. Sample both, as well as nearby slots and a random background.
        if selected[1] == HALL:
            scroll_time = int(q.rng.integers(58, 127))
        else:
            scroll_time = int(q.rng.integers(790, 1260))
        if i % 13 == 0:
            scroll_time = int(q.rng.integers(1, 380))
        if i % 17 == 0:
            amount = int(q.rng.integers(1, 32))
            seq = hold(A, 14) + hold(D, 5) + hold(A, 16) + scroll(1 - amount)
            seq += hold(A, 7) + bytes(20) + mash(55)
            tag = ["toss", item, amount]
        else:
            seq = (
                hold(SELECT, select)
                + hold(D, scroll_time)
                + hold(SELECT, int(q.rng.integers(11, 29)))
            )
            tag = ["swap", item, *map(int, selected)]
        seq += hold(B, int(q.rng.integers(36, 56))) + hold(
            START, int(q.rng.integers(12, 40))
        )
        seqs.append(seq)
        tags.append(tag)
    order, t, e = q.grow(parents, seqs, "bag", tags)

    def warp(j):
        return (
            e["last"][j] == HALL or e["target"][j] == HALL or e["target2"][j] == HALL
        ) and e["keys"][j] == 0xCB

    def niche(j):
        return (
            t["x"][j],
            t["y"][j],
            e["last"][j],
            e["target"][j],
            e["target2"][j],
            e["owned"][j],
            e["scroll"][j],
            e["block"][j],
        )

    q.archive(order, niche, warp, 160)


def door(q):
    """Approach and cross a changed exit. Reject byte-only Hall false positives."""
    parents = q.assign(q.active)
    seqs = []
    for p in parents:
        s = q.obs(p)
        x = s["warp_x"] + int(q.rng.integers(0, 2))
        dx = x - s["x"]
        walk = hold(
            R if dx > 0 else L, max(0, 17 * abs(dx) + int(q.rng.integers(-20, 30)))
        )
        wait = bytes(int(q.rng.integers(0, 22)))
        down = hold(D, int(q.rng.integers(36, 119)))
        seqs.append(wait + walk + down)
    order, t, e = q.grow(parents, seqs, "exit")

    def hall(j):
        return (
            t["cur_map"][j] == HALL
            and e["script"][j] == 1
            and e["warp_count"][j] == 2
            and t["x"][j] in (4, 5)
        )

    def niche(j):
        return (
            e["last"][j],
            t["x"][j],
            t["y"][j],
            e["owned"][j],
            e["id_lo"][j],
            parents[j],
        )

    q.archive(order, niche, hall, 128)


def lineage(nodes, i):
    path = []
    while i >= 0:
        path.append(i)
        i = nodes[i]["parent"]
    return path[::-1]


def ending(q):
    """Roll out Oak and verify progression in two separate credit windows."""
    parents = q.assign(q.active, min(1024, q.n))
    seqs = []
    for i in range(len(parents)):
        pulse = [(A, B), (B, A), (A, B), (B, A), (A, 0), (A, B), (A, 0), (B, A)][i % 8]
        seqs.append(mash(1910, *pulse))
    order, t, e = q.grow(parents, seqs, "oak")

    def complete(j):
        return (
            t["cur_map"][j] == HALL
            and t["hof_flag"][j] == 1
            and 1 <= t["credits_mons"][j] <= 3
        )

    hall = q.archive(order, lambda j: (parents[j], t["credits_mons"][j]), complete, 128)
    parents = np.array(hall)
    order, t, e = q.grow(parents, [bytes(505)] * len(parents), "credits")

    def advanced(j):
        return (
            t["cur_map"][j] == HALL
            and t["hof_flag"][j] == 1
            and q.obs(parents[j])["credits_mons"] < t["credits_mons"][j] <= 6
        )

    q.archive(order, lambda j: (e["id_lo"][j], e["last"][j], parents[j]), advanced, 128)
    choices = []
    seen = set()
    for i in q.active:
        path = lineage(q.nodes, i)
        steps = {q.nodes[k]["stage"]: q.nodes[k] for k in path}
        key = tuple(steps["switches"]["action"]), steps["bag"]["state"]["last"]
        if key in seen:
            continue
        seen.add(key)
        choices.append(i)
    print("swap proposals for crossover", len(choices), flush=True)
    save(CACHE / "candidates.json", choices)


def evolve(q):
    """Crossover at menu boundaries and mutate hold lengths in winning lines."""
    paths = [lineage(q.nodes, i) for i in load(CACHE / "candidates.json")]
    base = [{q.nodes[i]["stage"]: i for i in path} for path in paths]
    seeds = sorted(set(r["approach"] for r in base))
    fixed = {p: [j for j, r in enumerate(base) if r["approach"] == p] for p in seeds}
    parents = q.assign(seeds)
    seqs, tags = [], []
    # Segments remain semantically meaningful even when timings differ.
    # Crossover exchanges inventory, bag and exit suffixes between siblings.
    for lane, p in enumerate(parents):
        rows = fixed[p]
        mom = rows[lane % len(rows)]
        dad = int(q.rng.integers(len(base)))
        cross = int(q.rng.integers(1, 5))
        trail = []
        for j, stage in enumerate(("switches", "inventory", "bag", "exit")):
            source = base[mom if j < cross else dad]
            trail += q.nodes[source[stage]]["delta"]
        masks, durations = map(list, zip(*trail, strict=True))
        for _ in range(int(q.rng.integers(1, 9))):
            j = int(q.rng.integers(len(trail)))
            # Prefer removing waits around text boxes while preserving edges.
            shift = int(q.rng.integers(-min(durations[j], 14), 3))
            durations[j] = max(0, durations[j] + shift)
        seqs.append(expand(zip(masks, durations, strict=True)))
        tags.append([mom, dad, cross])
    order, t, e = q.grow(parents, seqs, "mutate", tags)

    def hall(j):
        return (
            t["cur_map"][j] == HALL
            and e["script"][j] == 1
            and e["warp_count"][j] == 2
            and e["owned"][j] <= 151
            and e["lead"][j] == 255
            and e["last"][j] == HALL
        )

    q.archive(order, lambda j: (tags[j][0], e["owned"][j], t["y"][j]), hall, 64)
    parents = np.array(q.active)
    order, t, e = q.grow(parents, [mash(1950, A, B)] * len(parents), "mutant-oak")

    def complete(j):
        return (
            t["cur_map"][j] == HALL
            and t["hof_flag"][j] == 1
            and 1 <= t["credits_mons"][j] <= 3
        )

    q.archive(order, lambda j: parents[j], complete, 32)
    parents = np.array(q.active)
    order, t, e = q.grow(parents, [bytes(505)] * len(parents), "mutant-roll")

    def advanced(j):
        return (
            t["cur_map"][j] == HALL
            and t["hof_flag"][j] == 1
            and q.obs(parents[j])["credits_mons"] < t["credits_mons"][j] <= 6
        )

    q.archive(order, lambda j: parents[j], advanced, 16)
    save(CACHE / "mutants.json", q.active[:2])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--lanes", type=int, default=32768)
    p.add_argument("--seed", type=int, default=7302)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run the search with assertions enabled")
    with Engine(args.lanes, pool_size=4096) as gpu:
        q = Archive(gpu, args.stage, np.random.default_rng(args.seed))
        globals()[args.stage](q)
        q.checkpoint()


if __name__ == "__main__":
    main()
