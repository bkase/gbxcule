"""Explore live Kanto from a self-trained parcel policy, then distill elites."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from gbxcule.rl.blood_cuda import sample_logprob
from gbxcule.rl.blood_dyna import KantoDyna
from gbxcule.rl.blood_kanto_env import (
    ROM_SHA,
    START_SHA,
    Frontier,
    KantoEnv,
    check_bank,
    cpu_phase,
    restore_buffers,
    share_gpu,
)
from gbxcule.rl.blood_kanto_policy import Scout
from gbxcule.rl.blood_kanto_terrain import CaveBoulders, OutdoorExits
from gbxcule.rl.blood_parcel_eval import CHECKPOINT
from gbxcule.rl.blood_ppo import FastDualLobeActorCritic

ROOT = Path("target/kanto")


def parcel_policy():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = FastDualLobeActorCritic(dyna=True)
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval()


@torch.no_grad()
def bootstrap():
    n = 512
    torch.manual_seed(6742)
    env = KantoEnv(n)
    net = parcel_policy()
    rng = torch.randint(1, 2**31 - 1, (n,), device="cuda", dtype=torch.int32)
    actions = torch.empty((544, n), device="cuda", dtype=torch.uint8)
    obs = torch.empty((545, n, 160), device="cuda")
    logp = torch.empty(n, device="cuda")
    value = torch.empty_like(logp)
    torch.cuda.set_sync_debug_mode("error")
    for i, a in enumerate(actions):
        obs[i].copy_(env.senses)
        s = env.senses[:, :48].contiguous()
        s[:, 11] = env.senses[:, 85] / 1536
        head, _ = net(env.pixels, s)
        sample_logprob(head, rng, a, logp, value)
        env.step(a)
        if i % 128 == 127:
            torch.cuda.set_sync_debug_mode("default")
            print(
                i + 1,
                env.senses[:, 9].sum().item(),
                env.senses[:, 51:54].amax(0).tolist(),
                flush=True,
            )
            share_gpu()
            torch.cuda.set_sync_debug_mode("error")
    torch.cuda.set_sync_debug_mode("default")
    obs[-1].copy_(env.senses)
    assert not env.live.trapped.item()
    print(
        "delivery",
        env.senses[:, 9].sum().item(),
        "dex",
        env.senses[:, 131].sum().item(),
    )
    torch.save(
        dict(
            observations=obs,
            actions=actions,
            machines=env.buffers(),
            root=START_SHA,
            rom=ROM_SHA,
            policy=hashlib.sha256(Path(CHECKPOINT).read_bytes()).hexdigest(),
        ),
        ROOT / "seed.pt",
    )


T = 16
N = 512
FIXED = 128
CAP = 2048
KEEP = 64


def to_gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.long)


def maps(s):
    return (s[..., 0] * 255).round().astype(np.int32)


def tiles(s):
    m, x, y = (s[..., :3] * 255).round().astype(np.int64).T
    return (s[:, 48].astype(np.int64) << 24) + (m << 16) + (x << 8) + y


def catch_progress(w, species):
    """Favor live wild encounters, then an actual addition to the party.

    Safari battles end on either capture or escape. Neither the encounter
    buffer nor the number of balls used establishes that a catch succeeded.
    """
    valid = np.arange(6) < w[:, 0x1163, None]
    names = w[:, 0x1164:0x116A]
    party = w[:, 0x116B : 0x116B + 44 * 6 : 44]
    caught = (valid & (names == species) & (party == species)).any(1)
    live = (w[:, 0x1057] == 1) & (w[:, 0xFE5] == species)
    live &= (w[:, 0xFE6] | w[:, 0xFE7]) != 0
    return np.where(caught, 160, 40 * live)


def hm_progress(w):
    """Rank menu exploration by the HMs actually found in a live bag.

    wCurItem is also used for party species and can be stale after a gift.
    Use the current list position and wMoveNum to disambiguate. A cursor
    or a dialogue never counts as learning the move in the environment.
    """
    items = w[:, 0x131E:0x1346:2]
    index = np.arange(20)[None, :]
    hm = (items >= 0xC4) & (items <= 0xC8) & (index < w[:, 0x131D, None])
    scroll = w[:, 0xC36, None].astype(int)
    cursor = w[:, 0xC26, None]
    saved = w[:, 0xC2C, None]
    visiting = ((index == scroll + cursor) & hm).any(1)
    selected = ((index == scroll + saved) & hm & (items == w[:, 0xF91, None])).any(1)
    skill = np.array([15, 19, 57, 70, 148])
    teaching = (
        hm & (skill[np.clip(items.astype(int) - 0xC4, 0, 4)] == w[:, 0x10E0, None])
    ).any(1)
    return 8 * visiting + 13 * selected + 34 * teaching


def hideout_progress(w):
    """Distinguish the Lift Key drop from possession and the boss reward."""
    flags = w[:, 0x1747 + 0x6A0 // 8]
    items = w[:, 0x131E:0x1346:2]
    occupied = (np.arange(20) < w[:, 0x131D, None]) & (w[:, 0x131F:0x1347:2] != 0)
    key = (occupied & (items == 0x4A)).any(1)
    scope = (occupied & (items == 0x48)).any(1)
    return (
        40 * ((flags & 0x40) != 0)
        + 100 * key
        + 25 * ((flags & 0x20) != 0)
        + 35 * ((flags & 0x80) != 0)
        + 100 * scope
    )


def saffron_access(w):
    """Rank a drink in the bag, then the actual guard permission bit."""
    items = w[:, 0x131E:0x1346:2]
    valid = (np.arange(20) < w[:, 0x131D, None]) & (w[:, 0x131F:0x1347:2] > 0)
    drink = (valid & (items >= 0x3C) & (items <= 0x3E)).any(1)
    passed = (w[:, 0x1728] & 0x40) != 0
    # The guard takes the drink before the dialogue sets the flag.
    gate = np.isin(w[:, 0x135E], (70, 73, 76, 79))
    return np.where(passed, 180, 105 * (drink | gate))


def sprite_distance(w, target):
    """Nearest matching live map sprite, accounting for the map border."""
    present = np.arange(15) < w[:, 0x14E1, None]
    dy = w[:, 0x214:0x300:16].astype(int) - 4 - w[:, 0x1361, None]
    dx = w[:, 0x215:0x300:16].astype(int) - 4 - w[:, 0x1362, None]
    return np.where(present & target, np.abs(dy) + np.abs(dx), 512).min(1)


def leader_progress(w):
    """Prefer nearby leader interactions and their battles before the badge."""
    # In a Gym, wMapSpriteExtraData stores OPP_ID_OFFSET + trainer class.
    gyms = {45: (29, 128), 157: (38, 16), 166: (39, 64), 178: (40, 32)}
    classes = np.zeros(256, dtype=int)
    badges = np.zeros(256, dtype=int)
    for gym, (trainer, badge) in gyms.items():
        classes[gym] = trainer
        badges[gym] = badge
    room = w[:, 0x135E]
    trainer = classes[room]
    distance = sprite_distance(w, w[:, 0x1504:0x1522:2] == trainer[:, None] + 200)
    near = 10 * np.maximum(0, 3 - distance)
    fighting = (w[:, 0x1057] == 2) & (w[:, 0x1031] == trainer)
    complete = (w[:, 0x1356] & badges[room]) != 0
    return (trainer > 0) * np.where(complete, 60, np.where(fighting, 21, near))


def pickup_progress(w, item):
    """Credit local encounters with the specified item ball in a live room."""
    picture = w[:, 0x110:0x200:16]
    target = (picture == 61) & (w[:, 0x1504:0x1522:2] == item)
    nearby = np.maximum(0, 14 - sprite_distance(w, target))
    occupied = (np.arange(20) < w[:, 0x131D, None]) & (w[:, 0x131F:0x1347:2] > 0)
    held = (occupied & (w[:, 0x131E:0x1346:2] == item)).any(1)
    return np.where(held, 75, 2 * nearby)


def field_progress(w, skill):
    """Reward a currently usable field move and its real effect on the world."""
    party = np.arange(6) < w[:, 0x1163, None]
    moves = w[:, 0x1173 + np.arange(6)[:, None] * 44 + np.arange(4)]
    field = w[:, 0xD3D:0xD41]
    count = w[:, 0xD41, None]
    valid = (np.arange(4) < count) & (count <= 4)
    if skill == "surf":
        move, badge = 57, 16
        shown = (valid & np.isin(field, [3, 4])).any(1)
        ready = (w[:, 0x1367] == 0) & (w[:, 0xFC6] == 0x14)
        active = w[:, 0x1700] == 2
    else:
        move, badge = 70, 8
        shown = (valid & (field == 5)).any(1)
        ready = w[:, 0x1367] == 17
        active = (w[:, 0x1728] & 1) != 0
    learned = (party & (moves == move).any(2)).any(1)
    usable = learned & ((w[:, 0x1356] & badge) != 0)
    return usable * np.where(
        active, 90, ready * (23 + 15 * shown) * (w[:, 0x1057] == 0)
    )


def rival_progress(w):
    """Keep a Route 22 encounter during the rival's long approach."""
    waiting = (w[:, 0x1747 + 1319 // 8] & 128) != 0
    encounter = (w[:, 0x135E] == 33) & (w[:, 0x160A] != 0)
    return 26 * (waiting & encounter)


def statue_progress(w):
    """Credit a visible Mansion switch before its dialogue changes the doors."""
    return 21 * ((w[:, 0x1367] == 22) & (w[:, 0xFC6] == 0x3D) & (w[:, 0x1057] == 0))


def silph_progress(w):
    """Reward the persistent door, rival and boss flags, independent of floor."""

    def flag(i):
        return (w[:, 0x1747 + i // 8] & (1 << (i % 8))) != 0

    # The closed door has tile 0x24 in the facility tileset. Look for
    # the same visual cue on either side, independently of the floor.
    locked = (w[:, 0x1367] == 22) & (w[:, 0xFC6] == 0x24) & (w[:, 0x1057] == 0)
    return (
        18 * locked
        + 38 * flag(1800)
        + 38 * flag(1801)
        + 125 * flag(1856)
        + 55 * flag(1928)
        + 150 * flag(1935)
    )


def door_progress(w, regions):
    """Prefer nearby exits to higher-value maps from the live warp table.

    Recompute the destination on each observation. This includes elevators
    whose two doors change together when a floor is selected. Map 0xff
    indicates a return through wLastMap, the last outdoor map.
    """
    warps = w[:, 0x13AF:0x142F].reshape(-1, 32, 4)
    room = w[:, 0x135E]
    target = warps[:, :, 3]
    target = np.where(target == 255, w[:, 0x1365, None], target)
    valid = (np.arange(32) < w[:, 0x13AE, None]) & (target != 255)
    gain = regions[target] - regions[room, None]
    distance = np.abs(warps[:, :, :2].astype(int) - w[:, None, 0x1361:0x1363]).sum(2)
    nearby = np.where(valid & (gain > 0), np.maximum(0, 20 - distance), 0).max(1)
    # Distinguish the loaded lift floor list from other menus occupying
    # the same scratch space. Only the actual door change earns full credit.
    floors = w[:, 0xC5C:0xC62:2]
    menu = ((room == 236) & (floors == [181, 207, 208]).all(1)) | (
        (room == 127) & (floors == [122, 123, 124]).all(1)
    )
    return np.maximum(nearby, 7 * menu)


def lift_progress(w, regions):
    """Credit a floor selected by the game before the actor leaves the lift.

    The two exit records are updated by the floor menu. Never set an exit,
    supply a menu index, or assume that entering the lift reached a floor.
    """
    room = w[:, 0x135E]
    first, second = w[:, 0x13B2], w[:, 0x13B6]
    ready = (room == 203) & (w[:, 0x13AE] == 2) & (first == second)
    # wElevatorWarpMaps is scratch memory outside the menu. Recognize all
    # three destination IDs together, independent of the current cursor.
    floors = np.sort(w[:, 0xC5C:0xC62:2], axis=1)
    menu = (floors == [199, 200, 202]).all(1)
    selected = np.clip((regions[first] - regions[room]) * 0.4, 0, 60)
    return np.where(ready, 8 * menu + selected, 0)


def bag_access(w, candidates):
    """Score proximity in a real item list, independent of inventory order."""
    index = np.arange(20)
    scroll = w[:, 0xC36, None].astype(int)
    line = scroll + w[:, 0xC26, None]
    # wListPointer must point to the actual bag and wListCount must
    # agree with the live inventory. Other menus share the cursor and
    # scroll fields. Rank partial progress through the observed listing.
    bag_list = (
        (w[:, 0xF8B] == 0x1D)
        & (w[:, 0xF8C] == 0xD3)
        & (w[:, 0x112A] == w[:, 0x131D])
        & (w[:, 0xC28] == 2)
    )
    distance = np.where(candidates, np.abs(index - line), 20).min(1)
    access = bag_list * (10 + 2 * np.maximum(0, 12 - distance))
    saved = candidates & (index == scroll + w[:, 0xC2C, None])
    selected = (saved & (w[:, 0x131E:0x1346:2] == w[:, 0xF91, None])).any(1)
    return np.where(candidates.any(1), np.maximum(access, 39 * selected), 0)


def medicine_progress(w, goal):
    """Score Full Restores in the real bag or their use on the lead."""
    items = w[:, 0x131E:0x1346:2]
    qty = w[:, 0x131F:0x1347:2]
    valid = (np.arange(20) < w[:, 0x131D, None]) & (qty > 0)
    doses = valid & (items == 0x10)
    units = (doses * qty).sum(1).astype(int)
    if goal == "buy":
        # Make room for a new stack, keep Revives, and prefer a
        # multi-battle supply. A pending quantity isn't a purchase.
        room = (w[:, 0x131D] < 20) | (units > 0)
        revive = (valid & (items == 0x35)).any(1)
        clerk = sprite_distance(w, w[:, 0x110:0x200:16] == 38)
        store = (w[:, 0xF8B] == 0x7B) & (w[:, 0xF8C] == 0xCF)
        spare = valid & ((items >= 0xC9) | (items == 0x31))
        selling = bag_access(w, spare)
        shopping = store & (w[:, 0xF94] == 2)
        selected = shopping & (w[:, 0xF91] == 0x10)
        money = w[:, 0x1347:0x134A].astype(int)
        balance = (10 * (money >> 4) + (money & 15)) @ np.array([10000, 100, 1])
        offer = w[:, 0xF96].astype(int)
        affordable = (offer > 0) & (3000 * offer <= balance)
        buying = 9 * shopping + selected * (
            14 + affordable * (10 + np.minimum(offer, 10))
        )
        return (
            60 * room
            + 12 * revive
            + 3 * np.maximum(0, 7 - clerk)
            + np.where(room, buying, selling)
            + 50 * (units > 0)
            + 12 * np.minimum(units, 10)
        )
    hp = 256 * w[:, 0x116C].astype(int) + w[:, 0x116D]
    maximum = 256 * w[:, 0x118D].astype(int) + w[:, 0x118E]
    healed = (hp == maximum) & (hp > 0) & (w[:, 0x116F] == 0)
    return np.where(healed, 100, bag_access(w, doses)) + 2 * np.minimum(units, 10)


def new_hm_progress(w):
    """Score access to HMs that no current party member has learned."""
    items = w[:, 0x131E:0x1346:2]
    occupied = (np.arange(20) < w[:, 0x131D, None]) & (w[:, 0x131F:0x1347:2] > 0)
    party = np.arange(6) < w[:, 0x1163, None]
    moves = w[:, 0x1173 + np.arange(6)[:, None] * 44 + np.arange(4)]
    goals = np.zeros_like(occupied)
    teaching = np.zeros(len(w), dtype=bool)
    for item, move in enumerate((15, 19, 57, 70, 148), start=0xC4):
        knows = (party & (moves == move).any(2)).any(1)
        needed = (items == item) & occupied & ~knows[:, None]
        goals |= needed
        teaching |= needed.any(1) & (w[:, 0x10E0] == move)
    return (w[:, 0x1057] == 0) * np.maximum(bag_access(w, goals), 48 * teaching)


def tm_progress(w, number, move):
    """Score access to a TM and the resulting move in the lead's record."""
    slots = np.arange(20) < w[:, 0x131D, None]
    owned = slots & (w[:, 0x131F:0x1347:2] > 0)
    target = owned & (w[:, 0x131E:0x1346:2] == 200 + number)
    learned = (w[:, 0x1163] > 0) & (w[:, 0x1173:0x1177] == move).any(1)
    # wMoveNum can survive cancelling an earlier attempt. Require the
    # machine's party menu before crediting the next teaching step.
    teaching = target.any(1) & (w[:, 0x10E0] == move) & (w[:, 0x107D] == 3)
    access = np.maximum(bag_access(w, target), teaching * (48 + 6 * (w[:, 0xF92] == 0)))
    return np.where(learned, 120, (w[:, 0x1057] == 0) * access)


def flute_progress(w):
    """Rank interactions with a sleeping Snorlax, independent of its location.

    Picture 67 is the one-based index of SnorlaxSprite in this ROM's
    SpriteSheetPointerTable. Sprite map coordinates include a 4-tile border.
    Only an adjacent object and a real inventory slot can give menu credit.
    """
    sprite = w[:, 0x110:0x200:16]
    present = (sprite == 67) & (np.arange(15) < w[:, 0x14E1, None])
    dy = w[:, 0x214:0x300:16].astype(int) - 4 - w[:, 0x1361, None]
    dx = w[:, 0x215:0x300:16].astype(int) - 4 - w[:, 0x1362, None]
    adjacent = (present & (np.abs(dx) + np.abs(dy) == 1)).any(1)
    index = np.arange(20)
    flute = (
        (w[:, 0x131E:0x1346:2] == 0x49)
        & (w[:, 0x131F:0x1347:2] > 0)
        & (index < w[:, 0x131D, None])
    )
    active = (w[:, 0x1057] == 0) & adjacent & flute.any(1)
    asleep = active * (22 + bag_access(w, flute))
    route12 = w[:, 0x1747 + 1166 // 8] >> 6
    route16 = w[:, 0x1747 + 1224 // 8] & 3
    event = np.where(
        w[:, 0x135E] == 23, route12, np.where(w[:, 0x135E] == 27, route16, 0)
    )
    encounter = (w[:, 0x1057] == 1) & (w[:, 0xFE5] == 0x84)
    # The wake-up flag is transient. The wild-battle penalty would
    # otherwise favor replaying the dialogue over entering the battle.
    awake = np.where(encounter, 78, np.where(event & 1, 65, asleep))
    return np.where(event & 2, 0, awake)


def tower_progress(w):
    """Score the scripted ghost encounter and rescue from live flags.

    The starter cannot use Normal damage against ghosts. On 5F, value
    the resources recovered by the game regardless of which tile gave
    them. The transient purified-zone flag alone is not a recovery.
    """
    room = w[:, 0x135E]
    battle = w[:, 0x1057]
    pp = w[:, 0x1188:0x118C] & 63
    reserves = np.log1p(pp.astype(float)).sum(1)
    restored = (room == 146) * (4 * reserves)
    encounter = (room == 147) & (battle == 1) & (w[:, 0xFE5] == 0x91)
    defeated = (w[:, 0x1747 + 271 // 8] & 128) != 0
    rescue = ((w[:, 0x1747 + 279 // 8] | w[:, 0x1747 + 1231 // 8]) & 128) != 0
    return restored + 25 * encounter + 65 * defeated + 100 * rescue


def trainer_progress(segment):
    """Accumulate only trainer damage and victories for branch selection."""
    hit = np.where(segment[1:, :, 56] == 2, segment[1:, :, 159], 0)
    # The win is registered on the first overworld step after the KO.
    won = np.where(segment[:-1, :, 56] == 2, np.diff(segment[:, :, 81], axis=0), 0)
    return 0.85 * hit.sum(0) + 20 * won.sum(0)


def lock_progress(w):
    """Prefer still-open locks over a past attempt that was reset."""
    flags = w[:, 0x1747 + 352 // 8]
    return 32 * ((flags & 2) != 0) + 85 * ((flags & 1) != 0)


def cut_progress(w):
    """Training bonus for an observed tree interaction in the overworld.

    Use the game's local collision tile. No location, direction or button
    is specified. wCutTile can outlive an interaction, so this is never a
    milestone. Subsequent exploration must establish a successful crossing.
    """
    # UsedCut in the validated cartridge (03:6f54) distinguishes the
    # outdoor tree from the gym tileset's tree. Ignore outdoor grass.
    tree = np.where(w[:, 0x1367] == 0, 0x3D, 0x50)
    valid = np.isin(w[:, 0x1367], [0, 7]) & (w[:, 0x1057] == 0)
    front = w[:, 0xFC6] == tree
    cut = w[:, 0xD4D] == tree
    return valid * np.where(cut, 65, 32 * front)


class ObservedTrees:
    """Rank encounters with trees and passages discovered in this run.

    wCutTile can persist after a different tree. Remember only obstacles
    actually seen ahead of a player. Occupying a formerly blocked cell
    provides stronger evidence than the presence of a stale item-use flag.
    """

    def __init__(self):
        self.seen = np.zeros((256, 256, 256), dtype=bool)

    def __call__(self, w):
        m, x, y = w[:, [0x135E, 0x1362, 0x1361]].astype(int).T
        facing = (w[:, 0x109] >> 2) & 3
        dx = np.array([0, 0, -1, 1])[facing]
        dy = np.array([1, -1, 0, 0])[facing]
        tileset = w[:, 0x1367]
        active = np.isin(tileset, [0, 7]) & (w[:, 0x1057] == 0)
        front = active & (w[:, 0xFC6] == np.where(tileset == 0, 0x3D, 0x50))
        tx, ty = x + dx, y + dy
        valid = front & (tx >= 0) & (ty >= 0) & (tx < 256) & (ty < 256)
        self.seen[m[valid], tx[valid], ty[valid]] = True
        return 14 * valid + 24 * (active & self.seen[m, x, y])


class MenuExploration:
    """Frequency bonus for uncommon menu contexts, independent of position."""

    def __init__(self, initial):
        self.counts = Counter(self.keys(initial))

    @staticmethod
    def keys(s):
        # Stage, text box, pause state, cursor, menu bounds, scroll and X.
        modes = s[:, [48, 38, 40, 66, 67, 68, 69, 149]]
        return (
            np.ascontiguousarray(modes, dtype=np.uint8).view(np.uint64).ravel().tolist()
        )

    def score(self, s):
        counts = np.array([self.counts[k] for k in self.keys(s)])
        return (s[:, 3] == 0) * (5 * s[:, 40] + 16 / np.sqrt(1 + counts / 4))

    def observe(self, s):
        self.counts.update(self.keys(s))


def evolution_progress(w):
    """Let a pending evolution compete with the earlier win on cancellation."""
    evolving = (
        (w[:, 0x1057] != 0)
        & ((w[:, 0xCD3] & 1) != 0)
        & (w[:, 0x1121] == 1)
        & (w[:, 0x116B] == 9)
        & (w[:, 0xFE6] == 0)
        & (w[:, 0xFE7] == 0)
    )
    return 55 * evolving + 95 * (w[:, 0x116B] == 154)


def remaining_health(s):
    active = np.where(s[:, 3] > 0, np.minimum(s[:, 54], s[:, 60]), s[:, 54])
    return np.clip(active / np.maximum(s[:, 55], 1), 0, 1)


def move_reserves(s, weights):
    """Value remaining uses of particular moves, independent of their slots."""
    return (weights[s[:, 72:76].astype(int)] * s[:, 76:80]).sum(1)


def archive_score(s):
    # Only applied at training branch boundaries. No navigation targets.
    return (
        s[:, 48] * 8
        + s[:, 50] * 30
        + s[:, 157] * 1.5
        + s[:, 156]
        + s[:, 82] * 1.5
        + s[:, 51] * 0.15
        - 0.004 * s[:, 85]
        - s[:, 87] * 8
    )


def fitness(s, focus):
    if focus == "explore":
        return archive_score(s)
    m = maps(s)
    # Change the *sampling objective*, never an action or emulator state.
    # Progress and survival dominate exploration when leveling.
    fight = s[:, 3]
    hp = np.where(fight > 0, np.minimum(s[:, 54], s[:, 60]), s[:, 54])
    healthy = remaining_health(s)
    exp = np.cbrt(s[:, 158].clip(0, 1000000))
    damage = s[:, 80]
    region = np.isin(m, [13, 50, 51, 47, 2, 54, 58]) * 10.0
    score = (
        s[:, 48] * 10
        + s[:, 50] * 100
        + s[:, 157] * 1.4
        + exp * 4
        + healthy * 4
        + s[:, 82] * 3
        + s[:, 51] * 0.2
        - 0.001 * s[:, 85]
        - s[:, 87] * 15
        + region
    )
    if focus in ("venture", "survey", "reserve"):
        # Shared campaign objective. The region bonus is applied separately.
        # Conserve scarce PP in reserve mode. Never reject a battle because
        # of depleted PP, which can also be stale during introductions.
        combat = focus != "survey"
        pp = np.log1p(s[:, 76:80]).sum(1)
        return (
            score
            - region
            + 60 * s[:, 48]
            + 3 * s[:, 51]
            + 20 * s[:, 82]
            + 0.85 * damage * combat
            + (16 if combat else -8) * (s[:, 56] == 2)
            - 6 * (s[:, 56] == 1)
            + 8 * healthy
            + 0.65 * s[:, 38]
            + (3 * pp if focus == "reserve" else 0)
            - 6 * (s[:, 146] != 0)
            - 70 * (hp == 0)
            - 60 * s[:, 87]
        )
    if focus == "cascade":
        return (
            score
            - region
            # The active-move buffer still describes the previous encounter
            # during a trainer introduction. Gate on PP only outside battle.
            + 45 * ((s[:, 76:80].sum(1) > 15) | (fight > 0))
            + np.isin(m, [3, 65]) * 18
            + (m == 65) * 28
            + 0.65 * damage
            + 16 * (s[:, 56] == 2)
            + 26 * s[:, 82]
            + 7 * healthy
            + 1.5 * s[:, 38]
            - 70 * (hp == 0)
        )
    if focus in ("exit", "daylight"):
        # Condition the new region objective on the acquired fossil. The
        # eastern and western halves of Route 4 share a single map ID.
        return (
            score
            - region
            + s[:, 120] * 160
            + (m == 60) * 16 * (focus == "exit")
            + (m == 15) * 55
            + np.isin(m, [3, 64, 65]) * 90
            + (m == 64) * 18
            + 0.6 * s[:, 76]
            + 6 * healthy
            + 2 * s[:, 38]
            - 5 * fight
        )
    if focus in ("fossil", "sustain", "attrition", "pressure"):
        if focus == "pressure":
            # Dispense with the conservation objective when it prevents
            # even the first turn against the next enemy.
            score += 1.5 * damage + 1.3 * s[:, 63]
        if focus == "sustain":
            active = np.where(fight > 0, s[:, 60], s[:, 54])
            healthy = 3 * np.clip(active / np.maximum(1, s[:, 55]), 0, 1)
        if focus == "attrition":
            # Accept an HP trade when it gets damage started. Scarce PP
            # still matters over a multi-opponent battle.
            score += 1.6 * damage + 2.8 * np.log1p(s[:, 76:80]).sum(1)
        return (
            score
            - region
            + (m == 61) * 45
            + (m == 3) * 150
            + s[:, 120] * 130
            + s[:, 55] * 0.5
            + 6 * healthy
            + 20 * s[:, 82]
            + 0.48 * damage
            + 11 * (s[:, 56] == 2)
            - 6 * (s[:, 56] == 1)
            - 70 * (hp == 0)
            - 5 * (s[:, 146] != 0)
        )
    if focus == "maze":
        # Returning to any floor is useful when its accessible component
        # differs from the one reached previously via another staircase.
        return (
            score
            - region
            + np.isin(m, [59, 60, 61, 3]) * 46
            + (m == 3) * 100
            + s[:, 120] * 120
            + s[:, 55]
            + 7 * healthy
            + 6 * s[:, 82]
            - 3 * fight
            - 70 * (hp == 0)
        )
    if focus == "depths":
        # Explore between battles. A max-HP increase at evolution counts even
        # when level and accumulated experience have not changed.
        return (
            score
            - region
            + np.isin(m, [59, 60, 61, 3]) * 45
            + np.isin(m, [60, 61, 3]) * 48
            + np.isin(m, [61, 3]) * 48
            + (m == 3) * 90
            + s[:, 120] * 100
            + s[:, 55] * 0.9
            + 8 * healthy
            + 7 * s[:, 82]
            - 6 * fight
            - 70 * (hp == 0)
        )
    if focus == "caves":
        # Preserve PP and credit new floors, encounters and fossil progress.
        # Only the parent/offspring selection sees these scores.
        return (
            score
            - region
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 60
            + (m == 68) * 5
            + np.isin(m, [59, 60, 61, 3]) * 24
            + np.isin(m, [60, 61, 3]) * 32
            + np.isin(m, [61, 3]) * 30
            + (m == 3) * 90
            + s[:, 120] * 100
            + s[:, 76] * 0.35
            + 6 * healthy
            + 0.16 * damage
            + 8 * (s[:, 56] == 2)
            - 5 * (s[:, 56] == 1)
            - 70 * (hp == 0)
        )
    if focus == "passage":
        # Conserve restored resources and favor region diversity over battles.
        return (
            score
            - region
            + np.isin(m, [2, 14, 15, 68, 59, 60, 61, 3]) * 10
            + np.isin(m, [14, 15, 68, 59, 60, 61, 3]) * 12
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 30
            + np.isin(m, [59, 60, 61, 3]) * 25
            + (m == 3) * 50
            + s[:, 76] * 0.95
            + s[:, 82] * 9
            - 3 * fight
        )
    if focus == "expedition":
        # Broad region rewards during branch selection. No tile targets or
        # map transitions supplied to either network.
        return (
            score
            - region
            + np.isin(m, [2, 14, 15, 68, 59, 60, 61, 3]) * 12
            + np.isin(m, [14, 15, 68, 59, 60, 61, 3]) * 22
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 23
            + np.isin(m, [59, 60, 61, 3]) * 25
            + (m == 3) * 50
            + 20 * s[:, 82]
            + 0.33 * damage
            + healthy * 6
            + 12 * (s[:, 56] == 2)
            - 5 * (s[:, 56] == 1)
            - 70 * (hp == 0)
            - 7 * (s[:, 146] != 0)
            + 0.15 * s[:, 76]
        )
    if focus in ("rest", "refuel"):
        return (
            score
            + (focus == "refuel") * 15 * s[:, 82]
            + 12 * (m == 2)
            + 25 * (m == 58)
            + 0.8 * s[:, 76]
            + healthy * 5
            - 4 * fight
            + 2 * s[:, 38]
        )
    if focus in ("leader", "tactics"):
        return (
            score
            + 70 * s[:, 83]
            + 15 * (m == 2)
            + 23 * (m == 54)
            + 22 * (s[:, 56] == 2)
            + 0.8 * damage
            + 7 * healthy
            + 30 * s[:, 82]
            + s[:, 38]
            - 70 * (hp == 0)
        )
    if focus == "duel":
        # Battle PP is stale during the opening animation. Don't compare it
        # against party PP, which changes during healing.
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [2, 54]) * 12
            + (m == 54) * 15
            + s[:, 82] * 24
            + healthy * 6
            + trainer * 18
            + 0.65 * damage
            + s[:, 38] * 1.5
            - 50 * (hp == 0)
            - 3 * (s[:, 146] != 0)
        )
    if focus == "gym":
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [2, 54]) * 12
            + (m == 54) * 15
            + s[:, 82] * 20
            + s[:, 76] * 0.24
            + healthy * 6
            + trainer * 14
            - 18 * (s[:, 76] < 15)
            + 0.6 * damage
            + 2 * s[:, 38]
            - 50 * (hp == 0)
            - 3 * (s[:, 146] != 0)
        )
    if focus in ("recover", "care"):
        return (
            score
            + np.isin(m, [47, 13, 2, 54, 58]) * 22
            + np.isin(m, [13, 2, 54, 58]) * 10
            + np.isin(m, [2, 54, 58]) * 12
            + (m == 58) * 12
            + s[:, 82] * 15
            + s[:, 76] * 0.7
            + healthy * 5
            - 4 * fight
            + 3 * s[:, 38] * (focus == "care")
        )
    if focus == "challenge":
        # Prefer challenging opponents in training and healthy survivors.
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [51, 47, 2, 54, 58]) * 10
            + np.isin(m, [47, 2, 54, 58]) * 25
            + np.isin(m, [2, 54, 58]) * 35
            + s[:, 82] * 30
            + s[:, 76] * 0.45
            - 3 * (s[:, 56] == 1)
            + trainer * (3 + s[:, 59] * 2.4)
            + 0.45 * damage
            + 5 * healthy
            - 40 * (hp == 0)
            - (s[:, 146] != 0) * 3
        )
    if focus == "trainers":
        # Training-only objective, distinguish trainers from wild encounters.
        return (
            score
            + np.isin(m, [51, 47, 2, 54, 58]) * 10
            + np.isin(m, [47, 2, 54, 58]) * 18
            + np.isin(m, [2, 54, 58]) * 14
            + s[:, 82] * 14
            + s[:, 76] * 0.12
            - 3 * (s[:, 56] == 1)
            + 10 * (s[:, 56] == 2)
            + 0.28 * damage
            + 4 * healthy
            - 20 * (hp == 0)
            - (s[:, 146] != 0) * 3
        )
    if focus == "forest":
        # Incentivize new areas, preserve PP for trainers.
        return (
            score
            + np.isin(m, [50, 51, 47, 2, 54, 58]) * 12
            + np.isin(m, [51, 47, 2, 54, 58]) * 12
            + np.isin(m, [47, 2, 54, 58]) * 14
            + np.isin(m, [2, 54, 58]) * 14
            + s[:, 76] * 0.22
            - 2.5 * fight
            + 4 * (s[:, 56] == 2)
            - (s[:, 146] != 0) * 6
        )
    if focus == "combat":
        return (
            score
            + damage * 0.22
            + fight * 2.5
            + np.isin(m, [51, 47, 2, 54, 58]) * 4.0
            + s[:, 86] * 2
            - (s[:, 146] != 0) * 2
        )
    return score


def log_row(g, s, elite, ids) -> dict:
    f = s[-1]
    m = maps(f)
    j = elite[0]
    return dict(
        gen=g,
        steps=(g + 1) * T * N + N * 544,
        maps={str(int(k)): int((m == k).sum()) for k in np.unique(m)},
        peak=dict(
            zip(
                (
                    "stage",
                    "badges",
                    "events",
                    "party_level",
                    "damage",
                    "wins",
                    "trainers",
                    "kos",
                    "lead",
                    "xp",
                ),
                f[:, [48, 50, 51, 53, 80, 81, 82, 86, 157, 158]]
                .max(0)
                .astype(int)
                .tolist(),
                strict=True,
            )
        ),
        best=int(ids[0]),
        elite=[
            int(m[j]),
            *(f[j, 1:3] * 255).round().astype(int).tolist(),
            *f[j, [56, 54, 57, 58, 157, 158, 85]].astype(int).tolist(),
        ],
        moves=f[j, 72:76].astype(int).tolist(),
        pp=f[j, 76:80].astype(int).tolist(),
        active_hp=int(f[j, 60]) if f[j, 3] else None,
    )


def hindsight(
    path: Path,
    start: int,
    goal: int | None,
    healing: bool,
    stable: bool = False,
    transfer_map: int | None = None,
    interaction: bool = False,
    supply=None,
):
    """Priority for branching near previously discovered inter-map transitions.

    Only live observations from this run are eligible. Never passed to the
    actor. Include several frames before a warp because map and position WRAM
    updates can straddle the decision boundary.
    """
    entries = Counter()
    contexts = Counter()
    predecessors = defaultdict(set)
    if goal is not None:
        for g in reversed(range(start)):
            data = torch.load(
                path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
            )
            obs = data["obs"].numpy()
            m = maps(obs)
            if supply is not None:
                # Estimate resources after prior successful recoveries. This
                # still works across runs that resume in a depleted battle.
                restored = (m == goal) & (obs[:, :, 156] == 1) & (obs[:, :, 3] == 0)
                if restored.any():
                    peers = obs[restored]
                    np.maximum.at(supply, peers[:, 72:76].astype(int), peers[:, 76:80])
                warped = m[:-1] != m[1:]
                for a, b in zip(m[:-1][warped], m[1:][warped], strict=True):
                    predecessors[int(b)].add(int(a))
            changes = (m[1:] == goal) & (m[:-1] != goal)
            if healing:
                # Discover healing interactions from prior HP/PP restoration.
                changes = (
                    (m[1:] == goal)
                    & (obs[1:, :, 54] > obs[:-1, :, 54])
                    & (obs[1:, :, 54] == obs[1:, :, 55])
                )
            for t, lane in zip(*np.where(changes), strict=True):
                for i in range(max(0, t - 2), t + 1):
                    key = tuple(np.rint(obs[i, lane, :3] * 255).astype(int))
                    entries[key] += 1
                    contexts[key, tuple(obs[i, lane, [32, 38, 40, 67]])] += 1
            if not stable and len(entries) >= 5:
                break
    if stable:
        # Isolated, torn coordinate reads get less support than actual
        # entrances. Keep the modal approach for each observed source map.
        modes = {}
        for key, _ in entries.most_common():
            modes.setdefault(key[0], key)
        entries = Counter(modes.values())
    print("Learned warp contexts", len(entries), flush=True)
    modes_by_tile = {}
    for (entry, context), _ in contexts.most_common():
        modes_by_tile.setdefault(entry, context)
    hops = np.full(256, 256)
    if goal is not None and supply is not None:
        hops[goal] = 0
        queue = deque([goal])
        while queue:
            target = queue.popleft()
            for source in predecessors[target]:
                if hops[source] == 256:
                    hops[source] = hops[target] + 1
                    queue.append(source)

    def priority(s):
        if goal is None or not entries:
            return np.zeros(len(s))
        m, x, y = np.rint(s[:, :3] * 255).astype(int).T
        value = np.zeros_like(x) if healing else (m == goal) * 14.0
        for key in entries:
            source, px, py = key
            if healing and transfer_map is not None:
                # Test whether a prior self-discovered healing context also
                # predicts an interaction in another Center.
                source = transfer_map
            distance = abs(x - px) + abs(y - py)
            scores = np.maximum(0, 11.0 - distance * (2.0 if healing else 0.45))
            if interaction:
                # Distinguish a dialogue with the nurse from the pause menu
                # at the same tile. Derive all four fields from prior heals.
                matches = s[:, [32, 38, 40, 67]] == modes_by_tile[key]
                scores += (distance == 0) * (matches @ np.array([4, 1, 3, 5]))
            value = np.maximum(value, (m == source) * scores)
        return value + np.maximum(0, 32 - 8 * hops[m])

    return priority


def walking_distance(path, start, goal, *, cross_maps=False, reverse_walks=False):
    """Graph distance from previously observed crossings, for ranking only.

    Build a reverse graph from directed one-tile transitions. A wall, NPC,
    or one-way ledge can make Manhattan distance a poor guide to revisits.
    """
    edges = defaultdict(set)
    entries = set()
    for g in range(start):
        data = torch.load(
            path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
        )
        obs = data["obs"].numpy()
        m, x, y = np.moveaxis(np.rint(obs[:, :, :3] * 255).astype(int), 2, 0)
        cells = (m << 16) | (x << 8) | y
        walk = (m[1:] == m[:-1]) & (
            np.abs(np.diff(x, axis=0)) + np.abs(np.diff(y, axis=0)) == 1
        )
        for a, b in zip(
            cells[:-1][walk].tolist(), cells[1:][walk].tolist(), strict=True
        ):
            edges[b].add(a)
            if reverse_walks:
                # A return along a previously walked corridor is a training
                # hypothesis. Ledges can make it wrong.
                edges[a].add(b)
        changed = (m[1:] == goal) & (m[:-1] != goal)
        for t, lane in zip(*np.where(changed), strict=True):
            # WRAM can change coordinates before the map ID.
            entries.update(cells[max(0, t - 2) : t + 1, lane].tolist())
        if cross_maps:
            for t, lane in zip(*np.where(m[:-1] != m[1:]), strict=True):
                # Bridge the transition only when the arrival map persists.
                if t >= 2 and t + 4 < len(m) and m[t + 1, lane] == m[t + 4, lane]:
                    edges[int(cells[t + 4, lane])].add(int(cells[t - 2, lane]))
    distance = dict.fromkeys(entries, 0)
    queue = deque(entries)
    while queue:
        target = queue.popleft()
        for source in edges[target]:
            if source not in distance:
                distance[source] = distance[target] + 1
                queue.append(source)
    print("Empirical return graph", len(distance), "reachable tiles", flush=True)

    def score(s):
        cells = tiles(s) & 0xFFFFFF
        steps = np.array([distance.get(k, 256) for k in cells.tolist()])
        if cross_maps:
            return np.where(maps(s) == goal, 45, np.maximum(0, 42 - 0.4 * steps))
        return np.where(maps(s) == goal, 24, np.maximum(0, 22 - 0.45 * steps))

    return score


def dispersal(path, start, axial_visits=None):
    """Explore beyond previously observed entry points, without target tiles."""
    entries = {}
    for g in range(start):
        part = torch.load(
            path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
        )
        loc = np.rint(part["obs"].numpy()[:, :, :3] * 255).astype(int)
        for t, i in zip(*np.where(loc[1:, :, 0] != loc[:-1, :, 0]), strict=True):
            # Ignore coordinates while the game updates the map header.
            if t + 4 < len(loc) and loc[t + 4, i, 0] == loc[t + 1, i, 0]:
                m, x, y = loc[t + 4, i]
                entries.setdefault(m, (x, y))
    centers = np.zeros((256, 2), dtype=int)
    known = np.zeros(256, dtype=bool)
    for m, xy in entries.items():
        centers[m] = xy
        known[m] = True

    direction = np.zeros_like(centers)
    if axial_visits:
        # Infer the long axis of each surveyed area from distinct tiles.
        # Prioritize the end farthest from the observed entry, even if the
        # other axis would give a larger Manhattan distance at a dead end.
        keys = np.fromiter(axial_visits, dtype=np.int64) & 0xFFFFFF
        keys = np.unique(keys)
        for location, entry in entries.items():
            cells = keys[keys >> 16 == location]
            if len(cells) < 8:
                continue
            coords = np.stack((cells >> 8 & 255, cells & 255), axis=1)
            lo, hi = np.quantile(coords, [0.02, 0.98], axis=0)
            axis = (hi - lo).argmax()
            direction[location, axis] = np.sign((lo + hi)[axis] - 2 * entry[axis])

    def score(s):
        coords = np.rint(s[:, :3] * 255).astype(int)
        m = coords[:, 0]
        if axial_visits is not None:
            projected = ((coords[:, 1:] - centers[m]) * direction[m]).sum(1)
            return np.clip(projected, -80, 80) * 1.8
        distance = np.abs(coords[:, 1:] - centers[m]).sum(1)
        return np.minimum(distance, 80) * 0.55 * known[m]

    return score


class Resupply:
    """Switch the parent selection objective after fights deplete resources.

    Learn PP maxima per move from the population. Observe both the approach
    and the actual recovery from earlier visits. Neither the objective nor
    its state is sent to either neural network at inference.
    """

    def __init__(
        self, path, start, center, previous=None, threshold=0.2, reverse_walks=False
    ):
        self.center = center
        self.threshold = threshold
        self.pp = np.zeros(256)
        self.arrive = hindsight(path, start, center, False, stable=True, supply=self.pp)
        self.heal = hindsight(path, start, center, True, interaction=True)
        self.distance = walking_distance(
            path, start, center, cross_maps=True, reverse_walks=reverse_walks
        )
        self.recovering = False
        self.since = -1
        if previous and previous["center"] == center:
            np.maximum(self.pp, previous["pp"], out=self.pp)
            self.recovering = previous["recovering"]
            self.since = previous["since"]

    def snapshot(self):
        return dict(
            center=self.center,
            pp=self.pp.tolist(),
            recovering=self.recovering,
            since=self.since,
        )

    def select(self, s, births, g, eligible):
        moves = s[:, 72:76].astype(int)
        pp = s[:, 76:80]
        explore = eligible & (births >= self.since)
        walking = explore & (s[:, 3] == 0) & (s[:, 54] > 0)
        if not walking.any():
            self.recovering = False
            return explore
        np.maximum.at(self.pp, moves[walking], pp[walking])
        # Compare reserves among peers who have won the same fights.
        stage = walking & (s[:, 48] == s[walking, 48].max())
        leaders = stage & (s[:, 82] == s[stage, 82].max())
        limits = self.pp[moves]
        ready = ((pp > self.threshold * limits) | (limits == 0)).all(1)
        ready &= s[:, 156] > 0.35
        if self.recovering:
            full = leaders & (maps(s) == self.center) & (s[:, 156] == 1)
            full &= (pp >= limits).all(1)
            if full.any():
                # Leave from a real recovery. From the next generation
                # onward all descendants must have a recovered parent.
                self.recovering = False
                self.since = g
                return full
        elif not (ready & leaders).any():
            self.recovering = True
        return leaders if self.recovering else explore

    def score(self, s):
        near = self.arrive(s)
        return (
            fitness(s, "survey")
            + near
            + self.heal(s)
            + self.distance(s)
            + 25 * (near > 0)
            + 15 * (maps(s) == self.center)
            + 0.3 * s[:, 76:80].sum(1)
        )


def floor_novelty(visits):
    """Capped distance to the nearest frequently visited cell on each map.

    Multiple disconnected areas can share a map ID. Freeze the exploration
    field for a few generations so a newly reached area remains attractive
    while the scout handles the first battle there. Rebuilding the field
    from updated visit counts also removes the bonus from dead ends.
    """
    field = np.full((256, 256, 256), 6, dtype=np.uint8)
    indices = np.array([k for k, v in visits.items() if v >= 3], dtype=np.int64)
    field.reshape(-1)[indices & 0xFFFFFF] = 0
    for m in np.unique(indices >> 16 & 255):
        grid = field[m]
        for _ in range(6):
            np.minimum(grid[1:], grid[:-1] + 1, out=grid[1:])
            np.minimum(grid[:-1], grid[1:] + 1, out=grid[:-1])
            np.minimum(grid[:, 1:], grid[:, :-1] + 1, out=grid[:, 1:])
            np.minimum(grid[:, :-1], grid[:, 1:] + 1, out=grid[:, :-1])

    def novelty(s):
        m, x, y = np.rint(s[:, :3] * 255).astype(int).T
        return field[m, x, y].astype(float)

    return novelty


def in_transition(s):
    """The new map ID can appear while WRAM still has the old coordinates."""
    return np.any(s[-3:-1, :, 0] != s[-1, :, 0], axis=0)


def eligible_slots(snapshot, before=None):
    """Limit an experiment to retained parents predating a generation.

    Use immutable node IDs because a previous revisit may have reset the
    age used for ranking. The mask persists until the ring is overwritten.
    """
    ids = snapshot["ids"].cpu().numpy()
    eligible = np.ones(len(ids), bool)
    if "eligible" in snapshot:
        eligible &= snapshot["eligible"].cpu().numpy()
    if before is not None:
        if not 0 <= before <= snapshot["gen"]:
            raise ValueError("Invalid starting generation")
        eligible &= (ids > 0) & (ids <= N + KEEP * before)
        if not eligible.any():
            raise ValueError("No retained parents before that generation")
    return eligible


def train(args):
    if args.revisit_before is not None and not args.revisit:
        raise ValueError("--revisit-before requires --revisit")
    if args.refresh and (args.refresh < 0 or not args.unexplored):
        raise ValueError("--refresh requires a positive interval and --unexplored")
    torch.manual_seed(7654)
    rng = np.random.default_rng(581)
    env = KantoEnv(N)
    env.base.group = args.group
    bank = Frontier(env, CAP)
    model = Scout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, fused=True)
    step_rng = torch.randint(1, 2**31 - 1, (N,), device="cuda", dtype=torch.int32)
    logp = torch.empty(N, device="cuda")
    value = torch.empty_like(logp)
    path = ROOT / args.name
    path.mkdir(exist_ok=True, parents=True)
    latest = path / "frontier.pt"
    supply_state = None
    eligible = np.ones(CAP, bool)
    if not latest.exists():
        data = torch.load(ROOT / "seed.pt", map_location="cuda", weights_only=True)
        assert data["root"] == START_SHA and data["rom"] == ROM_SHA
        model.pretrain(data["observations"], data["actions"])
        restore_buffers(env.buffers(), data["machines"])
        init = np.where(env.senses[:, 9].cpu().numpy() > 0)[0][:KEEP]
        if len(init) != KEEP:
            raise RuntimeError("Insufficient deliveries")
        bank.save(to_gpu(np.arange(KEEP)), to_gpu(init), to_gpu(init + 1))
        meta = np.zeros((CAP, 160), np.float32)
        meta[:KEEP] = env.senses.cpu().numpy()[init]
        births = np.full(CAP, -1)
        visits = {}
        start = 0
        del data
    else:
        state = torch.load(latest, map_location="cuda", weights_only=True)
        check_bank(path, state, seeds=N, keep=KEEP)
        restore_buffers(bank.data, state["bank"])
        bank.ids.copy_(state["ids"])
        restore_buffers(env.buffers(), state["roots"], slice(FIXED))
        births = state["births"].cpu().numpy()
        eligible = eligible_slots(state)
        visits = state["visits"]
        meta = bank.data["senses"].cpu().numpy()
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["gen"]
        if not args.revisit:
            supply_state = state.get("resupply")
        torch.cuda.set_rng_state(state["rng"].cpu())
        rng.bit_generator.state = state["numpy"]
        step_rng.copy_(state["step_rng"])
        del state
    if args.revisit:
        # Reuse an earlier generation's self-generated frontier with the
        # current actor. Never rewind the node ID or the continuous lanes.
        previous = torch.load(args.revisit, map_location="cuda", weights_only=True)
        if previous["gen"] > start or previous["gen"] < CAP // KEEP:
            raise ValueError("Expected a full bank from an earlier checkpoint")
        check_bank(path, previous, seeds=N, keep=KEEP)
        restore_buffers(bank.data, previous["bank"])
        bank.ids.copy_(previous["ids"])
        eligible = eligible_slots(previous, args.revisit_before)
        births = previous["births"].cpu().numpy() + start - previous["gen"]
        meta = bank.data["senses"].cpu().numpy()
        del previous
    with cpu_phase():
        if args.graph:
            if args.return_map is None:
                raise ValueError("--graph requires an observed --return-map")
            priority = walking_distance(
                path,
                start,
                args.return_map,
                cross_maps=args.stable,
                reverse_walks=args.reverse_walks,
            )
        elif (
            args.focus in ("rest", "refuel") or (args.restore_hp and args.stable)
        ) and args.return_map is not None:
            arrival = hindsight(path, start, args.return_map, False, args.stable)
            heal = hindsight(
                path,
                start,
                args.return_map,
                True,
                transfer_map=args.transfer_map,
                interaction=args.interaction,
            )

            def rest_priority(s):
                return arrival(s) + heal(s)

            priority = rest_priority
        else:
            priority = hindsight(
                path,
                start,
                args.return_map,
                args.restore_hp,
                args.stable,
                args.transfer_map,
                args.interaction,
            )

    dyna = KantoDyna() if args.dyna else None
    # Encourage trying more than one move against resistant opponents.
    # Discover the PP baseline by move ID from this bank, independent of slot.
    variety = None
    if args.focus in ("tactics", "sustain", "pressure") or args.variety:
        base_pp = np.zeros(256, dtype=np.float32)
        np.maximum.at(base_pp, meta[:, 72:76].astype(int), meta[:, 76:80])

        def move_diversity(s):
            pp = s[:, 76:80]
            spent = np.maximum(base_pp[s[:, 72:76].astype(int)] - pp, 0)
            diversity = 4.5 * (spent > 0).sum(1) - 0.2 * spent.sum(1)
            if args.focus == "sustain":
                # Marginal value increases when a move is close to depletion.
                # No move choice, PP restoration, or legal-action mask.
                diversity += 3.2 * np.log1p(pp).sum(1)
            return diversity

        variety = move_diversity

    spread = None
    if args.spread or args.axial:
        with cpu_phase():
            spread = dispersal(path, start, visits if args.axial else None)
    novelty_field = (
        floor_novelty(visits) if args.focus == "maze" or args.unexplored else None
    )
    if args.focus == "maze" and novelty_field is not None:

        def component_novelty(s):
            assert novelty_field is not None
            m = maps(s)
            return novelty_field(s) * (1.0 + 2 * (m == 60) + 4 * (m == 61))

        priority = component_novelty

    regions = np.zeros(256)
    for pair in args.region:
        location, bonus = pair.split("=")
        if not 0 <= int(location) < 256 or not np.isfinite(float(bonus)):
            raise ValueError(f"Invalid region bonus {pair}")
        regions[int(location)] = float(bonus)

    reserves = np.zeros(256)
    for pair in args.keep_pp:
        move, bonus = pair.split("=")
        if not 0 < int(move) < 256 or not np.isfinite(float(bonus)):
            raise ValueError(f"Invalid PP bonus {pair}")
        reserves[int(move)] = float(bonus)

    cycle = None
    if args.resupply is not None:
        with cpu_phase():
            cycle = Resupply(
                path,
                start,
                args.resupply,
                supply_state,
                args.pp_threshold,
                args.reverse_walks,
            )

    transient = np.zeros(CAP, dtype=bool)
    if args.settled:
        current_ids = bank.ids.cpu().numpy()
        for slot in range(0, CAP, KEEP):
            first = int(current_ids[slot])
            if first > N:
                g = (first - N - 1) // KEEP
                data = torch.load(
                    path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
                )
                transient[slot : slot + KEEP] = in_transition(data["obs"].numpy())

    menus = MenuExploration(meta) if args.menus else None
    context = None
    if args.gym_leader:
        context = leader_progress
    elif args.entrances:
        context = OutdoorExits(regions)
    elif args.boulders or args.drop:
        context = CaveBoulders(drop=args.drop)
    elif args.field_move:

        def field_score(w):
            return field_progress(w, args.field_move)

        context = field_score
    elif args.medicine:

        def medicine_score(w):
            return medicine_progress(w, args.medicine)

        context = medicine_score
    elif args.pickup is not None:

        def item_score(w):
            return pickup_progress(w, args.pickup)

        context = item_score
    elif args.rival:
        context = rival_progress
    elif args.statues:
        context = statue_progress
    elif args.silph:
        context = silph_progress
    elif args.saffron:
        context = saffron_access
    elif args.catch_species is not None:

        def catch_score(w):
            return catch_progress(w, args.catch_species)

        context = catch_score
    elif args.new_hm:
        context = new_hm_progress
    elif args.teach_tm:
        # TechnicalMachines in the same hash-checked ROM as the emulator.
        tm_move = Path("red.gb").read_bytes()[0x13773 + args.teach_tm - 1]

        def tm_score(w):
            return tm_progress(w, args.teach_tm, tm_move)

        context = tm_score
    elif args.hm:
        context = hm_progress
    elif args.cut:
        context = cut_progress
    elif args.lift:

        def lift_score(w):
            return hideout_progress(w) + lift_progress(w, regions)

        context = lift_score
    elif args.hideout:
        context = hideout_progress
    elif args.tower:
        context = tower_progress
    elif args.flute:
        context = flute_progress
    elif args.trees:
        context = ObservedTrees()
    elif args.locks:
        context = lock_progress
    events = {}
    for pair in args.event:
        flag, weight = pair.split("=")
        if not 0 <= int(flag) < 320 * 8 or not np.isfinite(float(weight)):
            raise ValueError(f"Invalid event bonus {pair}")
        events[int(flag)] = float(weight)

    if args.doors or args.evolve or events:
        other = context

        def field_context_score(w):
            score = other(w) if other else np.zeros(len(w))
            if args.doors:
                score = score + door_progress(w, regions)
            if args.evolve:
                score = score + evolution_progress(w)
            for flag, weight in events.items():
                score = score + weight * ((w[:, 0x1747 + flag // 8] >> (flag % 8)) & 1)
            return score

        context = field_context_score
    context_score = None
    if context is not None:
        context_score = context(bank.data["ram"][:, 8192:16384].cpu().numpy())

    # Relative to the inherited bank at the start of this experiment.
    # Same-generation branches can have different parents and battle types.
    earned = np.zeros(CAP) if args.trainer_credit else None
    if earned is not None and (
        args.focus not in ("reserve", "venture") or cycle is not None
    ):
        raise ValueError(
            "--trainer-credit requires reserve or venture without --resupply"
        )

    def objective(s):
        if cycle is not None and cycle.recovering:
            return cycle.score(s)
        m = maps(s)
        extra = priority(s)
        if args.graph and args.stable:
            # Don't give a higher-priority region a reason to turn back.
            extra = np.where(regions[m] > regions[args.return_map], 45, extra)
        if spread is not None:
            if args.graph:
                extra = extra + (m == args.return_map) * spread(s)
            else:
                extra = spread(s)
        if variety is not None:
            extra = extra + variety(s)
        if args.keep_pp:
            extra = extra + move_reserves(s, reserves)
        if menus is not None:
            extra = extra + menus.score(s)
        if args.unexplored and novelty_field is not None:
            extra = extra + args.unexplored * novelty_field(s)
        if earned is not None:
            # Remove the cumulative all-battle damage term in these two
            # objectives. Add trainer-only credit to each lineage below.
            extra = extra - 0.85 * s[:, 80]
        elif args.finish:
            # The unique trainer set can collide. Give branch selection
            # a reason to finish a fight even when its credit is suppressed.
            extra = extra + 20 * s[:, 81]
        if args.vitality:
            # Trading away most of the party for small immediate damage
            # can make the last opponent in a long battle unbeatable.
            extra = extra + args.vitality * remaining_health(s)
        return fitness(s, args.focus) + extra + regions[m]

    terminal = torch.zeros(T, N, dtype=torch.bool, device="cuda")
    obs = torch.empty((T + 1, N, 160), device="cuda")
    act = torch.empty((T, N), device="cuda", dtype=torch.uint8)
    lanes = to_gpu(np.arange(FIXED, N))
    share_gpu()
    for g in range(start, start + args.generations):
        if args.refresh and g > start and (g - start) % args.refresh == 0:
            novelty_field = floor_novelty(visits)
        filled = min((g + 1) * KEEP, CAP)
        b = meta[:filled]
        count = np.array([visits.get(int(k), 0) for k in tiles(b)])
        age = g - births[:filled]
        allowed = eligible[:filled].copy()
        if args.max_age:
            allowed &= age <= args.max_age
        if cycle is not None:
            allowed = cycle.select(b, births[:filled], g, allowed)
        if not allowed.any():
            raise ValueError("No eligible parents in the requested window")
        rank = objective(b) + 3 / (1 + count / 8) - np.log1p(age) * 1.2
        if args.settled:
            rank -= 60 * transient[:filled]
        if context_score is not None:
            rank += context_score[:filled]
        if earned is not None:
            rank += earned[:filled]
        rank[~allowed] = -np.inf
        if args.focus == "explore":
            rank -= 1.8 * b[:, 3]
        else:
            rank += 2.0 * (age == 1)
        parents = np.concatenate(
            [
                np.argmax(rank + rng.gumbel(size=(n, len(rank))) * temp, axis=1)
                for n, temp in [(256, 0.65), (128, 1.7)]
            ]
        )
        indices = to_gpu(parents)
        torch.cuda.set_sync_debug_mode("error")
        bank.branch(indices, lanes)
        with torch.no_grad():
            noise = torch.randn((N, 2, 8), device="cuda")
            scale = torch.rand((N, 1), device="cuda")
            for t, a in enumerate(act):
                s = env.senses
                obs[t].copy_(s)
                logits = model(s)
                if args.focus in (
                    "care",
                    "tactics",
                    "sustain",
                    "attrition",
                    "pressure",
                    "rest",
                    "refuel",
                    "survey",
                    "venture",
                    "reserve",
                ):
                    logits = logits * 0.58
                if args.focus in ("gym", "duel", "leader"):
                    logits = logits * 0.78
                if dyna is not None:
                    logits += dyna.model(s).clamp(-3, 3) * 0.4
                perturb = torch.where(
                    s[:, 3:4].bool(),
                    noise[:, 1] * (1 + 3 * scale),
                    noise[:, 0] * (0.3 + 2.8 * scale),
                )
                head = torch.cat((logits + perturb, s[:, 3:4]), 1)
                sample_logprob(head, step_rng, a, logp, value)
                env.step(a)
                terminal[t].copy_(env.done)
            obs[-1].copy_(env.senses)
        # Positive reinforcement for useful combat, including multi-turn credits.
        good = (obs[-1, :, 80] - obs[0, :, 80]).clamp(0, 1) + 2 * (
            obs[-1, :, 81] - obs[0, :, 81]
        )
        w = obs[:-1, :, 3] * good
        model.learn(opt, obs[:-1].flatten(0, 1), act.flatten(), w.flatten())
        if dyna is not None:
            dyna.update(obs, act, terminal)
        torch.cuda.set_sync_debug_mode("default")
        if env.live.trapped.item():
            raise RuntimeError("Emulator trapped")
        finished = terminal.any().item()
        s = obs[:, FIXED:].cpu().numpy()
        f = s[-1]
        key = tiles(f)
        novelty = np.array([visits.get(int(k), 0) for k in key])
        score = (
            objective(f)
            + 4 / (1 + novelty / 4)
            + 0.06 * s[1:, :, 37].sum(0)
            + rng.gumbel(size=len(f)) * 0.4
        )
        if args.settled:
            score -= 60 * in_transition(s)
        candidate_credit = None
        if earned is not None:
            candidate_credit = earned[parents] + trainer_progress(s)
            score += candidate_credit
        context_candidates = None
        candidate_ram = None
        if context is not None:
            candidate_ram = env.wram[FIXED:].cpu().numpy()
            context_candidates = context(candidate_ram)
            score += context_candidates
        if finished:
            # Retain a winning branch even if it ends mid-segment. Do not
            # start another generation or pass a reset edge to Dyna.
            score += (s[:, :, 141].max(0) > 0) * 1e6
        # Spread offspring across distinct tiles. Preserve some variants in battles.
        order = np.argsort(-score)
        _, first = np.unique(
            key[order] + (f[order, 56].astype(np.int64) << 32), return_index=True
        )
        elite = order[np.sort(first)[:KEEP]]
        if args.focus != "explore":
            # Preserve multiple policy variants at the same combat tile.
            elite = np.r_[order[:24], elite[~np.isin(elite, order[:24])]][:KEEP]
        if len(elite) < KEEP:
            elite = np.r_[elite, order[~np.isin(order, elite)][: KEEP - len(elite)]]
        if menus is not None:
            menus.observe(f)
        for k in key:
            visits[int(k)] = visits.get(int(k), 0) + 1
        slots = ((g + 1) * KEEP + np.arange(KEEP)) % CAP
        ids = N + 1 + g * KEEP + np.arange(KEEP)
        parent_ids = bank.parents[to_gpu(elite + FIXED)].cpu()
        bank.save(to_gpu(slots), to_gpu(elite + FIXED), to_gpu(ids))
        births[slots] = g
        eligible[slots] = True
        if args.settled:
            transient[slots] = in_transition(s)[elite]
        if context_score is not None and context_candidates is not None:
            context_score[slots] = context_candidates[elite]
        if earned is not None and candidate_credit is not None:
            earned[slots] = candidate_credit[elite]
        meta[slots] = f[elite]
        torch.save(
            dict(
                ids=torch.from_numpy(ids),
                parents=parent_ids,
                obs=torch.from_numpy(s[:, elite].copy()),
                actions=act[:, to_gpu(elite + FIXED)].cpu(),
            ),
            path / f"lineage-{g:05}.pt",
        )
        row = log_row(g, s, elite, ids)
        row["focus"] = args.focus
        if candidate_ram is not None:
            q = candidate_ram[elite[0]]
            row["field"] = dict(
                status=int(q[0x1728]),
                travel=int(q[0x1700]),
                lead=int(f[elite[0], 144]),
                status_effect=int(q[0x116F]),
                restores=sum(
                    int(q[0x131F + 2 * i])
                    for i in range(min(20, int(q[0x131D])))
                    if q[0x131E + 2 * i] == 0x10
                ),
                flags=[
                    flag for flag in events if q[0x1747 + flag // 8] & (1 << (flag % 8))
                ],
                bag=q[0x131E : 0x131E + 2 * min(20, int(q[0x131D])) : 2].tolist(),
            )
        if cycle is not None:
            row["recovering"] = cycle.recovering
        if g == start:
            row["settings"] = {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            }
        if dyna is not None:
            row["dyna"] = dyna.stats[:3].cpu().tolist()
            if row["dyna"][0]:
                raise RuntimeError("Kanto transition table full")
        print(json.dumps(row), flush=True)
        with (path / "train.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        pause = (path / "pause").exists()
        if finished or pause or g % 12 == 11 or g + 1 == start + args.generations:
            torch.save(
                dict(
                    gen=g + 1,
                    bank=bank.data,
                    ids=bank.ids,
                    roots={k: v[:FIXED].clone() for k, v in env.buffers().items()},
                    births=torch.from_numpy(births),
                    eligible=torch.from_numpy(eligible),
                    visits=visits,
                    resupply=cycle.snapshot() if cycle else None,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    rng=torch.cuda.get_rng_state(),
                    numpy=rng.bit_generator.state,
                    step_rng=step_rng,
                ),
                latest.with_suffix(".tmp"),
            )
            latest.with_suffix(".tmp").replace(latest)
        if finished:
            print(
                "Terminal segment at generation",
                g,
                "Hall of Fame lanes",
                torch.where(obs[:, :, 141].amax(0) > 0)[0].tolist(),
            )
            break
        if pause:
            (path / "pause").unlink()
            break
        if g + 1 < start + args.generations:
            share_gpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reverse-walks",
        action="store_true",
        help="Consider reverse walks in training return priorities",
    )
    parser.add_argument(
        "--settled",
        action="store_true",
        help="Downweight endpoints straddling a map transition",
    )
    parser.add_argument(
        "--pp-threshold",
        type=float,
        default=0.2,
        help="Request a return when reserves fall to this fraction",
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Rank revisits by empirical walking distance to --return-map",
    )
    parser.add_argument(
        "--resupply",
        type=int,
        metavar="CENTER",
        help="Prioritize an observed Center when HP or PP runs low",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=0,
        help="Restrict parents to the last N generations (zero uses the full bank)",
    )
    parser.add_argument(
        "--keep-pp",
        nargs="+",
        default=[],
        metavar="MOVE=BONUS",
        help="Training bonus per remaining PP for observed moves",
    )
    parser.add_argument(
        "--variety",
        action="store_true",
        help="Prefer diverse observed move use during combat",
    )
    parser.add_argument(
        "--group",
        action="store_true",
        help="Sort lanes by emulation key for each decision",
    )
    parser.add_argument(
        "--region",
        nargs="+",
        default=[],
        metavar="ID=BONUS",
        help="Training-only parent and offspring map bonuses",
    )
    parser.add_argument(
        "--interaction",
        action="store_true",
        help="Include facing and menu state in observed return contexts",
    )
    parser.add_argument(
        "--doors", action="store_true", help="Prefer nearby exits to better regions"
    )
    parser.add_argument(
        "--event",
        nargs="+",
        default=[],
        metavar="ID=BONUS",
        help="Score active event bits, including reversible switches",
    )
    field_context = parser.add_mutually_exclusive_group()
    field_context.add_argument(
        "--gym-leader", action="store_true", help="Prefer live Gym leader encounters"
    )
    field_context.add_argument(
        "--entrances", action="store_true", help="Use walkable outdoor exit distances"
    )
    field_context.add_argument(
        "--drop", action="store_true", help="Credit cave boulders at floor holes"
    )
    field_context.add_argument(
        "--boulders", action="store_true", help="Credit live cave boulder progress"
    )
    field_context.add_argument(
        "--field-move",
        choices=("surf", "strength"),
        help="Prioritize field move use with the appropriate badge and party",
    )
    field_context.add_argument(
        "--medicine",
        choices=("buy", "heal"),
        help="Prefer restocking Full Restores or recovery of the lead",
    )
    field_context.add_argument(
        "--pickup",
        type=int,
        choices=range(1, 256),
        metavar="ID",
        help="Prioritize a live item ball and acquisition in the bag",
    )
    field_context.add_argument(
        "--rival", action="store_true", help="Rank active Route 22 encounters"
    )
    field_context.add_argument(
        "--statues", action="store_true", help="Rank Mansion switch interactions"
    )
    field_context.add_argument(
        "--silph", action="store_true", help="Credit Silph events"
    )
    field_context.add_argument(
        "--saffron", action="store_true", help="Credit a vending drink and guard access"
    )
    field_context.add_argument(
        "--catch-species",
        type=int,
        choices=range(1, 191),
        metavar="ID",
        help="Rank wild encounters and party additions by internal species ID",
    )
    field_context.add_argument(
        "--flute",
        action="store_true",
        help="Credit local Poké Flute menu interactions and awakening Snorlax",
    )
    field_context.add_argument(
        "--tower",
        action="store_true",
        help="Credit resources on 5F, the ghost encounter and Mr. Fuji's rescue",
    )
    field_context.add_argument(
        "--lift",
        action="store_true",
        help="Include the hideout lift's selected destination",
    )
    field_context.add_argument(
        "--hideout",
        action="store_true",
        help="Credit the Lift Key, door and Silph Scope",
    )
    field_context.add_argument(
        "--locks", action="store_true", help="Prefer current lock state in Vermilion"
    )
    field_context.add_argument(
        "--cut", action="store_true", help="Explore interactions with cuttable tiles"
    )
    field_context.add_argument(
        "--trees",
        action="store_true",
        help="Rank visits to previously observed tree cells",
    )
    field_context.add_argument(
        "--teach-tm",
        type=int,
        choices=range(1, 51),
        metavar="NUMBER",
        help="Reward the lead acquiring the specified TM move",
    )
    field_context.add_argument(
        "--new-hm",
        action="store_true",
        help="Rank bag and teaching progress only for HMs the party does not know",
    )
    field_context.add_argument(
        "--hm",
        action="store_true",
        help="Rank attempts to access and teach HMs already in the bag",
    )
    parser.add_argument(
        "--menus",
        action="store_true",
        help="Explore uncommon menu contexts within this training invocation",
    )
    combat_credit = parser.add_mutually_exclusive_group()
    combat_credit.add_argument(
        "--trainer-credit",
        action="store_true",
        help="Score trainer damage and wins in this reserve or venture run",
    )
    combat_credit.add_argument(
        "--finish",
        action="store_true",
        help="Prioritize completed battles despite trainer hash collisions",
    )
    parser.add_argument(
        "--unexplored",
        type=float,
        default=0.0,
        help="Additional bonus per tile from prior well-explored areas, up to six",
    )
    parser.add_argument(
        "--refresh",
        type=int,
        default=0,
        help="Recompute distances for --unexplored every N generations (0 freezes)",
    )
    parser.add_argument(
        "--evolve", action="store_true", help="Prefer the fully evolved starter"
    )
    parser.add_argument(
        "--vitality",
        type=float,
        default=0.0,
        help="Additional survival bonus per full HP bar",
    )
    parser.add_argument(
        "--axial",
        action="store_true",
        help="Rank departures along the long axis inferred from visited tiles",
    )
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Favor distance from the first observed map entry",
    )
    parser.add_argument(
        "--stable",
        action="store_true",
        help="Use modal transition contexts, or connect stable warps with --graph",
    )
    parser.add_argument(
        "--restore-hp",
        action="store_true",
        help="Use healing contexts instead of map transitions",
    )
    parser.add_argument(
        "--return-map",
        type=int,
        help="Reweight training parents near prior visits to this map",
    )
    parser.add_argument(
        "--transfer-map",
        type=int,
        help="Test previously observed healing contexts in another Center",
    )
    parser.add_argument(
        "--revisit-before",
        type=int,
        help="Restrict --revisit to parents created before this generation",
    )
    parser.add_argument(
        "--revisit",
        type=Path,
        help="Reuse a prior bank with the current actor and continuous lanes",
    )
    parser.add_argument(
        "--dyna",
        action="store_true",
        help="Fit a fresh empirical model and auxiliary neural head",
    )
    parser.add_argument(
        "--focus",
        default="explore",
        choices=(
            "explore",
            "combat",
            "forest",
            "trainers",
            "challenge",
            "recover",
            "care",
            "gym",
            "duel",
            "leader",
            "tactics",
            "rest",
            "refuel",
            "passage",
            "expedition",
            "caves",
            "depths",
            "maze",
            "fossil",
            "sustain",
            "attrition",
            "pressure",
            "exit",
            "daylight",
            "cascade",
            "survey",
            "venture",
            "reserve",
        ),
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Generate seed.pt from live parcel-policy rollouts and exit",
    )
    parser.add_argument("--name", default="scout")
    parser.add_argument("--generations", type=int, default=60)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.bootstrap:
        bootstrap()
    else:
        train(args)
