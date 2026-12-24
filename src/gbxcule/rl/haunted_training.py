"""Online PPO with an optional empirical Q critic for long-horizon credit."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from gbxcule.rl.blood_cuda import fused_gae, launch, sample_logprob
from gbxcule.rl.blood_dyna import CAPACITY, MODES, OUTCOMES
from gbxcule.rl.blood_haunted_env import GpuLease, HauntedEnv, lane_rng
from gbxcule.rl.haunted_model import (
    UNIT,
    AsymmetricValue,
    IntegerPolicy,
    Student,
    Teacher,
)
from gbxcule.rl.haunted_spec import HauntedConfig


class EmpiricalCritic:
    """Dyna backups of actual transitions. No inferred edges or terrain model."""

    def __init__(self, counts: Path | None):
        self.keys = torch.zeros(CAPACITY, 2, device="cuda", dtype=torch.int)
        self.rows = torch.zeros(
            CAPACITY, MODES, 8, OUTCOMES, 2, device="cuda", dtype=torch.int
        )
        self.stats = torch.zeros(2, device="cuda", dtype=torch.int)
        self.values = torch.zeros(2, CAPACITY, MODES, device="cuda")
        self.scores = torch.zeros(CAPACITY, MODES, 8, device="cuda")
        if counts:
            # Optional experience from an earlier Blood PPO run. Discard its
            # model, optimizer, and value predictions. Recompute all Q values.
            archive = torch.load(counts, weights_only=True, map_location="cpu")["fit"]
            self.keys.copy_(archive["keys"])
            self.rows.copy_(archive["rows"])

    def update(self, senses: Tensor, actions: Tensor, done: Tensor, delivered: Tensor):
        launch(
            "fit",
            actions.numel(),
            actions.shape[1],
            senses,
            actions,
            done,
            delivered,
            self.keys,
            self.rows,
            self.stats,
            self.values,
            self.scores,
            0.992,
            650.0,
            15.0,
            75.0,
        )
        if self.stats[0].item():
            raise RuntimeError("Empirical critic location table full")
        # Train both screen-only heads wherever there is supporting experience.
        # These targets never enter the live policy forward call.
        features = senses[:-1].reshape(-1, 48).clone()
        scores = []
        for stage in (0, 1):
            features[:, 39] = stage
            q = features.new_empty((len(features), 8))
            launch("haunted_q", len(features), features, self.keys, self.scores, q)
            scores.append(q)
        return torch.stack(scores, dim=1)


def sample(logits: Tensor, rng: Tensor):
    action = torch.empty_like(rng, dtype=torch.uint8)
    logp = logits.new_empty(len(rng))
    head = F.pad(logits, (0, 1))
    sample_logprob(head, rng, action, logp, torch.empty_like(logp))
    return action, logp


def advance(old: Tensor, new: Tensor, env: HauntedEnv) -> Tensor:
    # During physical takeover there is no ghost decision. Sticky actions
    # still advance the clock, while the motor repeats the previous button.
    state = torch.where(env.noise.human[:, None].bool(), old, new)
    return state.masked_fill(env.done[:, None], 0) if env.auto_reset else state


def report(env: HauntedEnv, lease: GpuLease, steps: int, **metrics):
    if env.machine.live.trapped.item():
        raise RuntimeError("Emulator trap")
    info = dict(
        steps=steps,
        sps=round(steps / lease.seconds),
        max_hold=round(lease.longest, 3),
        wait=round(lease.wait, 1),
        **metrics,
    )
    print(json.dumps(info), flush=True)


def train_teacher(args, env: HauntedEnv, lease: GpuLease):
    n, t = env.n, args.rollout
    torch.set_float32_matmul_precision("high")
    teacher = Teacher().cuda()
    value = AsymmetricValue().cuda()
    if args.teacher:
        ckpt = torch.load(args.teacher, map_location="cpu", weights_only=True)
        teacher.load_state_dict(ckpt["actor"])
        value.load_state_dict(ckpt["critic"])
    dyna = EmpiricalCritic(args.critic_counts) if env.goal == "parcel" else None
    lease.tick(True)
    params = list(teacher.parameters()) + list(value.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    lease.tick(True)
    rng = lane_rng(args.seed + 10_000_000, n)
    h = teacher.initial(n)
    replay = []
    steps = 0
    for it in range(args.iterations):
        rollout = []
        with torch.no_grad():
            for _ in range(t):
                obs = env.obs
                s = env.critic[:, :48].contiguous()
                logits, hn, _, _ = teacher(obs, h)
                action, logp = sample(logits, rng)
                env.step(action)
                rollout.append(
                    (
                        obs,
                        h,
                        s,
                        action,
                        logp,
                        env.reward.clone(),
                        env.done.clone(),
                        env.noise.action.clone(),
                        (env.noise.human | env.noise.sticky) == 0,
                        env.last[:, 9] > 0,
                        env.last[:, 39] > s[:, 39],
                    )
                )
                h = advance(h, hn, env)
                lease.tick()
            steps += n * t
            obs, hidden, critic, action, logp, r, done, actual, active, won, got = (
                torch.stack(items) for items in zip(*rollout, strict=True)
            )
            v = value(critic)
            adv, ret = fused_gae(
                r * 0.1,
                v,
                done,
                value(env.critic[:, :48]),
                gamma=0.997,
                gae_lambda=0.96,
            )
            q = None
            if dyna:
                states = torch.cat((critic, env.critic[None, :, :48]))
                q = dyna.update(states, actual, done, won)
            # The auxiliary event label is positive for a few ghost ticks
            # around the pickup reward. Never infer it from a map or coordinate.
            labels = got.float().clone()
            for _ in range(3):
                labels[:-1] = torch.maximum(labels[:-1], labels[1:] * (~done[:-1]))
            batch = (obs.flatten(0, 1), hidden.flatten(0, 1), labels.flatten())
            if q is not None:
                replay.append((*batch, q))
                replay = replay[-args.replay :]
        lease.tick()
        loss = entropy = h.new_zeros(())
        for _ in range(args.epochs):
            order = torch.randperm(t * n, device="cuda")
            for indices in order.split(args.batch):
                x, state = batch[0][indices], batch[1][indices]
                target = event = None
                if q is not None:
                    extra = replay[int(torch.randint(len(replay), ()).item())]
                    ids = torch.randint(len(extra[0]), (len(indices),), device="cuda")
                    x = torch.cat((x, extra[0][ids]))
                    state = torch.cat((state, extra[1][ids]))
                    target = torch.cat((q[indices], extra[3][ids]))
                    event = torch.cat((labels.flatten(0, 1)[indices], extra[2][ids]))
                logits, _, heads, trigger = teacher(x, state)
                lp = F.log_softmax(logits[: len(indices)], -1)
                new = lp.gather(
                    1, action.flatten(0, 1)[indices].long()[:, None]
                ).squeeze(1)
                ratio = (new - logp.flatten(0, 1)[indices]).exp()
                a = adv.flatten(0, 1)[indices]
                pg = torch.maximum(-a * ratio, -a * ratio.clamp(0.8, 1.2))
                entropy = -(lp.exp() * lp).sum(1)
                policy = ((pg - 0.012 * entropy) * active.flatten(0, 1)[indices]).mean()
                vf = F.mse_loss(
                    value(critic.flatten(0, 1)[indices]), ret.flatten(0, 1)[indices]
                )
                loss = policy + 0.5 * vf
                if target is not None and event is not None:
                    weight = (target.amax(2) - target.amin(2)).clamp(0, 1)
                    ce = -(target.softmax(2) * heads.log_softmax(2)).sum(2)
                    aux = (ce * weight).sum() / weight.sum().clamp_min(1)
                    latch = F.binary_cross_entropy_with_logits(
                        trigger[:, 0], event, pos_weight=event.new_tensor(80.0)
                    )
                    loss = loss + args.aux * aux + 0.25 * latch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            lease.tick()
        report(
            env,
            lease,
            steps,
            iteration=it + 1,
            picked=int(got.sum()),
            delivered=int((won & done).sum()),
            episodes=int(done.sum()),
            holding=int(env.critic[:, 39].sum()),
            latched=int((h[:, 0] > 0.5).sum()),
            maps=(env.critic[:, 0] * 255)
            .round()
            .int()
            .unique(return_counts=True)[0]
            .tolist(),
            reward=round(float(r.sum()), 1),
            entropy=round(float(entropy.detach().mean()), 3),
            loss=round(float(loss.detach()), 3),
        )
        if (it + 1) % args.save_every == 0 or it == args.iterations - 1:
            torch.save(
                dict(
                    actor=teacher.state_dict(), critic=value.state_dict(), steps=steps
                ),
                args.output / "teacher.pt",
            )
            if replay:
                torch.save(
                    [batch[:2] for batch in replay], args.output / "experience.pt"
                )
            lease.tick()


@torch.no_grad()
def fit_memory(student: Student, obs: Tensor, acts: Tensor) -> None:
    """Distil the teacher's recurrent write gate into one sparse encoder row.

    Select five projections by class-conditional separation. Tying positive
    embeddings to 26 grid steps and bounding the rest by 19 leaves a margin
    around the half-tick of the Q8.8 projection. Integer MT4 then preserves
    small nonzero writes (round(8 * 240/256) = 8) even over long horizons.
    No tile IDs, coordinates, actions or event bits are supplied.
    """
    positive = acts > 0
    if positive.sum() < 5 or (~positive).sum() < 5:
        return
    obs = obs.to(torch.long)
    ids = obs[positive].mode(0).values
    hits = obs == ids
    score = hits[positive].float().mean(0) - hits[~positive].float().mean(0)
    # Prefer rare values in the shared table to limit interference.
    index = student.offset + ids
    hist = torch.bincount((obs + student.offset).flatten(), minlength=8 * 256)
    score -= 0.01 * (hist[index].float() / len(acts)).log1p()
    selected = score.topk(5).indices
    student.fixed.view(-1)[index[selected]] = True
    student.feature[selected] = 1
    student.memory_slots = student.cfg.d_model // 4
    student.constrain()


def schedule(step: int, total: int, peak: float):
    """gbtrain Off -> Hard schedule, including cosine decay and teacher mix."""
    start = round(0.4 * total)
    progress = max(0.0, (step - start) / max(1, total - start))
    lr = peak * (
        min(1.0, (step + 1) / 200)
        if step < start
        else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
    )
    return step >= start, lr, 0.5 + 0.15 * progress


@torch.no_grad()
def mentor_data(teacher: Teacher, student: Student, path: Path, lease: GpuLease):
    """Initialize DAgger from on-policy teacher screens and recurrent contexts."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    lease.tick()
    # Only OBS_V1 and the teacher's private recurrent state are replayed.
    x = torch.cat([batch[0] for batch in data]).cuda()
    memory = torch.cat([batch[1] for batch in data]).cuda()
    lease.tick()
    logits = []
    trigger = []
    for chunk, state in zip(x.split(8192), memory.split(8192), strict=True):
        output, _, _, gate = teacher(chunk, state)
        logits.append(output)
        trigger.append(gate[:, 0])
        lease.tick()
    fit_memory(student, x[::4], torch.cat(trigger)[::4])
    # Transfer the slow component at truncated replay boundaries. Live
    # trajectories always start from zero and use the student's own MT4.
    h = student.initial(len(x))
    k = student.memory_slots
    if k:
        h[:, -k:] = (memory[:, :1] >= 0.5).float() * (8 * UNIT)
    return x, h, torch.cat(logits)


def train_student(args, env: HauntedEnv, lease: GpuLease):
    if not args.teacher:
        raise ValueError("DAgger requires --teacher")
    teacher = Teacher().cuda().eval()
    teacher.load_state_dict(
        torch.load(args.teacher, map_location="cpu", weights_only=True)["actor"]
    )
    cfg = HauntedConfig(args.width, 2 * args.width, args.experts)
    student = Student(cfg).cuda()
    student.density = args.density
    lease.tick(True)
    opt = torch.optim.AdamW(
        student.parameters(), lr=args.lr, fused=True, weight_decay=0.0
    )
    lease.tick(True)
    seed_data = None
    if args.experience:
        seed_data = mentor_data(teacher, student, args.experience, lease)
    n = env.n
    h, th = student.initial(n), teacher.initial(n)
    rng = lane_rng(args.seed + 10_000_000, n)
    replay = []
    grad_steps = steps = 0
    total = args.iterations * args.updates
    loss = match = h.new_zeros(())
    for it in range(args.iterations):
        examples = []
        picked = delivered = done = 0
        with torch.no_grad():
            integer = IntegerPolicy(cfg, student.tensors()) if student.hard else None
            for _ in range(args.rollout):
                obs = env.obs
                target, tn, _, _ = teacher(obs, th)
                examples.append((obs, h, target))
                if integer:
                    il, ih, _ = integer(obs, (h / UNIT).round().to(torch.int8))
                    logits = il.float() * (UNIT * 2.5 / math.sqrt(cfg.d_model))
                    hn = ih.float() * UNIT
                else:
                    logits, hn, _, _ = student(obs, h)
                action, _ = sample(logits, rng)
                before = env.critic[:, 39].clone()
                env.step(action)
                picked += int((env.last[:, 39] > before).sum())
                delivered += int((env.done & (env.last[:, 9] > 0)).sum())
                done += int(env.done.sum())
                h, th = advance(h, hn, env), advance(th, tn, env)
                lease.tick()
            steps += args.rollout * n
            replay.append(tuple(torch.cat(v) for v in zip(*examples, strict=True)))
            replay = replay[-args.replay :]
        for update in range(args.updates):
            hard, lr, mix = schedule(grad_steps, total, args.lr)
            if hard and not student.hard:
                student.calibrate(args.threshold)
                # Momentum accumulated in FP space is poorly scaled for STE.
                opt.state.clear()
            opt.param_groups[0]["lr"] = lr
            data = replay[-1] if update % 2 else random.choice(replay)
            if seed_data is not None and update % 3 != 0:
                data = seed_data
            idx = torch.randint(len(data[0]), (args.batch,), device="cuda")
            x, state, labels = (v[idx] for v in data)
            logits, _, _, aux = student(x, state)
            # Mix soft teacher targets with their most likely actions.
            distill = -(labels.softmax(1) * logits.log_softmax(1)).sum(1).mean()
            ce = F.cross_entropy(logits, labels.argmax(1))
            loss = mix * distill + (1 - mix) * ce + aux
            match = (logits.argmax(1) == labels.argmax(1)).float().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            student.constrain()
            grad_steps += 1
            if update % 8 == 7:
                lease.tick()
        lease.tick()
        report(
            env,
            lease,
            steps,
            iteration=it + 1,
            updates=grad_steps,
            hard=student.hard,
            picked=picked,
            delivered=delivered,
            episodes=done,
            holding=int(env.critic[:, 39].sum()),
            latched=int((h[:, -1] > 0).sum()),
            loss=round(float(loss.detach()), 4),
            match=round(float(match), 4),
        )
        if (it + 1) % args.save_every == 0 or it == args.iterations - 1:
            torch.save(
                dict(
                    model=student.state_dict(),
                    steps=steps,
                    updates=grad_steps,
                    memory_slots=student.memory_slots,
                ),
                args.output / "student.pt",
            )
            if student.hard:
                student.export(args.output / f"hard-{it + 1:04}")
            lease.tick()
