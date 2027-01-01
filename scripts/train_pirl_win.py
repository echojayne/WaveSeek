"""Train Recurrent PPO PIRL-WIN (and optional matched NPRL control) on 100-Room Sionna Digital Twin.

Faithfully implements Yin et al., IEEE ICRA 2024 / arXiv:2306.06766 under our unified sensor boundary:
  - 128 parallel GPU envs x 64 horizon = 8,192 transitions/update x 256 updates = 2,097,152 transitions
  - Factorized 48-way polar movement + independent Bernoulli STOP head (exact joint log-prob & entropy)
  - ICRA Eq. (2) 4-term Physics-Informed Reward Shaping (geodesic + AoA + SNR + Link-State monotonicity)
  - Near-target start curriculum (40% -> 20% -> 5%) to prevent STOP collapse
  - Contiguous seq_len=32 recurrent mini-batches resetting GRU hidden states at exact episode boundaries
  - Saves static opset-13 actor-only ONNX checkpoints at 0.5M, 1.0M, 1.5M, and 2.1M transitions
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.baseline_pirl_win import (
    PIRL_GRU_DIM,
    PIRLWinActorCritic,
    export_pirl_actor_onnx,
)
from sim.pirl_gpu_env import PIRLVectorizedGPUEnv

CACHE_PATH = ROOT / "data" / "pirl_train_twin_100rooms.npz"


def factorized_logprob_and_entropy(
    move_logits: torch.Tensor,  # [..., 48]
    stop_logit: torch.Tensor,   # [..., 1] or [...]
    move_act: torch.Tensor,     # [...] long
    stop_act: torch.Tensor,     # [...] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact joint log-probability and exact entropy H(Bern(p)) + (1-p)*H(Cat(q)) in FP32."""
    ml = move_logits.float()
    sl = stop_logit.float().squeeze(-1)

    log_p_stop = -F.softplus(-sl)
    log_p_cont = -F.softplus(sl)
    p_stop = torch.sigmoid(sl)

    log_q = F.log_softmax(ml, dim=-1)
    q = torch.exp(log_q)
    log_q_act = log_q.gather(-1, move_act.unsqueeze(-1)).squeeze(-1)

    log_prob = torch.where(stop_act, log_p_stop, log_p_cont + log_q_act)

    h_bern = -(p_stop * log_p_stop + (1.0 - p_stop) * log_p_cont)
    h_cat = -(q * log_q).sum(dim=-1)
    entropy = h_bern + (1.0 - p_stop) * h_cat
    return log_prob, entropy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="deployment/baselines/pirl_win")
    ap.add_argument("--nprl", action="store_true", help="Zero out physics shaping (matched NPRL control)")
    ap.add_argument("--lam-aoa", type=float, default=0.20)
    ap.add_argument("--lam-snr", type=float, default=0.25)
    ap.add_argument("--lam-ls", type=float, default=0.40)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--updates", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--seqs-per-mb", type=int, default=32)
    ap.add_argument("--lr-start", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--ent-start", type=float, default=0.015)
    ap.add_argument("--ent-end", type=float, default=0.001)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--rf-b-offset-db", type=float, default=-17.5)
    ap.add_argument("--rf-b-offset-jitter-db", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    lam_aoa = 0.0 if args.nprl else args.lam_aoa
    lam_snr = 0.0 if args.nprl else args.lam_snr
    lam_ls = 0.0 if args.nprl else args.lam_ls
    tag = "NPRL" if args.nprl else "PIRL-WIN"

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    B = args.num_envs
    H = args.horizon
    assert H % args.seq_len == 0
    chunks_per_env = H // args.seq_len
    total_chunks = B * chunks_per_env

    env = PIRLVectorizedGPUEnv(
        CACHE_PATH,
        num_envs=B,
        device="cuda",
        lam_aoa=lam_aoa,
        lam_snr=lam_snr,
        lam_ls=lam_ls,
        rf_b_offset_db=args.rf_b_offset_db,
        rf_b_offset_jitter_db=args.rf_b_offset_jitter_db,
        seed=args.seed,
    )
    ac = PIRLWinActorCritic(stop_bias_init=-4.6).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr_start, eps=1e-5)

    n_actor_params = ac.actor_param_count()
    print(
        f"[{tag} TRAIN] Actor params={n_actor_params:,} ({n_actor_params*2/1024/1024:.2f} MiB FP16) | "
        f"lam=({lam_aoa:.2f},{lam_snr:.2f},{lam_ls:.2f}) | rf_b_off={args.rf_b_offset_db:+.1f}+/-{args.rf_b_offset_jitter_db:.1f}dB | "
        f"{args.updates} updates x {B*H} = {args.updates*B*H:,} steps",
        flush=True,
    )

    # Preallocate rollout buffers on GPU (memory: ~128*64*5*64*64*2B ~ 335 MB in fp16!)
    buf_map = torch.empty((H, B, 5, 64, 64), dtype=torch.float16, device=device)
    buf_rf = torch.empty((H, B, 16, 24), dtype=torch.float32, device=device)
    buf_aux = torch.empty((H, B, 12), dtype=torch.float32, device=device)
    buf_h0 = torch.empty((H, B, PIRL_GRU_DIM), dtype=torch.float32, device=device)
    buf_done_in = torch.empty((H, B), dtype=torch.float32, device=device)  # 1 if reset happened BEFORE step t
    buf_mact = torch.empty((H, B), dtype=torch.long, device=device)
    buf_sact = torch.empty((H, B), dtype=torch.bool, device=device)
    buf_logp = torch.empty((H, B), dtype=torch.float32, device=device)
    buf_val = torch.empty((H, B), dtype=torch.float32, device=device)
    buf_rew = torch.empty((H, B), dtype=torch.float32, device=device)
    buf_done = torch.empty((H, B), dtype=torch.float32, device=device)

    obs = env.reset_all()
    h = torch.zeros((B, PIRL_GRU_DIM), dtype=torch.float32, device=device)
    prev_done = torch.zeros(B, dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    history: List[Dict] = []
    ckpt_updates = {64: "0p5M", 128: "1p0M", 192: "1p5M", args.updates: "final"}

    for upd in range(1, args.updates + 1):
        frac = (upd - 1) / max(1, args.updates - 1)
        # Near-target start curriculum: 40% -> 20% -> 5%
        if frac < 0.20:
            env.near_start_prob = 0.40
        elif frac < 0.60:
            env.near_start_prob = 0.20
        else:
            env.near_start_prob = 0.05

        lr_now = args.lr_start + frac * (args.lr_end - args.lr_start)
        ent_now = args.ent_start + frac * (args.ent_end - args.ent_start)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # 1. Collect H=64 steps across B=128 envs
        ac.eval()
        ep_done_sum = ep_succ_sum = ep_fs_sum = ep_to_sum = ep_rch_sum = 0
        aoa_errs = []
        ls_worses = []
        with torch.no_grad():
            for t in range(H):
                h = h * (1.0 - prev_done).unsqueeze(-1)
                buf_map[t] = obs[0].half()
                buf_rf[t] = obs[1]
                buf_aux[t] = obs[2]
                buf_h0[t] = h
                buf_done_in[t] = prev_done

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ml, sl, v, h_next = ac.forward_step(obs[0], obs[1], obs[2], h)

                p_stop = torch.sigmoid(sl.float().squeeze(-1))
                stop_act = torch.rand(B, device=device) < p_stop
                move_act = torch.distributions.Categorical(logits=ml.float()).sample()
                logp, _ = factorized_logprob_and_entropy(ml, sl, move_act, stop_act)

                buf_mact[t] = move_act
                buf_sact[t] = stop_act
                buf_logp[t] = logp
                buf_val[t] = v.float()

                obs, rew, done, info = env.step(move_act, stop_act)
                buf_rew[t] = rew
                buf_done[t] = done.float()
                prev_done = done.float()
                h = h_next.float()

                ep_done_sum += info["n_done"]
                ep_succ_sum += info["n_stop_succ"]
                ep_fs_sum += info["n_stop_false"]
                ep_to_sum += info["n_timeout"]
                ep_rch_sum += info["n_ever_reach"]
                aoa_errs.append(info["mean_aoa_err"])
                ls_worses.append(info["mean_ls_worse"])

            # Bootstrap value at end of rollout
            h_boot = h * (1.0 - prev_done).unsqueeze(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, next_val, _ = ac.forward_step(obs[0], obs[1], obs[2], h_boot)
            next_val = next_val.float()

        # 2. GAE(lambda) advantages & returns
        adv = torch.zeros((H, B), dtype=torch.float32, device=device)
        last_gae = torch.zeros(B, dtype=torch.float32, device=device)
        for t in reversed(range(H)):
            non_term = 1.0 - buf_done[t]
            nv = next_val if t == H - 1 else buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * nv * non_term - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        ret = adv + buf_val
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 3. Reshape into contiguous recurrent chunks [N_chunks, L, ...]
        L = args.seq_len
        # [H, B, ...] -> [B, chunks_per_env, L, ...] -> [total_chunks, L, ...]
        def _chunkify(x: torch.Tensor) -> torch.Tensor:
            rest = x.shape[2:]
            return x.transpose(0, 1).reshape(total_chunks, L, *rest)

        c_map = _chunkify(buf_map)          # [256, 32, 5, 64, 64] fp16
        c_rf = _chunkify(buf_rf)            # [256, 32, 16, 24]
        c_aux = _chunkify(buf_aux)          # [256, 32, 12]
        c_h_init = _chunkify(buf_h0)[:, 0]  # [256, 256] initial hidden state at chunk start!
        c_din = _chunkify(buf_done_in)      # [256, 32]
        # Clear done_in[:, 0] because c_h_init ALREADY has pre-step-0 masking applied!
        c_din = c_din.clone()
        c_din[:, 0] = 0.0
        c_mact = _chunkify(buf_mact)
        c_sact = _chunkify(buf_sact)
        c_old_lp = _chunkify(buf_logp)
        c_adv = _chunkify(adv_norm)
        c_ret = _chunkify(ret)
        c_old_v = _chunkify(buf_val)

        # 4. PPO optimization epochs
        ac.train()
        pg_losses, vf_losses, ents, kls = [], [], [], []
        early_stop = False
        for _ in range(args.epochs):
            perm = torch.randperm(total_chunks, device=device)
            for s0 in range(0, total_chunks, args.seqs_per_mb):
                mb = perm[s0 : s0 + args.seqs_per_mb]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ml, sl, v = ac.forward_seq(
                        c_map[mb].float(), c_rf[mb], c_aux[mb], c_h_init[mb], c_din[mb]
                    )
                new_lp, ent = factorized_logprob_and_entropy(ml, sl, c_mact[mb], c_sact[mb])
                log_ratio = new_lp - c_old_lp[mb]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                kls.append(approx_kl)

                mb_adv = c_adv[mb]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()

                # Clipped value loss
                v_f = v.float()
                v_clip = c_old_v[mb] + torch.clamp(v_f - c_old_v[mb], -args.clip_eps, args.clip_eps)
                vf_loss = 0.5 * torch.maximum((v_f - c_ret[mb]).pow(2), (v_clip - c_ret[mb]).pow(2)).mean()
                ent_mean = ent.mean()
                loss = pg_loss + args.vf_coef * vf_loss - ent_now * ent_mean

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(ent_mean.item()))

            if float(np.mean(kls[-8:])) > args.target_kl:
                early_stop = True
                break

        steps_done = upd * B * H
        elapsed = time.perf_counter() - t0
        sr = (100.0 * ep_succ_sum / ep_done_sum) if ep_done_sum > 0 else 0.0
        fs = (100.0 * ep_fs_sum / ep_done_sum) if ep_done_sum > 0 else 0.0
        rch = (100.0 * ep_rch_sum / ep_done_sum) if ep_done_sum > 0 else 0.0
        rec = {
            "update": upd,
            "steps": steps_done,
            "elapsed_s": round(elapsed, 1),
            "sps": round(steps_done / max(1e-3, elapsed), 0),
            "near_p": env.near_start_prob,
            "ep_done": ep_done_sum,
            "sr_pct": round(sr, 1),
            "rch_pct": round(rch, 1),
            "fs_pct": round(fs, 1),
            "mean_rew": round(float(buf_rew.mean().item()), 4),
            "ent": round(float(np.mean(ents)), 3),
            "kl": round(float(np.mean(kls)), 4),
            "aoa_err": round(float(np.mean(aoa_errs)), 3),
            "ls_worse": round(float(np.mean(ls_worses)), 3),
        }
        history.append(rec)

        if upd % 16 == 0 or upd == 1 or upd in ckpt_updates:
            print(
                f"  [{tag} u={upd:3d}/{args.updates} {steps_done/1e6:4.2f}M {elapsed:5.1f}s ({rec['sps']:5.0f} sps)] "
                f"near={env.near_start_prob:.2f} | ep={ep_done_sum:3d} SR={sr:5.1f}% Rch={rch:5.1f}% FS={fs:4.1f}% | "
                f"rew={rec['mean_rew']:+.3f} ent={rec['ent']:.2f} kl={rec['kl']:.4f} aoa={rec['aoa_err']:.3f}",
                flush=True,
            )

        if upd in ckpt_updates:
            ctag = ckpt_updates[upd]
            pt_p = out_dir / f"actor_{ctag}.pt"
            onnx_p = out_dir / f"actor_{ctag}.onnx"
            torch.save({"actor_critic": ac.state_dict(), "args": vars(args), "update": upd, "steps": steps_done}, pt_p)
            diff, fp16_mb = export_pirl_actor_onnx(ac, onnx_p)
            ac.to(device)
            print(f"    [CKPT {ctag}] saved {onnx_p.name} (parity={diff:.2e}, {fp16_mb:.2f} MiB FP16)", flush=True)

    # Save canonical final manifest
    manifest = {
        "method": tag,
        "reference": "M. Yin, T. Li, H. Lei, Y. Hu, S. Rangan, Q. Zhu, IEEE ICRA 2024 / arXiv:2306.06766",
        "actor_params": n_actor_params,
        "fp16_mb": round(n_actor_params * 2.0 / (1024.0 * 1024.0), 3),
        "total_transitions": args.updates * B * H,
        "train_rooms": 100,
        "train_worlds": env.num_worlds,
        "lam_aoa": lam_aoa,
        "lam_snr": lam_snr,
        "lam_ls": lam_ls,
        "rf_b_offset_db": float(args.rf_b_offset_db),
        "rf_b_offset_jitter_db": float(args.rf_b_offset_jitter_db),
        "train_wall_s": round(time.perf_counter() - t0, 1),
        "selected_ckpt": "actor_final.onnx",
        "stop_threshold_native": 0.50,
        "stop_threshold_val12": 0.50,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "training_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[DONE] {tag} training finished in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
