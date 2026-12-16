"""Complete remaining MP v1.2 crystals for MACE-MPA-0 and CHGNet-0.3.0 (matching the 2,061
completed MACE-MP-0 crystals), and merge all three uMLIP priors into canonical common-set files."""

import argparse
import glob
import gzip
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import torch


def load_mod03(scripts_dir: str):
    spec = importlib.util.spec_from_file_location("m03", os.path.join(scripts_dir, "03_run_umlip_phonons.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_shards(pattern_csv: str):
    csvs = sorted(glob.glob(pattern_csv))
    csvs = [c for c in csvs if not c.endswith("_skipped.csv")]
    if not csvs:
        return None, {}
    dfs = [pd.read_csv(c) for c in csvs]
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["mp_id"]).sort_values("mp_id").reset_index(drop=True)
    dos_map = {}
    for c in csvs:
        npz_p = c.replace(".csv", "_phdos.npz")
        if os.path.exists(npz_p):
            z = np.load(npz_p, allow_pickle=True)
            for mid, g in zip(z["mp_ids"], z["phdos"]):
                dos_map[str(mid)] = g.astype(np.float32)
    return df, dos_map


def run_remaining(args):
    m03 = load_mod03(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.stage2_priors_dir, exist_ok=True)

    df_mp0, _ = load_shards(os.path.join(args.probe_dir, "umlip_mace_mp0_all_mp_s*of4.csv"))
    df_existing, _ = load_shards(os.path.join(args.probe_dir, f"umlip_{args.model}_probe_eval_union_s*of*.csv"))
    done_ids = set(df_existing["mp_id"]) if df_existing is not None else set()
    todo_ids = sorted(set(df_mp0["mp_id"]) - done_ids)
    shard_ids = [mid for i, mid in enumerate(todo_ids) if i % args.num_shards == args.shard_id]

    print(f"[{args.model}] total_mp0={len(df_mp0)}, already_done={len(done_ids)}, todo={len(todo_ids)}, shard {args.shard_id}/{args.num_shards}={len(shard_ids)}")

    with gzip.open(os.path.join(args.data_dir, "mp_v12_poscars.json.gz"), "rt", encoding="utf-8") as f:
        pdata = json.load(f)
    poscars = pdata["poscars"]
    sc_mats = pdata["supercell_matrices"]

    calc = m03.build_calculator(args.model, args.ckpt_dir, dtype="float32")
    rows, phdos_list, skipped = [], [], []
    t0 = time.time()
    for idx, mid in enumerate(shard_ids):
        try:
            r, g, status = m03.eval_crystal(mid, poscars[mid], sc_mats[mid], calc, args.max_sc_atoms, args.max_disp)
            if r is not None:
                rows.append(r)
                phdos_list.append(g)
            else:
                skipped.append({"mp_id": mid, "reason": status})
        except Exception as exc:
            skipped.append({"mp_id": mid, "reason": f"exc:{str(exc)[:120]}"})
        if (idx + 1) % 50 == 0 or (idx + 1) == len(shard_ids):
            dt = time.time() - t0
            print(f"  [{args.model} rem s{args.shard_id}] {idx+1}/{len(shard_ids)} | ok={len(rows)} skip={len(skipped)} | {dt:.1f}s ({dt/(idx+1):.2f}s/crys)", flush=True)

    tag = f"{args.model}_rem_s{args.shard_id}of{args.num_shards}"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(args.stage2_priors_dir, f"umlip_{tag}.csv"), index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(os.path.join(args.stage2_priors_dir, f"umlip_{tag}_skipped.csv"), index=False)
    if phdos_list:
        np.savez_compressed(
            os.path.join(args.stage2_priors_dir, f"umlip_{tag}_phdos.npz"),
            mp_ids=df_out["mp_id"].to_numpy(dtype=str),
            bin_centers_cm1=m03.BIN_CENTERS.astype(np.float32),
            phdos=np.stack(phdos_list, axis=0),
        )
    print(f"Saved {tag}: ok={len(rows)}, skipped={len(skipped)}, elapsed={time.time()-t0:.1f}s")


def merge_all(args):
    m03 = load_mod03(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.stage2_priors_dir, exist_ok=True)

    merged = {}
    for model_name in ["mace_mp0", "mace_mpa0", "chgnet"]:
        if model_name == "mace_mp0":
            df, dmap = load_shards(os.path.join(args.probe_dir, "umlip_mace_mp0_all_mp_s*of4.csv"))
        else:
            df1, map1 = load_shards(os.path.join(args.probe_dir, f"umlip_{model_name}_probe_eval_union_s*of*.csv"))
            df2, map2 = load_shards(os.path.join(args.stage2_priors_dir, f"umlip_{model_name}_rem_s*of*.csv"))
            dfs = [x for x in (df1, df2) if x is not None and len(x) > 0]
            df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["mp_id"]).sort_values("mp_id").reset_index(drop=True)
            dmap = {**map1, **map2}
        merged[model_name] = (df, dmap)
        print(f"Merged {model_name}: N={len(df)}")

    common_ids = sorted(set(merged["mace_mp0"][0]["mp_id"]) & set(merged["mace_mpa0"][0]["mp_id"]) & set(merged["chgnet"][0]["mp_id"]))
    print(f"COMMON INTERSECTION across all 3 uMLIPs: N_common = {len(common_ids)}")
    assert len(common_ids) >= 2000, f"Unexpectedly small common intersection: {len(common_ids)}"

    for model_name, (df, dmap) in merged.items():
        df_sub = df[df["mp_id"].isin(common_ids)].sort_values("mp_id").reset_index(drop=True)
        arr = np.stack([dmap[m] for m in df_sub["mp_id"]], axis=0)
        df_sub.to_csv(os.path.join(args.stage2_priors_dir, f"umlip_{model_name}_full.csv"), index=False)
        np.savez_compressed(
            os.path.join(args.stage2_priors_dir, f"umlip_{model_name}_full_phdos.npz"),
            mp_ids=df_sub["mp_id"].to_numpy(dtype=str),
            bin_centers_cm1=m03.BIN_CENTERS.astype(np.float32),
            phdos=arr,
        )
        print(f"  Saved canonical common-set priors: umlip_{model_name}_full (.csv + _phdos.npz), N={len(df_sub)}")

    with open(os.path.join(args.stage2_priors_dir, "common_mp_ids.json"), "w", encoding="utf-8") as f:
        json.dump(common_ids, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--model", choices=["mace_mpa0", "chgnet"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--stage2-priors-dir", required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--max-sc-atoms", type=int, default=250)
    ap.add_argument("--max-disp", type=int, default=64)
    args = ap.parse_args()

    if args.merge_only:
        merge_all(args)
    else:
        assert args.model is not None, "--model required unless --merge-only"
        run_remaining(args)


if __name__ == "__main__":
    main()
