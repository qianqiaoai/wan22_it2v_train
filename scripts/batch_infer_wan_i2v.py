#!/usr/bin/env python3
import argparse
import gc
import json
import logging
import os
import random
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for path in (SRC_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"yes", "true", "t", "y", "1"}:
        return True
    if value in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def read_prompts(path):
    prompts = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            prompt = line.strip()
            if prompt:
                prompts.append((line_no, prompt))
    return prompts


def unique_paths(paths):
    seen = set()
    result = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen and path.is_file():
            result.append(path)
            seen.add(resolved)
    return result


def discover_refs(ref_dir, ref_globs):
    if ref_globs:
        refs = []
        for pattern in ref_globs:
            pattern_path = Path(pattern)
            if pattern_path.is_absolute():
                refs.extend(Path(p) for p in pattern_path.parent.glob(pattern_path.name))
            else:
                refs.extend(ref_dir.glob(pattern))
        refs = [
            path for path in refs
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        ]
        return sorted(unique_paths(refs), key=natural_key)

    preferred = [
        path for path in ref_dir.glob("ref_*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    if preferred:
        return sorted(unique_paths(preferred), key=natural_key)

    candidates = [
        path for path in ref_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    ext_rank = {".png": 0, ".jpg": 1, ".jpeg": 2}
    by_stem = {}
    for path in sorted(candidates, key=natural_key):
        current = by_stem.get(path.stem)
        if current is None:
            by_stem[path.stem] = path
            continue
        old_rank = ext_rank.get(current.suffix.lower(), 99)
        new_rank = ext_rank.get(path.suffix.lower(), 99)
        if new_rank < old_rank:
            by_stem[path.stem] = path
    return sorted(by_stem.values(), key=natural_key)


def build_jobs(prompts, refs, pairing, random_seed=None):
    jobs = []
    if pairing == "cartesian":
        for ref_idx, ref_path in enumerate(refs, 1):
            for prompt_idx, prompt in prompts:
                jobs.append({
                    "ref_idx": ref_idx,
                    "ref_path": ref_path,
                    "prompt_idx": prompt_idx,
                    "prompt": prompt,
                })
        return jobs

    if pairing == "random":
        for ref_idx, ref_path in enumerate(refs, 1):
            for prompt_idx, prompt in prompts:
                jobs.append({
                    "ref_idx": ref_idx,
                    "ref_path": ref_path,
                    "prompt_idx": prompt_idx,
                    "prompt": prompt,
                })
        rng = random.Random(random_seed)
        rng.shuffle(jobs)
        return jobs

    if len(prompts) != len(refs):
        raise ValueError(
            f"--pairing zip requires equal counts, got {len(prompts)} prompts "
            f"and {len(refs)} refs."
        )
    for (prompt_idx, prompt), ref_path in zip(prompts, refs):
        jobs.append({
            "ref_idx": len(jobs) + 1,
            "ref_path": ref_path,
            "prompt_idx": prompt_idx,
            "prompt": prompt,
        })
    return jobs


def planned_seed(args, global_job_idx):
    if args.base_seed >= 0:
        return args.base_seed if args.same_seed else args.base_seed + global_job_idx - 1
    return None


def read_job_plan(path):
    jobs = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            ref_path = Path(record["ref_path"])
            jobs.append({
                "job_idx": int(record.get("job_idx", len(jobs) + 1)),
                "ref_idx": int(record["ref_idx"]),
                "ref_path": ref_path,
                "prompt_idx": int(record["prompt_idx"]),
                "prompt": record["prompt"],
                "seed": record.get("seed"),
            })
    return jobs


def write_job_plan(path, jobs, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for job_idx, job in enumerate(jobs, 1):
            global_job_idx = args.job_offset + job_idx
            record = {
                "job_idx": int(job.get("job_idx", global_job_idx)),
                "prompt_idx": job["prompt_idx"],
                "ref_idx": job["ref_idx"],
                "ref_path": str(job["ref_path"]),
                "prompt": job["prompt"],
                "seed": job.get("seed", planned_seed(args, global_job_idx)),
                "processed": "yes",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def default_ckpt_dir(task):
    if task == "i2v-A14B":
        return Path("Wan2.2-I2V-A14B")
    if task == "ti2v-5B":
        return Path("Wan2.2-TI2V-5B")
    raise ValueError(f"Unsupported task: {task}")


def setup_distributed(args):
    import torch
    import torch.distributed as dist

    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )
    else:
        if args.t5_fsdp or args.dit_fsdp:
            raise ValueError("FSDP flags require torchrun/distributed execution.")
        if args.ulysses_size > 1:
            raise ValueError("--ulysses_size > 1 requires torchrun/distributed execution.")

    if args.ulysses_size > 1:
        from wan.distributed.util import init_distributed_group

        if args.ulysses_size != world_size:
            raise ValueError("--ulysses_size must equal WORLD_SIZE.")
        init_distributed_group()

    return rank, world_size, local_rank


def create_pipeline(args, rank, local_rank):
    import wan
    from wan.configs import WAN_CONFIGS

    cfg = WAN_CONFIGS[args.task]
    if args.task == "i2v-A14B":
        pipeline_cls = wan.WanI2V
    elif args.task == "ti2v-5B":
        pipeline_cls = wan.WanTI2V
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    return cfg, pipeline_cls(
        config=cfg,
        checkpoint_dir=str(args.ckpt_dir),
        device_id=local_rank,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_sp=args.ulysses_size > 1,
        t5_cpu=args.t5_cpu,
        convert_model_dtype=args.convert_model_dtype,
    )


def output_path(output_dir, job, job_idx, seed):
    ref_stem = job["ref_path"].stem
    ref_dir = output_dir / ref_stem
    filename = f"job_{job_idx:05d}_p{job['prompt_idx']:03d}_{ref_stem}_s{seed}.mp4"
    return ref_dir / filename


def append_manifest(path, record):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch image-to-video inference for Wan2.2 prompts and refs."
    )
    parser.add_argument("--prompt_file", type=Path, default=Path("inference_data/prompt.txt"))
    parser.add_argument("--ref_dir", type=Path, default=Path("inference_data/ref"))
    parser.add_argument(
        "--ref_glob",
        action="append",
        default=None,
        help="Reference image glob relative to --ref_dir. Can be repeated.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("inference_outputs"))
    parser.add_argument("--task", choices=["i2v-A14B", "ti2v-5B"], default="i2v-A14B")
    parser.add_argument("--ckpt_dir", type=Path, default=None)
    parser.add_argument(
        "--pairing",
        choices=["cartesian", "zip", "random"],
        default="cartesian",
        help="cartesian runs every prompt with every ref; zip pairs by order; random shuffles all prompt/ref combinations.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=20260519,
        help="Seed for --pairing random so different model runs can share the same prompt/ref pairs.",
    )
    parser.add_argument(
        "--manifest_path",
        type=Path,
        default=None,
        help="JSONL manifest path. Defaults to <output_dir>/manifest.jsonl.",
    )
    parser.add_argument(
        "--job_plan_path",
        type=Path,
        default=None,
        help="Read prompt/ref/seed jobs from a JSONL plan instead of rebuilding pairs.",
    )
    parser.add_argument(
        "--write_job_plan_path",
        type=Path,
        default=None,
        help="Write the selected prompt/ref/seed jobs to this JSONL path before running.",
    )
    parser.add_argument("--size", default=None)
    parser.add_argument("--frame_num", type=int, default=None)
    parser.add_argument("--sample_solver", choices=["unipc", "dpm++"], default="unipc")
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=None)
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument(
        "--same_seed",
        action="store_true",
        help="Use --base_seed for every job instead of base_seed + job index.",
    )
    parser.add_argument("--job_offset", type=int, default=0)
    parser.add_argument("--max_jobs", type=int, default=None)
    parser.add_argument("--skip_existing", type=str2bool, default=True)
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--convert_model_dtype", action="store_true")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--t5_fsdp", action="store_true")
    parser.add_argument("--dit_fsdp", action="store_true")
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if args.ckpt_dir is None:
        args.ckpt_dir = default_ckpt_dir(args.task)
    if args.size is None:
        args.size = "1280*720" if args.task == "i2v-A14B" else "704*1280"

    if args.job_plan_path is not None:
        jobs = read_job_plan(args.job_plan_path)
        prompts = []
        refs = sorted({job["ref_path"] for job in jobs}, key=natural_key)
    else:
        prompts = read_prompts(args.prompt_file)
        refs = discover_refs(args.ref_dir, args.ref_glob)
        jobs = build_jobs(prompts, refs, args.pairing, args.random_seed)
        if args.job_offset:
            jobs = jobs[args.job_offset:]
        if args.max_jobs is not None:
            jobs = jobs[:args.max_jobs]

    if args.job_plan_path is not None:
        logging.info("Job plan: %s (%d jobs)", args.job_plan_path, len(jobs))
    else:
        logging.info("Prompt file: %s (%d prompts)", args.prompt_file, len(prompts))
        logging.info("Ref dir: %s (%d refs selected)", args.ref_dir, len(refs))
    logging.info("Task: %s, size: %s, ckpt_dir: %s", args.task, args.size, args.ckpt_dir)
    logging.info("Planned jobs after slicing: %d", len(jobs))

    if args.write_job_plan_path is not None:
        write_job_plan(args.write_job_plan_path, jobs, args)
        logging.info("Wrote job plan: %s", args.write_job_plan_path)

    if args.dry_run:
        for preview_idx, job in enumerate(jobs[:10], 1):
            global_job_idx = args.job_offset + preview_idx
            seed = job.get("seed")
            if seed is None:
                seed = planned_seed(args, global_job_idx)
            if seed is None:
                seed = -1
            logging.info(
                "Preview %d: ref=%s prompt_line=%03d seed=%s",
                global_job_idx,
                job["ref_path"],
                job["prompt_idx"],
                seed,
            )
        if len(jobs) > 10:
            logging.info("... %d more jobs", len(jobs) - 10)
        if not args.ckpt_dir.exists():
            logging.warning("Checkpoint directory does not exist yet: %s", args.ckpt_dir)
        return 0

    if not args.ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {args.ckpt_dir}")
    if not jobs:
        raise ValueError("No jobs to run. Check --prompt_file, --ref_dir, and --ref_glob.")

    import torch
    import torch.distributed as dist
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES
    from wan.utils.utils import save_video

    if args.size not in SUPPORTED_SIZES[args.task]:
        raise ValueError(
            f"Unsupported size {args.size} for {args.task}; "
            f"supported: {', '.join(SUPPORTED_SIZES[args.task])}"
        )

    rank, _, local_rank = setup_distributed(args)
    cfg, pipeline = create_pipeline(args, rank, local_rank)

    frame_num = args.frame_num if args.frame_num is not None else cfg.frame_num
    sample_steps = args.sample_steps if args.sample_steps is not None else cfg.sample_steps
    sample_shift = args.sample_shift if args.sample_shift is not None else cfg.sample_shift
    guide_scale = (
        args.sample_guide_scale
        if args.sample_guide_scale is not None
        else cfg.sample_guide_scale
    )
    manifest_path = args.manifest_path or (args.output_dir / "manifest.jsonl")
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

    completed = 0
    failed = 0
    rng = random.Random()

    try:
        for job_idx, job in enumerate(jobs, 1):
            global_job_idx = args.job_offset + job_idx
            seed = job.get("seed")
            if seed is not None:
                seed = int(seed)
            elif args.base_seed >= 0:
                seed = planned_seed(args, global_job_idx)
            else:
                seed = rng.randint(0, sys.maxsize)

            save_file = output_path(args.output_dir, job, global_job_idx, seed)
            record = {
                "job_idx": global_job_idx,
                "prompt_idx": job["prompt_idx"],
                "ref_idx": job["ref_idx"],
                "ref_path": str(job["ref_path"]),
                "prompt": job["prompt"],
                "seed": seed,
                "task": args.task,
                "ckpt_dir": str(args.ckpt_dir),
                "size": args.size,
                "save_file": str(save_file),
                "processed": "yes",
            }

            if args.skip_existing and save_file.exists():
                if rank == 0:
                    logging.info("[%d/%d] skip existing %s", job_idx, len(jobs), save_file)
                    record["status"] = "skipped"
                    append_manifest(manifest_path, record)
                record["status"] = "skipped"
                completed += 1
                if dist.is_initialized():
                    dist.barrier()
                continue

            try:
                if rank == 0:
                    save_file.parent.mkdir(parents=True, exist_ok=True)
                    logging.info(
                        "[%d/%d] generating ref=%s prompt_line=%03d seed=%d",
                        job_idx,
                        len(jobs),
                        job["ref_path"].name,
                        job["prompt_idx"],
                        seed,
                    )
                image = Image.open(job["ref_path"]).convert("RGB")
                if args.task == "i2v-A14B":
                    video = pipeline.generate(
                        job["prompt"],
                        image,
                        max_area=MAX_AREA_CONFIGS[args.size],
                        frame_num=frame_num,
                        shift=sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=sample_steps,
                        guide_scale=guide_scale,
                        n_prompt=args.negative_prompt,
                        seed=seed,
                        offload_model=args.offload_model,
                    )
                else:
                    video = pipeline.generate(
                        job["prompt"],
                        img=image,
                        size=SIZE_CONFIGS[args.size],
                        max_area=MAX_AREA_CONFIGS[args.size],
                        frame_num=frame_num,
                        shift=sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=sample_steps,
                        guide_scale=guide_scale,
                        n_prompt=args.negative_prompt,
                        seed=seed,
                        offload_model=args.offload_model,
                    )

                if rank == 0:
                    save_video(
                        tensor=video[None],
                        save_file=str(save_file),
                        fps=cfg.sample_fps,
                        nrow=1,
                        normalize=True,
                        value_range=(-1, 1),
                    )
                    if not save_file.exists() or save_file.stat().st_size == 0:
                        raise RuntimeError(f"Video was not written correctly: {save_file}")
                    record["status"] = "done"
                    append_manifest(manifest_path, record)
                    logging.info("saved %s", save_file)
                    completed += 1

                del image, video
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                if dist.is_initialized():
                    dist.barrier()
            except Exception as exc:
                failed += 1
                record["status"] = "failed"
                record["error"] = repr(exc)
                if rank == 0:
                    append_manifest(manifest_path, record)
                    logging.exception("job failed")
                if args.stop_on_error:
                    raise
                if dist.is_initialized():
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    if rank == 0:
        logging.info("Finished: %d completed/skipped, %d failed", completed, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
