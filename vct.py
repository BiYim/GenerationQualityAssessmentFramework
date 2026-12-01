"""Connect the model inference and offline evaluation entry points to TSGCM metrics."""

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .evaluate import aggregate
from .evaluate_zscore import RESULT_FILE, evaluate_zscore
from .evaluation_reference import REFERENCE_ROOT
from .utils import to_dot
from .vct_runs import load_vct_pool


def _generation_context(cfg, datamodule, data_signature):
    signature = {
        key: value.tolist() if torch.is_tensor(value) else value
        for key, value in data_signature(datamodule).items()
    }
    return {
        "data_signature": signature,
        "sampling_seed": int(cfg.inference.seed),
        "model": cfg.model.name,
    }


def _evaluation_config(datamodule, cfg):
    evaluation = cfg.get("evaluation", {})
    if OmegaConf.is_config(evaluation):
        evaluation = OmegaConf.to_container(evaluation, resolve=True)
    evaluation = dict(evaluation)
    device = evaluation.pop("device", "cpu")
    cpu_threads = evaluation.pop("cpu_threads", 1)
    reference_root = evaluation.pop("reference_root", REFERENCE_ROOT)
    target = cfg.inference.get("tsgm_target")
    if target is not None and target is not False and target not in ("", "last"):
        sensor = evaluation.setdefault("learned_metrics", {}).setdefault("soft_sensor", {})
        if "target_columns" not in sensor:
            if target not in datamodule.channel_names:
                target = datamodule.channel_names[int(target)]
            sensor["target_columns"] = [target]

    eval_cfg = to_dot({
        "data": {
            "path": datamodule.data_path,
            "columns": list(datamodule.channel_names),
            "seq_len": datamodule.sequence_length,
            "stride": datamodule.stride,
            "split": [datamodule.train_ratio, datamodule.val_ratio, datamodule.test_ratio],
            "split_rounding": "floor",
        },
        "evaluation": evaluation,
    })
    if eval_cfg.data.seq_len <= 8:
        eval_cfg.evaluation.setdefault("acf_lags", list(range(1, eval_cfg.data.seq_len)))
    return eval_cfg, reference_root, device, cpu_threads


def evaluate_generation(datamodule, cfg, run_dir, *, data_signature, out_dir=None, enabled=None):
    options = cfg.inference
    if enabled is None:
        enabled = options.get("tsgm", options.get("evaluate", True))
    if not enabled:
        return None

    eval_cfg, reference_root, device, cpu_threads = _evaluation_config(datamodule, cfg)
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("evaluation.cpu_threads must be a positive integer")
    context = _generation_context(cfg, datamodule, data_signature)
    out_dir = Path(run_dir if out_dir is None else out_dir)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(cpu_threads)
        return evaluate_zscore(
            eval_cfg, run_dir, reference_root=reference_root, device=device, output=out_dir / RESULT_FILE,
            discriminator=options.get("discriminator", True), fidelity_output_dir=out_dir,
            vct_metadata=context,
        )
    finally:
        torch.set_num_threads(previous_threads)


def evaluate_existing(config, prepare_datamodule, argv=None, *, data_signature):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="评估已有生成窗口的质量与软测量增广效果")
    parser.add_argument("--config", required=True, help="生成时使用的数据集配置或 resolved_config.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--generated-dir", help="包含生成窗口及其元数据的目录")
    modes.add_argument("--aggregate", nargs="+", metavar="RUN_DIR", help="汇总多个种子的保真度报告")
    parser.add_argument("--aggregate-mode", choices=("training", "sampling"), default="sampling")
    parser.add_argument("--output", help="多种子汇总报告的 JSON 文件")
    parser.add_argument("--out-dir", help="报告输出目录，默认使用 --generated-dir")
    parser.add_argument("--data-dir", help="覆盖配置中的原始 CSV 路径")
    parser.add_argument("--evaluate", "--tsgm", dest="evaluate", action="store_true", default=True,
                        help="计算生成质量指标（默认）")
    parser.add_argument("--no-evaluate", "--no-tsgm", dest="evaluate", action="store_false",
                        help="仅校验生成窗口")
    parser.add_argument("--discriminator", action=argparse.BooleanOptionalAction, default=None,
                        help="启用或关闭 GRU 判别指标")
    parser.add_argument("--set", nargs="*", default=[], help="配置覆盖项，格式为 key=value")
    args = parser.parse_args(argv)
    if args.aggregate and args.output is None:
        parser.error("--aggregate requires --output")

    try:
        overrides = [] if args.data_dir is None else [f"dataset.data_dir={args.data_dir}"]
        if args.discriminator is not None:
            overrides.append(f"inference.discriminator={str(args.discriminator).lower()}")
        cfg = config.load_config(args.config, overrides + args.set)
        datamodule = prepare_datamodule(cfg)
        if args.aggregate:
            eval_cfg, reference_root, _, _ = _evaluation_config(datamodule, cfg)
            output = config.resolve_project_path(args.output)
            run_dirs = [config.resolve_project_path(path) for path in args.aggregate]
            aggregate(eval_cfg, run_dirs, output, args.aggregate_mode, reference_root=reference_root)
            print(f"[质量评估] {output}")
            return 0

        folder = config.resolve_project_path(args.generated_dir)
        if args.evaluate:
            out = folder if args.out_dir is None else config.resolve_project_path(args.out_dir)
            evaluate_generation(datamodule, cfg, folder, data_signature=data_signature, out_dir=out, enabled=True)
        else:
            context = _generation_context(cfg, datamodule, data_signature)
            _, path, _, _, _, metadata_hash = load_vct_pool(
                folder, datamodule.channel_names, datamodule.sequence_length, context
            )
            print(f"[质量评估] 生成窗口校验通过 {path}")
            if metadata_hash is None:
                print("[质量评估] 缺少生成元数据，已按当前配置校验窗口。", file=sys.stderr)
        return 0
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[质量评估] {type(error).__name__} {error}", file=sys.stderr)
        return 1
