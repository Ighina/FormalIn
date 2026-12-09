"""python -m flp.cli <stage> --config configs/pilot.yaml"""
import argparse
import json
import logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "generate", "elaborate", "certify-cheap", "certify-components", "prover-export", "prover-import", "finalize", "stats",
                                      "extract", "probe", "report", "agentic", "extract-heads", "sweep", "extract-heads-lean-only", "lean-only-control", "judge", "judge-eval", "extras-scores", "reporting", "control-b", "seeds", "extract-positions", "position-sweep"])
    ap.add_argument("--mode", default="direct")
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--device")
    ap.add_argument("--which", default="originals")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--only", nargs="*", help="restrict generation, certification and proof search to these categories (appending)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from flp import build
    cfg = build.load_cfg(a.config)
    if a.only:
        cfg["taxonomy"]["only"] = list(a.only)
    if a.stage in ("extract-positions", "position-sweep"):
        if a.stage == "extract-positions":
            from flp import activations
            out = activations.extract_positions(cfg, a.models, a.device, a.limit)
        else:
            from flp import positions
            out = positions.run(cfg, a.models)
    elif a.stage in ("extras-scores", "reporting", "control-b", "seeds"):
        from flp import extras
        out = {"extras-scores": lambda: extras.scores(cfg, a.models), "reporting": lambda: extras.reporting(cfg), "control-b": lambda: extras.control_b(cfg), "seeds": lambda: extras.seeds(cfg, models=a.models)}[a.stage]()
    elif a.stage in ("judge", "judge-eval"):
        from flp import judges
        out = judges.run(cfg, a.tags, a.mode, a.device or "cpu", limit=a.limit) if a.stage == "judge" else judges.evaluate(cfg)
    elif a.stage == "extract-heads-lean-only":
        from flp import activations
        out = activations.extract_heads_lean_only(cfg, a.models, a.device)
    elif a.stage == "lean-only-control":
        from flp import sweep
        out = sweep.lean_only_control(cfg, a.models)
    elif a.stage in ("extract-heads", "sweep"):
        from flp import activations, sweep
        out = activations.extract_heads(cfg, a.models) if a.stage == "extract-heads" else sweep.run(cfg, a.models)
    elif a.stage == "agentic":
        from flp import agentic
        out = agentic.run(cfg, a.which, a.limit)
    elif a.stage in ("extract", "probe", "report"):
        from flp import activations, probes, report
        out = {"extract": lambda: activations.extract(cfg, a.models), "probe": lambda: probes.run(cfg, a.models), "report": lambda: report.write(cfg)}[a.stage]()
    else:
        if a.stage == "prover-export" and a.which != "originals":
            print(json.dumps(build.prover_export(cfg, a.which), indent=1)); return
        if a.stage == "generate" and a.only:
            print(json.dumps(build.generate(cfg, a.only), indent=1)); return
        out = getattr(build, {"certify-cheap": "certify_cheap", "certify-components": "certify_components", "prover-export": "prover_export", "prover-import": "prover_import", "stats": "statistics"}.get(a.stage, a.stage))(cfg)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:6000])


if __name__ == "__main__":
    main()
