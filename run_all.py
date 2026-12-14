#!/usr/bin/env python3
"""Reproduce every number, table and figure of the homework with one command:

    python run_all.py

It reads ./data/{linear,xor,circles}.npz and writes ./results/ and ./figures/.
Stages: data checks -> Section 4 implementation checks -> Experiment A (train/val
only) -> Experiment B (train/val only) -> selections frozen to results/selection.json
-> test splits loaded for the first time -> Experiment C, figures and tables.
"""
from __future__ import annotations

import os

# Single-threaded BLAS: bitwise-reproducible arithmetic and comparable timings.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import sklearn  # noqa: E402

from load_data import load_archive  # noqa: E402  (supplied validator)
from generate_data import sample_circles, sample_linear, sample_xor  # noqa: E402
from mlhw import analysis, checks, experiments as ex, plotting  # noqa: E402
from mlhw.models import ReLUNetwork, params_to_lists  # noqa: E402
from mlhw.training import HISTORY_FIELDS, gradient_descent  # noqa: E402

SAMPLERS = {"linear": sample_linear, "xor": sample_xor, "circles": sample_circles}
LONG_RUN_UPDATES = 10_000


# Small I/O helpers
def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path: Path, obj):
    path.write_text(json.dumps(to_jsonable(obj), indent=2) + "\n")


def write_csv(path: Path, rows: list, fields: list):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def environment_info() -> dict:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "scikit_learn": sklearn.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "logical_cpus": os.cpu_count(),
            "blas_threads_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS",
                                                                "OPENBLAS_NUM_THREADS",
                                                                "MKL_NUM_THREADS")}}


def run_row(run: dict) -> dict:
    keys = ("dataset", "model", "feature_map", "h", "lambda", "C", "seed", "status",
            "failed_at_update", "updates_completed", "train_error", "val_error", "train_ce",
            "val_ce", "train_objective", "final_grad_norm", "weight_sq_norm",
            "dead_units_train", "time_train_only_s", "time_with_diagnostics_s", "time_fit_s",
            "timing_run_params_identical", "selected")
    return {k: run.get(k) for k in keys}


# LaTeX versions of the two report tables, written from the saved results
def pct(x, digits=2):
    return "--" if x is None else f"{100 * x:.{digits}f}"


def pct_ms(values, digits=2):
    v = np.asarray(values, dtype=float)
    return f"{100 * v.mean():.{digits}f} $\\pm$ {100 * v.std(ddof=1):.{digits}f}"


def fmt_lam(lam):
    return "0" if lam == 0 else f"$10^{{{int(round(np.log10(lam)))}}}$"


MODEL_LABEL = {"logistic": "Logistic", "svm": "Linear SVM", "network": "ReLU network",
               "logistic_mapped": r"Logistic on $\phi(x)$"}


def main_table_tex(final: list, references: dict) -> str:
    lines = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
             r"Data & Model & Selected & Train err. & Val. err. & Test err. & Test CE & Time (s) \\",
             r"\midrule"]
    for name in ex.DATASETS:
        rows = [f for f in final if f["dataset"] == name]
        for i, f in enumerate(rows):
            data_cell = name if i == 0 else ""
            if f["model"] == "network":
                sel = f"$h$={f['h']}, $\\lambda$={fmt_lam(f['lambda'])}"
                tr, va, te = (pct_ms(f["per_seed"][s]) for s in ("train_error", "val_error",
                                                                   "test_error"))
                ce = (f"{np.mean(f['per_seed']['test_ce']):.3f} $\\pm$ "
                      f"{np.std(f['per_seed']['test_ce'], ddof=1):.3f}")
                tm = f"{np.mean(f['per_seed']['time_train_only_s']):.2f}"
            else:
                sel = (f"$C$={f['C']:g}" if f["model"] == "svm"
                       else f"$\\lambda$={fmt_lam(f['lambda'])}")
                tr, va, te = pct(f["train_error"]), pct(f["val_error"]), pct(f["test_error"])
                ce = "--" if f["test_ce"] is None else f"{f['test_ce']:.3f}"
                tm = (f"{f['time_fit_s']:.2f}$^\\dagger$" if f["model"] == "svm"
                      else f"{f['time_train_only_s']:.2f}")
            lines.append(f"{data_cell} & {MODEL_LABEL[f['model']]} & {sel} & {tr} & {va} & {te} & "
                         f"{ce} & {tm} \\\\")
        r = references[name]
        lines.append(f" & \\textit{{Generating rule}} & \\textit{{reference}} & "
                     f"\\textit{{{pct(r['train'])}}} & \\textit{{{pct(r['val'])}}} & "
                     f"\\textit{{{pct(r['test'])}}} & -- & -- \\\\")
        if name != ex.DATASETS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def candidates_table_tex(all_runs: dict, selections: dict, net_summaries: dict) -> str:
    def cell(name, model, **kw):
        runs = [r for r in all_runs[name] if r["model"] == model
                and all(r.get(k) == v for k, v in kw.items())]
        if not runs:
            return "--"
        r = runs[0]
        if r["status"] != "finished":
            return "failed"
        text = f"{pct(r['val_error'])} ({pct(r['train_error'])})"
        sel = selections[name].get(model)
        chosen = sel is not None and (
            (model == "svm" and sel["C"] == kw.get("C")) or
            (model != "svm" and sel["lambda"] == kw.get("lambda")))
        return f"\\textbf{{{text}}}" if chosen else text

    lines = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
             r"Model & Setting & linear & xor & circles \\", r"\midrule"]
    for lam in ex.LOGISTIC["lambdas"]:
        lines.append(f"Logistic & $\\lambda$={fmt_lam(lam)} & " +
                     " & ".join(cell(n, "logistic", **{"lambda": lam}) for n in ex.DATASETS) + r" \\")
    for lam in ex.LOGISTIC["lambdas"]:
        lines.append(f"Logistic on $\\phi$ & $\\lambda$={fmt_lam(lam)} & " +
                     " & ".join(cell(n, "logistic_mapped", **{"lambda": lam}) for n in ex.DATASETS)
                     + r" \\")
    for C in ex.SVM["Cs"]:
        lines.append(f"Linear SVM & $C$={C:g} & " +
                     " & ".join(cell(n, "svm", C=C) for n in ex.DATASETS) + r" \\")
    lines.append(r"\midrule")
    for h in ex.NETWORK["widths"]:
        for lam in ex.NETWORK["lambdas"]:
            cells = []
            for n in ex.DATASETS:
                s = next(x for x in net_summaries[n] if x["h"] == h and x["lambda"] == lam)
                if not s["eligible"]:
                    cells.append("not eligible")
                    continue
                per = "/".join(f"{100 * e:.2f}" for e in s["val_error_per_seed"])
                text = f"{100 * s['val_error_mean']:.2f} [{per}]"
                sel = selections[n]["network"]
                if sel.get("selected") and sel["h"] == h and sel["lambda"] == lam:
                    text = f"\\textbf{{{text}}}"
                cells.append(text)
            lines.append(f"Network & $h$={h}, $\\lambda$={fmt_lam(lam)} & " + " & ".join(cells)
                         + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# Main pipeline
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    t_start = time.perf_counter()
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    res_dir, fig_dir = args.out_dir / "results", args.out_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    print(f"[env] Python {env['python']}, NumPy {env['numpy']}, scikit-learn "
          f"{env['scikit_learn']}, matplotlib {env['matplotlib']}; {env['cpu']}")

    # Stage 0: data files and formats
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    data_files = {}
    for name in ex.DATASETS:
        path = args.data_dir / f"{name}.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        data_files[name] = {"path": str(path.relative_to(args.data_dir.parent)
                                        if path.is_relative_to(args.data_dir.parent) else path),
                            "sha256": digest,
                            "matches_manifest": digest == manifest["files"][f"{name}.npz"]["sha256"]}
        if not data_files[name]["matches_manifest"]:
            raise SystemExit(f"{path} does not match data/manifest.json")
    # Format-only validation of every split (shapes, dtype, finiteness, labels).
    # Nothing beyond these format checks is taken from the test arrays at this stage.
    archives_for_checks = {name: load_archive(args.data_dir / f"{name}.npz")
                           for name in ex.DATASETS}
    data = {name: ex.load_splits(args.data_dir, name, ("train", "val")) for name in ex.DATASETS}

    # Stage 1: Section 4 implementation checks
    print("[checks] running implementation checks")
    chk = checks.run_all_checks(archives_for_checks,
                                {n: (data[n]["X_train"], data[n]["y_train"]) for n in ex.DATASETS})
    del archives_for_checks
    for name in ex.DATASETS:
        X_std = ex.InputPipeline.fit("identity", data[name]["X_train"])(data[name]["X_train"])
        chk.setdefault("logistic_smoothness", {})[name] = {
            f"lambda={lam:g}": {"L": (L := checks.logistic_smoothness_constant(X_std, lam)),
                                "lr_times_L": ex.LOGISTIC["lr"] * L}
            for lam in ex.LOGISTIC["lambdas"]}
    Xl, yl = data["linear"]["X_train"], data["linear"]["y_train"]
    margin = (2 * yl - 1) * (Xl[:, 0] + 0.6 * Xl[:, 1] - 0.15)
    chk["linear_separability"] = {"generating_rule_min_signed_margin_train": float(margin.min()),
                                  "strictly_separable_train": bool(margin.min() > 0)}
    write_json(res_dir / "checks.json", chk)

    # Stage 2-3: Experiments A and B (training and validation data only)
    all_runs, selections, net_summaries = {}, {}, {}
    for name in ex.DATASETS:
        print(f"[A] {name}: logistic, network, SVM")
        runs = ex.run_logistic_grid(name, data[name])
        runs += ex.run_network_grid(name, data[name])
        runs += ex.run_svm_grid(name, data[name])
        if name in ex.MAPPED_DATASETS:
            print(f"[B] {name}: logistic on phi_{name}")
            runs += ex.run_logistic_grid(name, data[name], feature_map=name)
        all_runs[name] = runs
        sel = {"logistic": ex.select_logistic([r for r in runs if r["model"] == "logistic"]),
               "svm": ex.select_svm([r for r in runs if r["model"] == "svm"]),
               "network": ex.select_network([r for r in runs if r["model"] == "network"])}
        if name in ex.MAPPED_DATASETS:
            sel["logistic_mapped"] = ex.select_logistic(
                [r for r in runs if r["model"] == "logistic_mapped"])
        selections[name] = sel
        net_summaries[name] = ex.network_config_summary([r for r in runs if r["model"] == "network"])
        for r in runs:
            s = sel.get(r["model"])
            if r["model"] == "svm":
                r["selected"] = s["C"] == r["C"]
            elif r["model"] == "network":
                r["selected"] = bool(s.get("selected")) and s["h"] == r["h"] and \
                    s["lambda"] == r["lambda"]
            else:
                r["selected"] = s is not None and s["lambda"] == r["lambda"]
        for s in net_summaries[name]:
            ns = sel["network"]
            s["selected"] = bool(ns.get("selected")) and ns["h"] == s["h"] and \
                ns["lambda"] == s["lambda"]

    failures = [run_row(r) for n in ex.DATASETS for r in all_runs[n]
                if r["status"] != "finished"]
    frozen = {"frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              "test_arrays_loaded_before_freezing": False,
              "curve_dataset_fixed_in_advance": ex.CURVE_DATASET,
              "selections": selections, "failed_runs": failures}
    write_json(res_dir / "selection.json", frozen)
    cand_fields = list(run_row({}).keys())
    write_csv(res_dir / "validation_candidates.csv",
              [run_row(r) for n in ex.DATASETS for r in all_runs[n]], cand_fields)
    write_csv(res_dir / "network_config_summary.csv",
              [dict(dataset=n, **{k: (json.dumps(v) if isinstance(v, list) else v)
                                  for k, v in s.items()})
               for n in ex.DATASETS for s in net_summaries[n]],
              ["dataset", "h", "lambda", "eligible", "n_finished", "n_required",
               "val_mistakes_sum", "val_error_mean", "val_error_sd", "val_error_per_seed",
               "selected"])
    print("[freeze] selections written to results/selection.json")
    for n in ex.DATASETS:
        print(f"         {n}: " + json.dumps(to_jsonable(
            {k: {kk: v.get(kk) for kk in ("lambda", "C", "h") if kk in v}
             for k, v in selections[n].items()})))

    # Stage 4: Experiment C (test splits read for the first time)
    test = {name: ex.load_splits(args.data_dir, name, ("test",)) for name in ex.DATASETS}
    final, per_run_eval = [], {}
    for name in ex.DATASETS:
        splits = {"train": (data[name]["X_train"], data[name]["y_train"]),
                  "val": (data[name]["X_val"], data[name]["y_val"]),
                  "test": (test[name]["X_test"], test[name]["y_test"])}
        for model_kind in ("logistic", "svm", "network", "logistic_mapped"):
            if model_kind not in selections[name]:
                continue
            chosen = [r for r in all_runs[name] if r["model"] == model_kind and r["selected"]]
            if not chosen:
                final.append({"dataset": name, "model": model_kind, "selected": False})
                continue
            if model_kind == "network":
                evals = [ex.evaluate_handwritten(r, splits) for r in chosen]
                per_seed = {f"{s}_{m}": [e[s][m] for e in evals]
                            for s in ("train", "val", "test") for m in ("error", "ce")}
                per_seed["seed"] = [r["seed"] for r in chosen]
                per_seed["time_train_only_s"] = [r["time_train_only_s"] for r in chosen]
                per_seed["time_with_diagnostics_s"] = [r["time_with_diagnostics_s"]
                                                       for r in chosen]
                per_seed["dead_units_train"] = [r["dead_units_train"] for r in chosen]
                entry = {"dataset": name, "model": "network", "h": chosen[0]["h"],
                         "lambda": chosen[0]["lambda"], "per_seed": per_seed}
                for key in ("train_error", "val_error", "test_error", "train_ce", "val_ce",
                            "test_ce", "time_train_only_s", "time_with_diagnostics_s"):
                    vals = np.array(per_seed[key], dtype=float)
                    entry[f"{key}_mean"] = float(vals.mean())
                    entry[f"{key}_sd"] = float(vals.std(ddof=1))
                for r, e in zip(chosen, evals):
                    per_run_eval[(name, "network", r["seed"])] = e
            else:
                r = chosen[0]
                e = (ex.evaluate_svm(r, splits) if model_kind == "svm"
                     else ex.evaluate_handwritten(r, splits))
                per_run_eval[(name, model_kind, None)] = e
                entry = {"dataset": name, "model": model_kind, "lambda": r.get("lambda"),
                         "C": r.get("C"), "h": None}
                for s in ("train", "val", "test"):
                    entry[f"{s}_error"] = e[s]["error"]
                    entry[f"{s}_ce"] = e[s]["ce"]
                entry["time_train_only_s"] = r.get("time_train_only_s")
                entry["time_with_diagnostics_s"] = r.get("time_with_diagnostics_s")
                entry["time_fit_s"] = r.get("time_fit_s")
            final.append(entry)

    # Reference rules: on the supplied splits and by Monte Carlo on fresh draws.
    print("[ref] reference rules and best half-planes (Monte Carlo on fresh draws)")
    mc = analysis.monte_carlo_references(SAMPLERS)
    references = {}
    for name in ex.DATASETS:
        ref = {s: float(np.mean(analysis.reference_rule(name, X) != y))
               for s, (X, y) in {"train": (data[name]["X_train"], data[name]["y_train"]),
                                 "val": (data[name]["X_val"], data[name]["y_val"]),
                                 "test": (test[name]["X_test"], test[name]["y_test"])}.items()}
        ref["population_mc"] = mc[name]
        ref["best_halfplane_train"] = analysis.best_halfplane_error(data[name]["X_train"],
                                                                    data[name]["y_train"])
        references[name] = ref
    sampling = {f"n={n}": {"hoeffding_95_halfwidth": analysis.hoeffding_halfwidth(n),
                           "binomial_se_at_10pct": float(np.sqrt(0.1 * 0.9 / n)),
                           "binomial_se_at_5pct": float(np.sqrt(0.05 * 0.95 / n)),
                           "one_mistake": 1.0 / n}
                for n in (6000, 2000, 1000)}

    # Objective-vs-error monotonicity for every run (Experiment C question).
    monotonicity = [{**{k: r.get(k) for k in ("dataset", "model", "h", "lambda", "seed")},
                     **ex.objective_vs_error_steps(r["history"])}
                    for n in ex.DATASETS for r in all_runs[n] if r["model"] != "svm"]

    # Figures
    print("[fig] decision regions, training curves")
    panels, grid_arrays = {}, {}
    for name in ex.DATASETS:
        X_raw = data[name]["X_train"]
        xlim, ylim = plotting.axis_limits(X_raw)
        xx, yy, G = plotting.make_grid(xlim, ylim)
        grid_arrays[f"{name}__xx"], grid_arrays[f"{name}__yy"] = xx, yy
        panels[name] = {}
        for kind in ("logistic", "svm", "network", "logistic_mapped"):
            chosen = [r for r in all_runs[name] if r["model"] == kind and r.get("selected")]
            if kind == "network":
                chosen = [r for r in chosen if r["seed"] == 0]     # seed zero, fixed in advance
            if not chosen:
                continue
            r = chosen[0]
            if kind == "svm":
                values = r["svc"].decision_function(r["pipeline"](G)).reshape(xx.shape)
                label = r["svc"].predict(r["pipeline"](G)).reshape(xx.shape)
                level = 0.0
                sub = f"$C$={r['C']:g}"
                e = per_run_eval[(name, "svm", None)]
            else:
                values = r["model_obj"].predict_proba(r["params"], r["pipeline"](G)).reshape(xx.shape)
                label = (values >= 0.5).astype(int)
                level = 0.5
                lam = fmt_lam(r["lambda"])
                sub = (f"$h$={r['h']}, $\\lambda$={lam}, seed 0" if kind == "network"
                       else f"$\\lambda$={lam}")
                e = per_run_eval[(name, kind, 0 if kind == "network" else None)]
            sub += f"; test {100 * e['test']['error']:.1f}%"
            constant = int(label.flat[0]) if np.all(label == label.flat[0]) else None
            panels[name][kind] = {"xx": xx, "yy": yy, "label": label, "level_values": values,
                                  "level": level, "constant": constant, "subtitle": sub,
                                  "xlim": xlim, "ylim": ylim}
            grid_arrays[f"{name}__{kind}__{'decision_function' if kind == 'svm' else 'proba'}"] = values
            grid_arrays[f"{name}__{kind}__label"] = label
    plotting.decision_figure(panels, {n: (data[n]["X_train"], data[n]["y_train"])
                                      for n in ex.DATASETS}, fig_dir / "decision_regions")
    np.savez_compressed(res_dir / "decision_grids.npz", **grid_arrays)

    cd = ex.CURVE_DATASET
    log_sel = next(r for r in all_runs[cd] if r["model"] == "logistic" and r["selected"])
    net_sel = sorted([r for r in all_runs[cd] if r["model"] == "network" and r["selected"]],
                     key=lambda r: r["seed"])
    plotting.curves_figure(log_sel, net_sel, cd,
                           references[cd]["population_mc"]["reference_rule_error"],
                           fig_dir / f"training_curves_{cd}")

    # Supplementary diagnostic (not used for any selection): does h=2 escape its
    # plateau with a 10x longer budget? Training and validation data only.
    print("[supp] h=2 networks for 10,000 updates")
    long_runs = []
    for name in ex.MAPPED_DATASETS:
        pipe = ex.InputPipeline.fit("identity", data[name]["X_train"])
        X, y = pipe(data[name]["X_train"]), data[name]["y_train"]
        Xv, yv = pipe(data[name]["X_val"]), data[name]["y_val"]
        for seed in ex.NETWORK["seeds"]:
            model = ReLUNetwork(2, 2)
            res = gradient_descent(model, model.init_params(seed), X, y, 0.0, ex.NETWORK["lr"],
                                   LONG_RUN_UPDATES, Xv, yv, record_every=10)
            long_runs.append({"dataset": name, "seed": seed, "h": 2, "lambda": 0.0,
                              "status": res["status"], "history": res["history"],
                              "final_params": params_to_lists(res["params"])})
    plotting.long_runs_figure(long_runs, fig_dir / "supplementary_long_runs")

    # Save every number behind the plots and tables
    hist_rows = []
    for n in ex.DATASETS:
        for r in all_runs[n]:
            if r["model"] == "svm":
                continue
            h = r["history"]
            for i, step in enumerate(h["step"]):
                if np.isnan(h["train_objective"][i]):
                    continue
                hist_rows.append({"dataset": n, "model": r["model"], "feature_map": r["feature_map"],
                                  "h": r["h"], "lambda": r["lambda"], "seed": r["seed"],
                                  "step": int(step),
                                  **{f: repr(float(h[f][i])) for f in HISTORY_FIELDS}})
    hist_fields = ["dataset", "model", "feature_map", "h", "lambda", "seed", "step",
                   *HISTORY_FIELDS]
    write_csv(res_dir / "histories.csv", hist_rows, hist_fields)
    write_csv(res_dir / "supplementary_long_runs.csv",
              [{"dataset": lr["dataset"], "h": 2, "lambda": 0.0, "seed": lr["seed"],
                "step": int(s), **{f: repr(float(lr["history"][f][i])) for f in HISTORY_FIELDS}}
               for lr in long_runs for i, s in enumerate(lr["history"]["step"])],
              hist_fields)
    write_csv(res_dir / "final_results.csv",
              [{**{k: v for k, v in f.items() if k != "per_seed"},
                **({"per_seed": json.dumps(to_jsonable(f["per_seed"]))} if "per_seed" in f else {})}
               for f in final],
              ["dataset", "model", "lambda", "C", "h", "train_error", "val_error", "test_error",
               "train_ce", "val_ce", "test_ce", "train_error_mean", "train_error_sd",
               "val_error_mean", "val_error_sd", "test_error_mean", "test_error_sd",
               "train_ce_mean", "val_ce_mean", "test_ce_mean", "test_ce_sd",
               "time_train_only_s", "time_train_only_s_mean", "time_train_only_s_sd",
               "time_with_diagnostics_s", "time_with_diagnostics_s_mean", "time_fit_s",
               "per_seed"])
    models = {}
    for n in ex.DATASETS:
        for r in all_runs[n]:
            if not r.get("selected"):
                continue
            key = f"{n}/{r['model']}" + (f"/seed{r['seed']}" if r["model"] == "network" else "")
            entry = {"pipeline": r["pipeline"].to_dict(),
                     "hyperparameters": {k: r.get(k) for k in ("lambda", "C", "h", "seed")}}
            if r["model"] == "svm":
                entry.update({"coef": r["coef"], "intercept": r["intercept"],
                              "n_support": r["n_support"]})
            else:
                entry["params"] = params_to_lists(r["params"])
            models[key] = entry
    write_json(res_dir / "models.json", models)
    (res_dir / "table_main.tex").write_text(main_table_tex(final, references))
    (res_dir / "table_candidates.tex").write_text(
        candidates_table_tex(all_runs, selections, net_summaries))

    runtime = time.perf_counter() - t_start
    summary = {
        "started": started, "finished": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_runtime_s": runtime, "environment": env, "data_files": data_files,
        "protocol": {"n_updates": ex.N_UPDATES, "record_every": ex.RECORD_EVERY,
                     "logistic": ex.LOGISTIC, "network": ex.NETWORK, "svm": ex.SVM,
                     "timing_repeats": ex.TIMING_REPEATS, "curve_dataset": ex.CURVE_DATASET,
                     "long_run_updates": LONG_RUN_UPDATES,
                     "seeds": {"network_init": list(ex.NETWORK["seeds"]),
                               "checks_rng": 12345, "monte_carlo": analysis.MC_SEEDS}},
        "selection": frozen, "final_results": final, "references": references,
        "sampling_uncertainty": sampling, "monotonicity": monotonicity,
        "failed_runs": failures,
        "supplementary_long_runs": [{k: v for k, v in lr.items() if k != "history"} |
                                    {"final_train_error": float(lr["history"]["train_error"][-1]),
                                     "final_val_error": float(lr["history"]["val_error"][-1]),
                                     "final_grad_norm": float(lr["history"]["grad_norm"][-1])}
                                    for lr in long_runs],
    }
    write_json(res_dir / "results.json", summary)
    print(f"[done] total runtime {runtime:.1f} s; outputs in {res_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
