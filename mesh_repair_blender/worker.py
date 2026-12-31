"""Standalone worker launched by Blender's bundled Python."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback


PACKAGE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PACKAGE_DIR / "vendor"
if VENDOR_DIR.is_dir():
    sys.path.insert(0, str(VENDOR_DIR))

_DLL_HANDLES = []
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for directory in (VENDOR_DIR, VENDOR_DIR / "meshlib", VENDOR_DIR / "bin"):
        if directory.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))

# Executing this file directly makes the embedded core a top-level package.
sys.path.insert(0, str(PACKAGE_DIR))


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


class Channel:
    def __init__(self, path: Path):
        self.stream = path.open("a", encoding="utf-8", buffering=1)
        self.last_progress = None
        self.log_tail = deque(maxlen=100)
        self.started = time.monotonic()

    def send(self, kind: str, value) -> None:
        if kind == "progress":
            self.last_progress = value
        elif kind == "log":
            self.log_tail.append(value)
        event = {"type": kind, "value": value, "elapsed_seconds": round(time.monotonic()-self.started, 3)}
        self.stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self) -> None:
        self.stream.close()


def _supervise_check(command, args):
    # No MeshLib import in this process. A native call may hold the GIL and
    # ignore callbacks. Keep the completed inspection and bound only the advice.
    marker = args.job_dir / "advice-start.json"
    best = args.job_dir / "advice-best.json"
    best.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    args.result_file.unlink(missing_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = subprocess.Popen(command, creationflags=flags)
    job = None
    try:
        if os.name == "nt":
            from core.windows_job import own_solver
            job = own_solver(process)
        while not marker.is_file() and process.poll() is None:
            time.sleep(.035)
        if not marker.is_file():
            return process.wait()
        clock = json.loads(marker.read_text(encoding="utf-8"))
        timed_out = False
        try:
            process.wait(timeout=max(0., clock["start"] + clock["budget"] - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait()
        if args.result_file.is_file() and (process.returncode == 0 or timed_out):
            return 0
        report_path = args.job_dir.parent / "report.json"
        report = json.loads((args.job_dir / "inspection.json").read_text(encoding="utf-8"))
        elapsed = time.monotonic()-clock["start"]
        reason = "time_budget" if timed_out else "measurement"
        if best.is_file():
            report["tolerance_advice"] = json.loads(best.read_text(encoding="utf-8"))
            report["tolerance_advice"].update(confidence="limited", stop_reason=reason)
        else:
            report["tolerance_advice"]["reason"] = reason
        report["tolerance_advice"]["elapsed_seconds"] = round(elapsed, 3)
        report["elapsed_seconds"] += elapsed
        _atomic_json(report_path, report)
        channel = Channel(args.progress_file)
        try:
            channel.send("progress", {"percent": 100, "stage": "Проверка завершена"})
        finally:
            channel.close()
        _atomic_json(args.result_file, {"status": "ok", "operation": "check", "report": str(report_path)})
        return 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if job is not None:
            job.Close()


def main(argv=None, *, diagnostics_only=False) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("check", "repair", "heatmap"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--progress-file", required=True, type=Path)
    parser.add_argument("--result-file", required=True, type=Path)
    parser.add_argument("--vertices", type=Path)
    parser.add_argument("--faces", type=Path)
    parser.add_argument("--distances", type=Path)
    parser.add_argument("--inspection-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.job_dir.mkdir(parents=True, exist_ok=True)
    if args.operation == "check" and not args.inspection_child:
        prefix = [sys.executable]
        if Path(sys.executable).stem.lower().startswith("blender"):
            prefix += ["--background", "--factory-startup", "--python", __file__, "--"]
        else:
            prefix.append(__file__)
        try:
            return _supervise_check([*prefix, *argv, "--inspection-child"], args)
        except OSError:
            # A restricted Windows host can forbid child processes or nested jobs.
            # The original Blender worker can still run the ordinary inspection.
            return main([*argv, "--inspection-child"], diagnostics_only=True)
    channel = Channel(args.progress_file)
    try:
        from core.engine import Settings, clean_json, run

        values = json.loads(args.settings.read_text(encoding="utf-8"))
        checked_advice = values.pop("checked_advice", None)
        settings = Settings(**values)
        if args.operation == "heatmap":
            from heatmap_compute import measure

            if args.vertices is None or args.distances is None:
                raise ValueError("Heatmap array paths are required.")
            report = measure(args.source, args.vertices, args.distances, settings.disable_cuda,
                             lambda event: channel.send("progress", event))
        elif args.operation == "check":
            from core.inspection import inspect_mesh

            def ready(report):
                _atomic_json(args.job_dir / "inspection.json", clean_json(report))
                _atomic_json(args.job_dir / "advice-start.json",
                             {"start": time.monotonic(), "budget": report["tolerance_advice"]["budget_seconds"]})

            report = inspect_mesh(args.source, lambda text: channel.send("log", text),
                                  lambda event: channel.send("progress", event), settings=settings, ready=ready, measure_tolerance=not diagnostics_only,
                                  trial_dir=args.job_dir,
                                  on_valid=lambda hint: _atomic_json(args.job_dir / "advice-best.json", clean_json(hint)))
        else:
            if args.vertices is None or args.faces is None:
                raise ValueError("Result array paths are required for repair.")
            from core.checked_repair import reuse_result
            outputs = (args.vertices, args.faces)
            report = reuse_result(args.source, settings, checked_advice, args.job_dir, outputs)
            if report is None:
                report = run(args.source, settings=settings, emit=lambda text: channel.send("log", text),
                             progress=lambda event: channel.send("progress", event), work_dir=args.job_dir,
                             checked_advice=checked_advice, array_output=outputs,
                             checkpoint=lambda data: channel.send("diagnostic", data))
            else:
                channel.send("progress", {"percent": 100, "stage": "Передача проверенной сетки"})
            if (args.source.parent / 'corners.json').is_file():
                import attributes
                try:
                    report['attribute_transfer'] = attributes.project(args.source, outputs)
                except Exception as exc:
                    (args.source.parent / 'result-corners.npz').unlink(missing_ok=True)
                    report.setdefault('warnings', []).append('Не удалось перенести атрибуты. '+str(exc))
        report = clean_json(report)
        report_path = args.job_dir.parent / "report.json"
        _atomic_json(report_path, report)
        _atomic_json(args.result_file, {"status": "ok", "operation": args.operation,
                                       "report": str(report_path)})
        return 0
    except Exception as exc:
        try:
            from core.engine import RepairRetryRequired, clean_json
        except Exception:
            RepairRetryRequired = ()

            def clean_json(value):
                return value
        if isinstance(exc, RepairRetryRequired):
            retry_report = clean_json(exc.report)
            report_path = args.job_dir.parent / "report.json"
            _atomic_json(report_path, retry_report)
            _atomic_json(args.result_file, {"status": exc.status, "message": str(exc),
                                           "report": str(report_path)})
            return 2
        trace_path = args.job_dir.parent / "worker-error.txt"
        trace = traceback.format_exc()
        trace_path.write_text(trace, encoding="utf-8")
        report = dict(getattr(exc, "report", {}))
        report.update(status="error", error=str(exc), operation=args.operation,
                      last_progress=channel.last_progress, log_tail=list(channel.log_tail), traceback=trace)
        if "settings" not in report and "values" in locals():
            report["settings"] = values
        report_path = args.job_dir.parent / "report.json"
        _atomic_json(report_path, clean_json(report))
        _atomic_json(args.result_file, {"status": "error", "message": str(exc), "trace": str(trace_path),
                                       "report": str(report_path)})
        return 1
    finally:
        channel.close()


if __name__ == "__main__":
    raise SystemExit(main())
