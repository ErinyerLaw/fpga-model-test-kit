"""
This module is for pre HLS-synthesis process, including:
1. create HLS projects with specific top module
2. create tcl files for HLS flow (csim, csynth, cosim, export, syn, impl)
3. run HLS flow in parallel
"""
import os
import shutil
import threading
from time import time, sleep
from copy import deepcopy
import string

from constants import *

def create_subprojects(instances_root: str, case_names, overwrite=False):
    # if instances_root does not exist, create it
    if not os.path.exists(instances_root):
        os.makedirs(instances_root)

    # create subprojects
    for case_name in case_names:
        proj_name = "proj_" + case_name
        case_src = os.path.join(ROOT_DIR, 'case')
        src_src = os.path.join(ROOT_DIR, 'src')
        case_dest = os.path.join(instances_root, proj_name, 'case')
        src_dest = os.path.join(instances_root, proj_name, 'src')

        # if subproject exists, delete it
        if os.path.exists(case_dest):
            shutil.rmtree(case_dest)
        if os.path.exists(src_dest):
            shutil.rmtree(src_dest)

        shutil.copytree(case_src, case_dest, ignore=shutil.ignore_patterns('*.bin'), dirs_exist_ok=overwrite)
        shutil.copytree(src_src, src_dest, dirs_exist_ok=overwrite)


def remove_tcls(instances_root: str, case_names):
    for case_name in case_names:
        proj_name = "proj_" + case_name
        tcl_path = os.path.join(instances_root, proj_name, "run.tcl")
        os.remove(tcl_path)


def create_tcls(instances_root: str, case_names, do_csim=False, do_csynth=False, do_cosim=False, do_export=False, do_syn=False, do_impl=False, phys_opt="none"):
    def bool2tcl(_bool):
        return "1" if _bool else "0"

    for case_name in case_names:
        # read template
        template_path = os.path.join(ROOT_DIR, "template.tcl")
        with open(template_path) as f:
            content = f.read()

        # substitute
        template = string.Template(content)
        content = template.substitute(
            case_name=case_name,
            do_csim=bool2tcl(do_csim),
            do_csynth=bool2tcl(do_csynth),
            do_cosim=bool2tcl(do_cosim),
            do_export=bool2tcl(do_export),
            do_syn=bool2tcl(do_syn),
            do_impl=bool2tcl(do_impl),
            phys_opt=phys_opt
        )

        # 写入
        tcl_file_path = os.path.join(instances_root, f"proj_{case_name}", "run.tcl")
        with open(tcl_file_path, "w") as f:
            f.write(content)


def run_instances(instances_root: str, case_names, version="2026.1", max_threads=1):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    import subprocess
    import shutil
    executable = os.environ.get("VITIS_RUN") or shutil.which("vitis-run") or shutil.which("vitis-run.bat")
    if not executable:
        raise RuntimeError("Vitis HLS is unavailable in this terminal. Use START_HG_PIPE.cmd on Windows.")
    def run_one(case_name):
        case_dir = Path(instances_root)/("proj_"+case_name)
        print("Running "+case_name, flush=True)
        with (case_dir/"run.log").open("w") as stream:
            subprocess.run([executable,"--mode","hls","--tcl","run.tcl"], cwd=str(case_dir), stdout=stream, stderr=subprocess.STDOUT, check=True)
        print("Completed "+case_name, flush=True)
    with ThreadPoolExecutor(max_workers=max(1,int(max_threads))) as pool:
        list(pool.map(run_one,case_names))
