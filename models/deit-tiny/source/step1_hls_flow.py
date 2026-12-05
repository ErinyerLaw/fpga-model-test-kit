"""Run selected author HG-PIPE HLS cases using configured Windows AMD tools."""
import argparse
import os
from pre_syn_process import create_subprojects, create_tcls, run_instances, ROOT_DIR

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ['HEAD','PATCH_EMBED']+[kind+str(i) for kind in ['ATTN','MLP'] for i in range(12)]
    parser.add_argument('--modules',nargs='+',choices=choices,default=['HEAD'])
    parser.add_argument('--mode',choices=['csim','synth','check'],default='check')
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    instances = os.path.join(ROOT_DIR,'instances')
    create_subprojects(instances,args.modules,overwrite=True)
    create_tcls(instances,args.modules,do_csim=True,do_csynth=args.mode!='csim',
        do_cosim=args.mode=='check',do_export=args.mode!='csim')
    run_instances(instances,args.modules,max_threads=args.jobs)
