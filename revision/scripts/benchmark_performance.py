#!/usr/bin/env python3
"""Repeated per-call CPU/GPU timing for generator and full photo-to-sketch."""
import csv
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

from edge_priors import compute_edge_priors
from inference import load_rgb, photo_to_sketch, to_tensor
from models import load_generators


def sync(device):
    if device == "cuda": torch.cuda.synchronize()


def measure(fn, device, warmups, iterations):
    for _ in range(warmups): fn()
    sync(device)
    times=[]
    for _ in range(iterations):
        sync(device); t=time.perf_counter(); fn(); sync(device)
        times.append((time.perf_counter()-t)*1000)
    return times


def main():
    checkpoint="checkpoints/best_modelA.pt"; photo_path=sorted(Path("eval_data/ffhq_test").glob("*.png"))[0]
    device="cuda" if torch.cuda.is_available() else "cpu"
    net,_=load_generators(checkpoint,device)
    photo=load_rgb(str(photo_path)); edges=compute_edge_priors(photo).unsqueeze(0).to(device); tensor=to_tensor(photo,device)
    n=50; warm=5; blocks=2
    with torch.no_grad():
        model_blocks=[measure(lambda:net(tensor,edges),device,warm,n) for _ in range(blocks)]
        pipeline_blocks=[measure(lambda:photo_to_sketch(photo,net,device,mode="static"),device,warm,n) for _ in range(blocks)]
    model=[value for block in model_blocks for value in block]
    pipeline=[value for block in pipeline_blocks for value in block]
    rows=[]
    for name,vals in [("generator-only G_A",model),("full photo-to-sketch PEP",pipeline)]:
        mean=statistics.mean(vals); med=statistics.median(vals); sd=statistics.stdev(vals)
        rows.append({"pipeline":name,"mean_latency_ms":mean,"median_latency_ms":med,"std_latency_ms":sd,"fps":1000/mean,"input_resolution":"256x256","warmups_per_block":warm,"blocks":blocks,"timed_iterations_total":len(vals),"device":device,"hardware":platform.platform()+"; "+platform.machine(),"status":"two repeated timing blocks; excludes file I/O"})
    out=Path("revision/performance/performance_results.csv")
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    manifest={"python":sys.version,"platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),"cpu_count":os.cpu_count(),"torch":torch.__version__,"torch_threads":torch.get_num_threads(),"cuda_available":torch.cuda.is_available(),"mps_available":bool(torch.backends.mps.is_available()),"device":device,"checkpoint":checkpoint,"sample_image":photo_path.name,"resolution":[256,256],"warmups_per_block":warm,"blocks":blocks,"timed_iterations_per_block":n,"timed_iterations_total":blocks*n,"latency_ms":{"generator_only":model,"full_pipeline":pipeline},"timer":"time.perf_counter, synchronized if CUDA","excludes":"image file I/O and report plotting"}
    Path("revision/performance/performance_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(rows)


if __name__=="__main__":main()
