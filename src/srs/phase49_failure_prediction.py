"""Phase 4.9: leakage-aware prediction of next-wave service failures."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, json
from typing import Any
import numpy as np
from .experiment import _make_graph
from .phase47_validation import _fit_logistic, _predict, _metrics

ARCH=("degree_fraction","active_neighbour_fraction","neighbour_degree_mean")
TELEMETRY=("utilization","headroom_fraction","incoming_pending_fraction","neighbour_utilization_mean","neighbour_utilization_max")
LOAD_CONTROL=("utilization","incoming_pending_fraction")
FEATURES=ARCH+TELEMETRY

@dataclass(frozen=True)
class Phase49Config:
    seeds: tuple[int,...]=tuple(range(80))
    graph_families: tuple[str,...]=("ring","random","star","mesh")
    load_levels: tuple[float,...]=(0.45,0.65,0.8)
    n_nodes:int=8
    random_edge_probability:float=0.25
    threshold:float=0.95
    max_steps:int=20
    test_seed_fraction:float=0.25
    bootstrap_samples:int=2000
    experiment_seed:int=20261231
    def validate(self):
        if len(self.seeds)<20 or len(set(self.seeds))!=len(self.seeds): raise ValueError("at least 20 unique seeds are required")
        if self.n_nodes<4: raise ValueError("n_nodes must be at least 4")
        if not self.graph_families or any(x not in {"ring","random","star","mesh"} for x in self.graph_families): raise ValueError("unsupported graph family")
        if not self.load_levels or any(not 0<x<1 for x in self.load_levels): raise ValueError("load levels must be in (0, 1)")
        if not 0<self.random_edge_probability<=1: raise ValueError("random edge probability must be in (0, 1]")
        if not 0.5<self.threshold<=1.5 or self.max_steps<1: raise ValueError("invalid threshold or max_steps")
        if not 0.15<=self.test_seed_fraction<=0.4: raise ValueError("test_seed_fraction must be between 0.15 and 0.4")
        if self.bootstrap_samples<200: raise ValueError("bootstrap_samples must be at least 200")

def _node_features(adjacency,current,pending,capacity,active,node):
    n=len(capacity); neighbours=np.flatnonzero((adjacency[node]>0)&active); degree=int(np.count_nonzero(adjacency[node]>0))
    ratios=current/np.maximum(capacity,1e-12)
    nm=float(np.mean(ratios[neighbours])) if len(neighbours) else 0.0
    nx=float(np.max(ratios[neighbours])) if len(neighbours) else 0.0
    nd=float(np.mean(np.count_nonzero(adjacency[neighbours]>0,axis=1)))/max(n-1,1) if len(neighbours) else 0.0
    return {"degree_fraction":degree/max(n-1,1),"active_neighbour_fraction":len(neighbours)/max(degree,1),
      "neighbour_degree_mean":nd,"utilization":current[node]/max(capacity[node],1e-12),
      "headroom_fraction":max(capacity[node]-current[node],0.0)/max(capacity[node],1e-12),
      "incoming_pending_fraction":pending[node]/max(capacity[node],1e-12),
      "neighbour_utilization_mean":nm,"neighbour_utilization_max":nx}

def _simulate_scenario(adjacency,capacity,utilization,initial_failed,cfg,seed,family,load):
    n=len(capacity); current=utilization*capacity; active=np.ones(n,dtype=bool); active[initial_failed]=False
    pending=np.zeros(n); targets=np.flatnonzero(adjacency[initial_failed]>0)
    if len(targets): pending[targets]=current[initial_failed]/len(targets)
    current[initial_failed]=0.0; records=[]; failed_trace=[1]
    for wave in range(1,cfg.max_steps+1):
        candidates=np.flatnonzero(active); projected=current+pending
        overloaded=active&(projected>cfg.threshold*capacity)
        for node in candidates:
            records.append({"seed":int(seed),"family":family,"load":float(load),"wave":wave,
              "service_index":int(node),"label":int(overloaded[node]),
              **_node_features(adjacency,current,pending,capacity,active,int(node))})
        current[active]=projected[active]; pending=np.zeros(n)
        if not np.any(overloaded): break
        next_pending=np.zeros(n)
        for node in np.flatnonzero(overloaded):
            carried=float(current[node]); active[node]=False; current[node]=0.0
            recipients=np.flatnonzero((adjacency[node]>0)&active)
            if len(recipients): next_pending[recipients]+=carried/len(recipients)
        pending=next_pending; failed_trace.append(int(np.sum(~active)))
    scenario={"seed":int(seed),"family":family,"load":float(load),"initial_failed_node":int(initial_failed),
      "peak_failed_nodes":int(np.sum(~active)),"cascade":bool(np.sum(~active)>=2),"failed_count_trace":failed_trace}
    return records,scenario

def _grouped_brier_delta(y,left,right,groups,samples,seed):
    unique=np.unique(groups); index={g:np.flatnonzero(groups==g) for g in unique}; rng=np.random.default_rng(seed); draws=[]
    for _ in range(samples):
        chosen=rng.choice(unique,len(unique),replace=True); idx=np.concatenate([index[g] for g in chosen])
        draws.append(float(np.mean((left[idx]-y[idx])**2)-np.mean((right[idx]-y[idx])**2)))
    return {"mean_delta_brier":float(np.mean((left-y)**2)-np.mean((right-y)**2)),
      "ci95":[float(np.quantile(draws,.025)),float(np.quantile(draws,.975))],
      "bootstrap_samples":int(samples),"bootstrap_unit":"held_out_seed_cluster"}

def run_phase49_experiment(config=None):
    cfg=config or Phase49Config(); cfg.validate(); records=[]; scenarios=[]
    for seed in cfg.seeds:
        for fi,family in enumerate(cfg.graph_families):
            gs=int(seed*10007+fi*7919+cfg.experiment_seed)
            adj=_make_graph(np.random.default_rng(gs),cfg.n_nodes,family,cfg.random_edge_probability)
            cap=np.random.default_rng(gs+1).uniform(.88,1.12,cfg.n_nodes)
            initial=int(np.random.default_rng(gs+2).integers(0,cfg.n_nodes))
            for load in cfg.load_levels:
                rows,scenario=_simulate_scenario(adj,cap,load,initial,cfg,int(seed),family,float(load))
                records.extend(rows); scenarios.append(scenario)
    if not records: raise ValueError("no prediction snapshots were generated")
    rng=np.random.default_rng(cfg.experiment_seed+91); unique=np.asarray(sorted(set(cfg.seeds)))
    shuffled=rng.permutation(unique); nt=max(3,int(round(len(shuffled)*cfg.test_seed_fraction)))
    test_seeds=set(int(x) for x in shuffled[:nt])
    train=np.asarray([int(r["seed"]) not in test_seeds for r in records]); test=~train
    y=np.asarray([r["label"] for r in records],dtype=float)
    if len(set(np.asarray([r["seed"] for r in records])[train]))<10 or len(test_seeds)<3: raise ValueError("too few seed groups")
    if len(np.unique(y[train]))!=2 or len(np.unique(y[test]))!=2: raise ValueError("both classes must occur in training and test")
    matrix=np.asarray([[r[f] for f in FEATURES] for r in records],dtype=float)
    sets={"load_only_control":LOAD_CONTROL,"structural_only":ARCH,"telemetry_only":TELEMETRY,"combined":ARCH+TELEMETRY}
    preds={}; metrics={}; groups=np.asarray([r["seed"] for r in records],dtype=int)[test].astype(str)
    for name,cols in sets.items():
        ix=[FEATURES.index(c) for c in cols]; fit=_fit_logistic(matrix[train][:,ix],y[train],ridge=1.0)
        preds[name]=_predict(matrix[test][:,ix],fit); metrics[name]={**_metrics(y[test],preds[name]),"feature_count":len(cols)}
    intervals={"combined_vs_telemetry":_grouped_brier_delta(y[test],preds["telemetry_only"],preds["combined"],groups,cfg.bootstrap_samples,cfg.experiment_seed+101),
      "combined_vs_load_only":_grouped_brier_delta(y[test],preds["load_only_control"],preds["combined"],groups,cfg.bootstrap_samples,cfg.experiment_seed+102)}
    payload={"config":asdict(cfg),"records":records,"scenarios":scenarios,"metrics":metrics,"intervals":intervals}
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return {"schema_version":"srs.phase-4-9-next-wave-failure-prediction.v0.1",
      "experiment":"phase_4_9_pre_decision_next_wave_failure_prediction",
      "research_status":"synthetic_temporally_ordered_seed_held_out_prediction_not_production_validation",
      "config":asdict(cfg),"scenario_count":len(scenarios),"snapshot_count":len(records),
      "train_snapshot_count":int(train.sum()),"test_snapshot_count":int(test.sum()),
      "train_seed_groups":int(len(unique)-len(test_seeds)),"test_seed_groups":int(len(test_seeds)),
      "test_seeds":sorted(test_seeds),"positive_rate_train":float(np.mean(y[train])),
      "positive_rate_test":float(np.mean(y[test])),"metrics":metrics,"paired_group_bootstrap":intervals,
      "cascade_rate":float(np.mean([x["cascade"] for x in scenarios])),
      "mean_peak_failed_nodes":float(np.mean([x["peak_failed_nodes"] for x in scenarios])),
      "scenario_results":scenarios,"sha256":digest,
      "temporal_contract":{"features":"state, topology and pending load before applying the current wave's pending load",
       "target":"whether service exceeds threshold after the pending load is applied",
       "initial_failure":"initiating service excluded","split":"complete random seed clusters held out"},
      "limitations":["Synthetic graph, capacity, load and threshold assumptions are not production calibrated.",
       "Pending load is assumed observable before the next overload decision; production may only estimate it.",
       "Outcome is next-wave overload, not a natural incident or user-visible outage.",
       "Seed-held-out validation does not hold out unseen topology families or independent environments.",
       "Fixed logistic baselines are not tuned production predictors.","No causal topology-intervention claim is established."]}

def main(argv=None):
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",default="phase-4-9-results.json")
    p.add_argument("--seeds",type=int,default=80); p.add_argument("--bootstrap-samples",type=int,default=2000)
    p.add_argument("--experiment-seed",type=int,default=20261231); a=p.parse_args(argv)
    result=run_phase49_experiment(Phase49Config(seeds=tuple(range(a.seeds)),bootstrap_samples=a.bootstrap_samples,experiment_seed=a.experiment_seed))
    Path(a.output).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("experiment","scenario_count","snapshot_count","train_snapshot_count","test_snapshot_count","metrics","paired_group_bootstrap","sha256")},indent=2))

if __name__=="__main__": main()
