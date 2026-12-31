import numpy as np
from srs.phase49_failure_prediction import Phase49Config, _simulate_scenario, run_phase49_experiment

def test_snapshots_are_finite_and_labels_binary():
    adj=np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]],dtype=float)
    cfg=Phase49Config(seeds=tuple(range(20)),graph_families=("ring",),load_levels=(0.8,),bootstrap_samples=200)
    rows,scenario=_simulate_scenario(adj,np.ones(4),0.8,0,cfg,1,"ring",0.8)
    assert rows and all(r["label"] in (0,1) for r in rows)
    assert all(np.isfinite(r[k]) for r in rows for k in ("degree_fraction","utilization","headroom_fraction","incoming_pending_fraction"))
    assert scenario["peak_failed_nodes"]>=1

def test_grouped_holdout_and_ablation_models():
    cfg=Phase49Config(seeds=tuple(range(24)),graph_families=("ring","random"),bootstrap_samples=200)
    result=run_phase49_experiment(cfg)
    assert result["scenario_count"]==24*2*3
    assert result["train_seed_groups"]+result["test_seed_groups"]==24
    assert set(result["metrics"])=={"load_only_control","structural_only","telemetry_only","combined"}
    assert result["snapshot_count"]==result["train_snapshot_count"]+result["test_snapshot_count"]
    assert result["paired_group_bootstrap"]["combined_vs_telemetry"]["bootstrap_samples"]==200
