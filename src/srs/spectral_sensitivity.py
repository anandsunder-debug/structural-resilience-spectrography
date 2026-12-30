"""Phase 4.3 spectral sensitivity analysis for matched structural interventions."""
from __future__ import annotations
from typing import Any
import hashlib, json
import numpy as np
from .experiment import _make_graph
from .interventions import RedundantDependencyConfig, apply_redundant_dependency_intervention

def _safe_cv(values: np.ndarray) -> float:
    mean=float(np.mean(values))
    return float(np.std(values)/abs(mean)) if abs(mean)>1e-12 else 0.0

def _laplacian_metrics(adjacency: np.ndarray) -> dict[str,float]:
    undirected=((adjacency>0)|(adjacency.T>0)).astype(float)
    np.fill_diagonal(undirected,0.0)
    degree=undirected.sum(axis=1)
    eigenvalues=np.maximum(np.linalg.eigvalsh(np.diag(degree)-undirected),0.0)
    lambda2=float(eigenvalues[1]) if len(eigenvalues)>1 else 0.0
    _,vectors=np.linalg.eigh(undirected)
    principal=vectors[:,-1]; principal=principal/max(float(np.linalg.norm(principal)),1e-12)
    return {
      "algebraic_connectivity_lambda2":lambda2,
      "laplacian_largest_eigenvalue":float(eigenvalues[-1]),
      "laplacian_spectral_gap":lambda2,
      "symmetrized_adjacency_spectral_radius":float(np.max(np.abs(np.linalg.eigvalsh(undirected)))),
      "degree_mean":float(np.mean(degree)),"degree_cv":_safe_cv(degree),
      "degree_max":float(np.max(degree)),
      "edge_density":float(np.sum(undirected)/max(1,len(degree)*(len(degree)-1))),
      "principal_eigenvector_ipr":float(np.sum(principal**4)),
      "isolated_node_count":int(np.sum(degree==0)),
      "connected_component_count":int(np.sum(eigenvalues<1e-9)),
      "directed_adjacency_spectral_radius":float(np.max(np.abs(np.linalg.eigvals(adjacency)))),
      "directed_edge_count":int(np.count_nonzero(adjacency)),
      "undirected_edge_count":int(np.sum(undirected)//2)}

def _edge_removal_sensitivity(adjacency: np.ndarray) -> float:
    base=_laplacian_metrics(adjacency)["algebraic_connectivity_lambda2"]
    support=(adjacency>0)|(adjacency.T>0); changes=[]
    for i in range(len(adjacency)):
      for j in range(i+1,len(adjacency)):
        if support[i,j]:
          changed=adjacency.copy(); changed[i,j]=0.0; changed[j,i]=0.0
          changes.append(abs(_laplacian_metrics(changed)["algebraic_connectivity_lambda2"]-base))
    return float(max(changes)) if changes else 0.0

def _pearson(x:list[float],y:list[float])->float|None:
    xa,ya=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if len(xa)<3 or np.std(xa)<1e-12 or np.std(ya)<1e-12: return None
    return float(np.corrcoef(xa,ya)[0,1])

def run_spectral_sensitivity(phase42_result:dict[str,Any])->dict[str,Any]:
    """Reconstruct Phase 4.2 paired graphs and quantify spectral perturbations."""
    if phase42_result.get("experiment")!="srui_phase_4_2_matched_control_group_a_v1":
      raise ValueError("input must be a Phase 4.2 matched Control vs Group A result")
    cfg=phase42_result["config"]; families=tuple(cfg["graph_families"]); rows=phase42_result["scenarios"]
    if not rows: raise ValueError("Phase 4.2 result contains no scenario rows")
    records=[]
    for row in rows:
      family=row["family"]; fi=families.index(family)
      graph_seed=int(int(row["seed"])*10007+fi*7919+int(cfg["experiment_seed"]))
      baseline=_make_graph(np.random.default_rng(graph_seed),int(cfg["n_nodes"]),family,float(cfg["random_edge_probability"]))
      intervention=apply_redundant_dependency_intervention(
        baseline,RedundantDependencyConfig(additions=int(cfg["redundancy_additions"]),seed=graph_seed+3))["adjacency"]
      before,after=_laplacian_metrics(baseline),_laplacian_metrics(intervention)
      delta={f"delta_{k}":float(after[k]-before[k]) for k in before}
      records.append({"seed":int(row["seed"]),"family":family,"load":float(row["load"]),
        "spectral_before":before,"spectral_after":after,"spectral_delta":delta,
        "baseline_max_single_edge_lambda2_sensitivity":_edge_removal_sensitivity(baseline),
        "outcome_delta":{
          "failed_node_fraction":float(row["group_a"]["failed_node_fraction"]-row["control"]["failed_node_fraction"]),
          "unavailable_service_fraction_time":float(row["group_a"]["unavailable_service_fraction_time"]-row["control"]["unavailable_service_fraction_time"]),
          "cascade":int(bool(row["group_a"]["cascade"]))-int(bool(row["control"]["cascade"])),
          "stabilization_steps":int(row["group_a"]["stabilization_steps"])-int(row["control"]["stabilization_steps"])}})
    pairs=[("delta_algebraic_connectivity_lambda2","failed_node_fraction"),
      ("delta_directed_adjacency_spectral_radius","failed_node_fraction"),
      ("delta_principal_eigenvector_ipr","failed_node_fraction"),
      ("delta_algebraic_connectivity_lambda2","unavailable_service_fraction_time"),
      ("delta_directed_adjacency_spectral_radius","unavailable_service_fraction_time"),
      ("delta_principal_eigenvector_ipr","unavailable_service_fraction_time")]
    associations={f"{s}__vs__{o}":_pearson([r["spectral_delta"][s] for r in records],[r["outcome_delta"][o] for r in records]) for s,o in pairs}
    family_load=[]
    for family in families:
      for load in cfg["load_levels"]:
        subset=[r for r in records if r["family"]==family and np.isclose(r["load"],float(load))]
        if subset:
          family_load.append({"family":family,"load":float(load),"scenario_count":len(subset),
            "mean_delta_lambda2":float(np.mean([r["spectral_delta"]["delta_algebraic_connectivity_lambda2"] for r in subset])),
            "mean_delta_directed_spectral_radius":float(np.mean([r["spectral_delta"]["delta_directed_adjacency_spectral_radius"] for r in subset])),
            "mean_delta_failed_node_fraction":float(np.mean([r["outcome_delta"]["failed_node_fraction"] for r in subset])),
            "mean_delta_unavailable_fraction":float(np.mean([r["outcome_delta"]["unavailable_service_fraction_time"] for r in subset]))})
    payload={"phase42_sha256":phase42_result.get("sha256"),"records":records,"associations":associations,"family_load":family_load}
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return {"experiment":"srui_phase_4_3_spectral_sensitivity_v1",
      "research_status":"synthetic_descriptive_analysis_not_production_validation",
      "input_phase42_sha256":phase42_result.get("sha256"),"scenario_count":len(records),
      "operator_definitions":{
        "directed_operator":"Eigenvalue spectral radius of original weighted caller-row/callee-column adjacency.",
        "laplacian_operator":"Combinatorial Laplacian of binary symmetrized support: A>0 or A.T>0.",
        "algebraic_connectivity":"Second-smallest eigenvalue of symmetrized combinatorial Laplacian.",
        "eigenvector_localization":"Inverse participation ratio sum(v_i^4) of principal symmetrized-adjacency eigenvector.",
        "edge_sensitivity":"Maximum absolute lambda2 change after deleting one existing undirected edge pair."},
      "associations":associations,"family_load_results":family_load,"scenarios":records,"sha256":digest,
      "limitations":["Topologies are reconstructed deterministically from Phase 4.2 configuration; input hash is retained.",
        "Symmetrization discards edge direction for Laplacian descriptors; directed adjacency spectral radius is separate.",
        "Pearson associations are descriptive, unadjusted and not causal; load and topology can confound them.",
        "Single-edge sensitivity is a local perturbation diagnostic, not a model of a real routing intervention.",
        "All results are synthetic and inherit Phase 4.2 simulator limitations; no production validation is established."]}
