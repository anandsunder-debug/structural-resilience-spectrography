"""Run Phase 4.3 against a Phase 4.2 JSON result."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from srs.spectral_sensitivity import run_spectral_sensitivity

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,help="Phase 4.2 result JSON")
    parser.add_argument("--output",default="phase-4-3-spectral-sensitivity.json")
    args=parser.parse_args()
    result=run_spectral_sensitivity(json.loads(Path(args.input).read_text(encoding="utf-8")))
    target=Path(args.output); target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"experiment":result["experiment"],"research_status":result["research_status"],
      "scenario_count":result["scenario_count"],"input_phase42_sha256":result["input_phase42_sha256"],
      "sha256":result["sha256"],"associations":result["associations"],"output":str(target)},indent=2,sort_keys=True))
if __name__=="__main__": main()
