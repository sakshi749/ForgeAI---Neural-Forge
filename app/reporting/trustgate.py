"""Honest, source-derived TrustGate report for an agent/evaluation artifact pair."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def create_report(agent_dir: Path, eval_dir: Path, output_dir: Path):
    agent_dir, eval_dir, output_dir = map(Path, (agent_dir, eval_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    requirements = read_json(agent_dir / "requirements.json")
    groundability = read_json(agent_dir / "groundability_matrix.json")
    validation = read_json(eval_dir / "eval_validation.json")
    scorecard = read_json(eval_dir / "scorecard.json")
    cases = read_json(eval_dir / "generated_evals.json")
    summary = (scorecard or {}).get("summary", {})
    generated = len((cases or {}).get("cases", []))
    coverage = bool(validation and validation.get("complete") and generated >= 20)
    executed = bool(scorecard and summary.get("total_cases") == generated and
                    summary.get("not_executed_count", 0) == 0 and
                    summary.get("evaluation_error_count", 0) == 0)
    pass_rate = summary.get("pass_rate")
    unresolved = [dict(case_id=x.get("case_id"), category=x.get("category"),
                       reason=x.get("failure_reason"), status=x.get("status"))
                  for x in (scorecard or {}).get("cases", []) if x.get("status") != "passed"]
    assessments = (groundability or {}).get("assessments", [])
    unsupported = [x for x in assessments if x.get("support_status") != "SUPPORTED"]
    if not coverage or not executed or pass_rate is None:
        readiness = "UNVERIFIED"
    elif unsupported or unresolved or pass_rate < 0.8:
        readiness = "CONDITIONAL" if pass_rate >= 0.8 else "NOT_READY"
    else:
        readiness = "READY_FOR_REVIEW"
    report = {"product": "NeuralForge powered by ForgeAI", "readiness": readiness,
              "readiness_is_not_certification": True,
              "agent_directory": str(agent_dir), "evaluation_directory": str(eval_dir),
              "requirements_present": requirements is not None,
              "groundability_present": groundability is not None,
              "generated_valid_cases": generated,
              "required_minimum_cases": 20, "coverage_complete": coverage,
              "execution_complete_without_errors": executed,
              "scorecard_summary": summary,
              "unsupported_or_uncertain_capabilities": unsupported,
              "remaining_failures": unresolved,
              "limitations": ["Evaluation cases are generated from source documents; they are not an independent guarantee of agent reliability.",
                              "A model-based judge can make mistakes; inspect individual evidence and judge rationales.",
                              "Missing or incomplete artifacts are reported as unverified rather than passed."],
              "optimization_log_present": (eval_dir / "iteration_logs.json").is_file()}
    (output_dir / "agent_passport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# NeuralForge — TrustGate Agent Passport", "", f"**Readiness:** {readiness}",
             "", "This is an internal evidence report, not an external certification.", "",
             f"**Valid cases:** {generated} (minimum: 20)",
             f"**Evaluation coverage complete:** {coverage}",
             f"**Execution complete without errors:** {executed}",
             f"**Pass rate:** {pass_rate if pass_rate is not None else 'Not available'}", "",
             "## Remaining failures", ""]
    lines += [f"- {x['case_id']}: {x['reason']} ({x['status']})" for x in unresolved] or ["No recorded non-passes; check coverage before interpreting this as success."]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in report["limitations"]]
    (output_dir / "agent_passport.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Export an honest NeuralForge Agent Passport")
    parser.add_argument("--agent-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = create_report(args.agent_dir, args.evaluation_dir, args.output_dir)
    print(f"Readiness: {result['readiness']} | valid cases: {result['generated_valid_cases']}")

if __name__ == '__main__':
    main()
