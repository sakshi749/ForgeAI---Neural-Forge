"""Bounded, auditable critic/optimizer over an already-generated evaluation suite.

No evaluation cases are fabricated. Candidate agents are run on the SAME saved
cases, and improvements are only accepted after actual re-evaluation.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from app.evaluation.workflow import EvaluationWorkflow
from app.runner.runtime import AgentRuntime
from app.schemas.phase5 import EvaluationScorecardArtifact, EvaluationCasesArtifact
from app.storage import ArtifactStore

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")


def classify_failure(item, case, execution=None):
    """Transparent heuristic classification; not a proven causal diagnosis."""
    reason = (item.failure_reason or "").lower()
    response = getattr(execution, "response", None)
    if response is not None:
        if getattr(response, "refused", False) and not case.refusal_expected:
            return "wrong_refusal"
        if not getattr(response, "refused", False) and case.refusal_expected:
            return "hallucination"
    if any(word in reason for word in ("retriev", "missing evidence", "not retrieved")):
        return "retrieval_miss"
    if any(word in reason for word in ("citation", "unsupported", "ground", "invent")):
        return "hallucination"
    return "prompt_defect"


def propose_change(blueprint, category):
    """One small change per iteration, with a recorded before/after."""
    if category == "retrieval_miss":
        cfg = blueprint.retrieval_configuration
        before = cfg.top_k
        cfg.top_k = min(12, before + 2)
        return {"field": "retrieval_configuration.top_k", "before": before,
                "after": cfg.top_k, "reason": "Broaden retrieval for missed evidence."}
    before = blueprint.system_prompt
    instructions = {
        "wrong_refusal": "If supplied passages directly answer an in-scope question, answer with verified citations rather than refusing.",
        "hallucination": "Do not assert a fact without source support; abstain when evidence is absent and never invent citations.",
        "prompt_defect": "Follow the output contract and distinguish clarification requests from unsupported questions."
    }
    addition = instructions[category]
    if addition not in before:
        blueprint.system_prompt = before.rstrip() + "\n" + addition
    return {"field": "system_prompt", "before": before,
            "after": blueprint.system_prompt, "reason": addition}


def run_optimizer(agent_dir: Path, eval_dir: Path, output_dir: Path, max_iterations=3):
    if not 0 <= max_iterations <= 3:
        raise ValueError("max_iterations must be between 0 and 3")
    agent_dir, eval_dir, output_dir = map(Path, (agent_dir, eval_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    cases = ArtifactStore(eval_dir).load_json("generated_evals.json", EvaluationCasesArtifact)
    initial = ArtifactStore(eval_dir).load_json("scorecard.json", EvaluationScorecardArtifact)
    if not cases.cases or initial.summary.total_cases != len(cases.cases):
        raise ValueError("A matching, nonempty executed evaluation suite is required")
    # Never present an incomplete test suite as meeting the assignment requirement.
    valid_coverage = len(cases.cases) >= 20
    if initial.summary.not_executed_count or initial.summary.evaluation_error_count:
        baseline_caveat = "Baseline contains unexecuted/evaluation-error cases."
    else:
        baseline_caveat = ""
    shutil.copytree(agent_dir, output_dir / "baseline_agent")
    shutil.copytree(eval_dir, output_dir / "baseline_evaluation")
    best_dir = output_dir / "baseline_agent"
    best_score = initial
    log = []
    from app.schemas.phase5 import EvaluationExecutionsArtifact
    execution_by_id = {}
    execution_path = eval_dir / "agent_responses.json"
    if execution_path.exists():
        execution_by_id = {x.case_id: x for x in ArtifactStore(eval_dir).load_json("agent_responses.json", EvaluationExecutionsArtifact).executions}
    case_by_id = {x.case_id: x for x in cases.cases}
    for iteration in range(1, max_iterations + 1):
        failures = [x for x in best_score.cases if x.passed is False]
        if not failures:
            break
        classified = [{"case_id": item.case_id,
                       "category": classify_failure(item, case_by_id[item.case_id], execution_by_id.get(item.case_id)),
                       "reason": item.failure_reason} for item in failures if item.case_id in case_by_id]
        if not classified:
            break
        # Choose one category; keep edits minimal and reversible.
        category = max(CATEGORIES, key=lambda cat: sum(x["category"] == cat for x in classified))
        candidate_dir = output_dir / f"iteration_{iteration:02d}_agent"
        shutil.copytree(best_dir, candidate_dir)
        definition = candidate_dir / "agent_definition.yaml"
        from app.schemas.blueprint import AgentBlueprint
        blueprint = AgentBlueprint.model_validate(yaml.safe_load(definition.read_text(encoding="utf-8")))
        change = propose_change(blueprint, category)
        blueprint.version += 1
        definition.write_text(yaml.safe_dump(blueprint.model_dump(mode="json"), sort_keys=False, allow_unicode=True), encoding="utf-8")
        eval_candidate = output_dir / f"iteration_{iteration:02d}_evaluation"
        eval_candidate.mkdir()
        # The original evals are copied; no regenerated tests or modified expected facts.
        shutil.copy2(eval_dir / "generated_evals.json", eval_candidate / "generated_evals.json")
        if (eval_dir / "eval_validation.json").exists():
            shutil.copy2(eval_dir / "eval_validation.json", eval_candidate / "eval_validation.json")
        entry = {"iteration": iteration, "failures": classified, "target_category": category,
                 "change": change, "score_before": best_score.summary.model_dump(mode="json"),
                 "score_after": None, "accepted": False, "error": None}
        try:
            runtime = AgentRuntime.load(candidate_dir)
            result = EvaluationWorkflow(runtime, minimum_cases=20).run_generated(eval_candidate)
            after = result.scorecard
            entry["score_after"] = after.summary.model_dump(mode="json")
            before_rate = best_score.summary.pass_rate or 0.0
            after_rate = after.summary.pass_rate or 0.0
            # Do not accept changes with regressions or evaluation errors.
            accept = (after_rate > before_rate and
                      after.summary.evaluation_error_count <= best_score.summary.evaluation_error_count and
                      after.summary.not_executed_count == 0)
            entry["accepted"] = accept
            if accept:
                best_dir, best_score = candidate_dir, after
                from app.schemas.phase5 import EvaluationExecutionsArtifact
                execution_by_id = {x.case_id: x for x in ArtifactStore(eval_candidate).load_json("agent_responses.json", EvaluationExecutionsArtifact).executions}
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        log.append(entry)
        (output_dir / "iteration_logs.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        if entry["error"]:
            break
    result = {"baseline_cases": len(cases.cases), "minimum_20_cases_met": valid_coverage,
              "baseline_caveat": baseline_caveat, "baseline_score": initial.summary.model_dump(mode="json"),
              "final_score": best_score.summary.model_dump(mode="json"),
              "best_agent_directory": str(best_dir), "iterations": log,
              "remaining_failures": [{"case_id": x.case_id, "reason": x.failure_reason} for x in best_score.cases if x.passed is not True],
              "limitations": ["Failure categories are heuristic diagnoses, not confirmed root causes.",
                              "Optimization reuses the same generated evaluation set; independent holdout testing is recommended."]}
    (output_dir / "trustgate_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="NeuralForge bounded targeted optimizer")
    parser.add_argument("--agent-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    result = run_optimizer(args.agent_dir, args.evaluation_dir, args.output_dir, args.iterations)
    print(json.dumps({"final_score": result["final_score"], "iterations": len(result["iterations"]), "report": str(args.output_dir / 'trustgate_report.json')}, indent=2))

if __name__ == "__main__":
    main()
