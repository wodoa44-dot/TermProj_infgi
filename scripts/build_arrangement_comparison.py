"""Build an offline arrangement report only from completed paired experiments.

This reporting step never runs either optimizer, the oracle, or a neural model.
Frozen input identity, actual method outputs and common oracle assessments are
required. Report metadata is deliberately strict; an unfinished experiment must
not produce a convincing-looking placeholder result page.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re

from build_model_analysis import PAGE as MODEL_PAGE

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/arrangement_improvement"
METHODS = ("baseline", "candidate")
SEEDS = (2039, 2040, 2041)
# This report describes the December 6 pre-access-repair experiment. Keep its
# measured candidate source distinct from the application's newer optimizer.
RECORDED_CANDIDATE = ROOT / "dist/optimizer-before-access.js"


def digest(path, canonical=False):
    value = Path(path).read_bytes()
    return hashlib.sha256(value.replace(b"\r\n", b"\n") if canonical else value).hexdigest()


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Completed actual evidence is required before building: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def inside_root(path, base=ROOT):
    path = Path(str(path).replace("\\", "/"))
    path = path.resolve() if path.is_absolute() else (base / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Evidence must stay inside this authorized repository.")
    return path


def require_binding(report, key, expected, description):
    if report.get(key) != expected:
        raise ValueError(f"{description} does not bind the exact {key}.")


def verify_source_map(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Nonempty recorded source bindings are required.")
    for filename, expected in value.items():
        path = inside_root(filename)
        if not path.is_file() or digest(path, canonical=True) != expected:
            raise ValueError(f"Recorded canonical-LF source changed: {filename}")


def run_key(record):
    return record["caseId"], record["seed"], record["method"]


def indexed_runs(report, expected, label):
    rows = report.get("runs", [])
    result = {run_key(row): row for row in rows}
    if len(result) != len(rows) or set(result) != expected:
        raise ValueError(f"{label} must cover every planned unique case/seed/method, including failures.")
    return result


def rebuild_argument(path):
    value = inside_root(path).relative_to(ROOT).as_posix()
    return value if re.fullmatch(r"[A-Za-z0-9_./-]+", value) else "'" + value.replace("'", "''") + "'"


def verify_oracle_metadata(oracle, partition, hashes, arms):
    """Require the source-bound oracle schema; adapt only to its final actual keys."""
    if oracle.get("partition") != partition:
        raise ValueError("The common oracle partition differs from the method outputs.")
    require_binding(oracle, "casesSha256", hashes["cases"], "Common oracle")
    require_binding(oracle, "protocolSha256", hashes["protocol"], "Common oracle")
    require_binding(oracle, "comparisonSha256", hashes["comparison"], "Common oracle")
    if oracle.get("rawReportsSha256") != {method: hashes[method] for method in METHODS}:
        raise ValueError("The oracle must bind both exact raw method reports.")
    verify_source_map(oracle.get("sourceSha256"))


def verify_summary_metadata(summary, partition, hashes):
    """A final summary must bind the exact oracle and method files it summarizes."""
    if summary.get("partition") != partition:
        raise ValueError("The paired summary partition is incorrect.")
    bindings = summary.get("bindings", {})
    expected = {key + "Sha256": hashes[key] for key in ["cases", "protocol", "comparison", "oracle"]}
    if any(bindings.get(key) != value for key, value in expected.items()):
        raise ValueError("The completed summary must bind its exact inputs and common assessments.")
    require_binding(bindings, "summarizerSha256", digest(ROOT / "scripts/summarize_arrangements.py", canonical=True), "Paired summary")
    if not isinstance(summary.get("aggregate"), dict) or not isinstance(summary.get("promotion"), dict):
        raise ValueError("A completed paired aggregate and declared outcome are required.")
    if summary["promotion"]["eligible"] != all(summary["promotion"]["conditions"].values()):
        raise ValueError("The declared promotion outcome contradicts its recorded conditions.")


def verify_application_decision(decision, policy, policy_hash, summary, hashes, partition):
    if decision.get("partition") != partition:
        raise ValueError("The application decision partition is incorrect.")
    for key, value in [("policySha256", policy_hash), ("summarySha256", hashes["summary"]), ("comparisonSha256", hashes["comparison"]),
                       ("decisionScriptSha256", digest(ROOT / "scripts/decide_arrangement.py", canonical=True))]:
        require_binding(decision, key, value, "Separate application decision")
    if decision.get("originalBenchmarkGate") != summary["promotion"]:
        raise ValueError("The adaptive application decision must preserve the exact original gate outcome.")
    before, after = (summary["aggregate"][method] for method in METHODS)
    gain = after["meanMinimumDoorApproachCoverage"] - before["meanMinimumDoorApproachCoverage"]
    expected = {key: value for key, value in summary["promotion"]["conditions"].items() if key != "matchedDoorPairMeanDetourRelativeImprovementAtLeast"}
    expected.update({"matchedDoorDetourNonIncreasing": after["matchedDoorMeanDetour"] is not None and before["matchedDoorMeanDetour"] is not None and after["matchedDoorMeanDetour"] <= before["matchedDoorMeanDetour"] + 1e-12,
                     "doorApproachCoverageGain": gain >= policy["minimumDoorApproachCoverageGain"],
                     "defaultFeasibleCompletionNonLower": after["firstReturnedFeasibleCompletion"] >= before["firstReturnedFeasibleCompletion"] - 1e-12,
                     "noFixedDoorPairsLost": summary["delta"]["doorPairsLost"] == 0})
    if decision.get("conditions") != expected or decision.get("eligible") != all(expected.values()):
        raise ValueError("The separate application outcome contradicts its unchanged guards or additional declared conditions.")
    if abs(decision["observedDoorApproachCoverageGain"] - gain) > 1e-12:
        raise ValueError("The application decision changed the actual access-coverage gain.")


def load_partition(directory, partition, cases, baseline, common_hashes):
    comparison_path = directory / "comparison.json"
    comparison = read_json(comparison_path)
    paths = {"comparison": comparison_path, "oracle": directory / "oracle.json", "summary": directory / "summary.json"}
    arms = {}
    for method in METHODS:
        metadata = comparison["methodResults"][method]
        paths[method] = inside_root(metadata["path"])
        if digest(paths[method]) != metadata["sha256"]:
            raise ValueError("The comparison manifest does not match an actual method report.")
        arms[method] = read_json(paths[method])
    hashes = {**common_hashes, **{name: digest(path) for name, path in paths.items()}}
    expected_by_method = {method: {(case["id"], seed, method) for case in cases for seed in SEEDS} for method in METHODS}
    raw = {}
    for method, arm in arms.items():
        if arm.get("partition") != partition or arm.get("method") != method:
            raise ValueError("The raw method partition or method name is inconsistent.")
        require_binding(arm, "casesSha256", hashes["cases"], method)
        require_binding(arm, "protocolSha256", hashes["protocol"], method)
        require_binding(arm, "baselineSourceSha256", digest(inside_root(baseline["baselineSource"])), method)
        require_binding(arm, "candidateSourceSha256", digest(RECORDED_CANDIDATE), method)
        require_binding(arm, "clippingRuntimeSha256", digest(ROOT / "dist/vendor/polygon-clipping.umd.min.js"), method)
        verify_source_map(arm.get("sourceSha256"))
        raw.update(indexed_runs(arm, expected_by_method[method], method))
    for case in cases:
        for seed in SEEDS:
            before, after = (raw[(case["id"], seed, method)] for method in METHODS)
            if not before.get("inputSha256") or before["inputSha256"] != after.get("inputSha256") or before.get("caseSha256") != after.get("caseSha256"):
                raise ValueError("A before/after pair does not identify the exact same input and case.")
            if before.get("options") != after.get("options"):
                raise ValueError("The paired seed/options differ; shared restart limits do not imply equal work.")
    oracle = read_json(paths["oracle"])
    verify_oracle_metadata(oracle, partition, hashes, arms)
    assessed = indexed_runs(oracle, set().union(*expected_by_method.values()), "Common oracle")
    for key, row in assessed.items():
        alternatives = (raw[key].get("result") or {}).get("alternatives", [])
        if len(row.get("alternatives", [])) != len(alternatives):
            raise ValueError("The common oracle has not assessed every returned alternative.")
        case = next(case for case in cases if case["id"] == key[0])
        for original, checked in zip(alternatives, row["alternatives"]):
            if checked.get("placed") != len(original.get("items", [])) or checked.get("requested") != len(case["furniture"]):
                raise ValueError("The independent assessment changed the original request denominator.")
        selected = row.get("representativeIndex")
        if selected is not None and (not isinstance(selected, int) or not 0 <= selected < len(alternatives)):
            raise ValueError("The recorded comparison representative index is invalid.")
    summary = read_json(paths["summary"])
    verify_summary_metadata(summary, partition, hashes)
    pairs = summary.get("pairs", [])
    expected_pairs = {(case["id"], seed) for case in cases for seed in SEEDS}
    if len(pairs) != len(expected_pairs) or {(pair["caseId"], pair["seed"]) for pair in pairs} != expected_pairs:
        raise ValueError("The summary must retain every planned pair without dropping failures.")
    for pair in pairs:
        for method in METHODS:
            if pair[method] != assessed[(pair["caseId"], pair["seed"], method)]:
                raise ValueError("The summary changed a common-oracle run or chose different alternatives.")
    execution = {key: comparison.get(key) for key in ["timing", "timeout", "workScope", "baselineInstrumentationEquivalence", "options", "environment", "selection", "sourceSha256", "startedAtUtc", "finishedAtUtc"]}
    return {"raw": raw, "oracle": assessed, "summary": summary, "hashes": hashes, "execution": execution}


def slim_alternative(alternative, assessment):
    return {"objective": alternative.get("objective"), "score": alternative.get("score"),
            "items": alternative.get("items", []), "unplaced": alternative.get("unplaced", []),
            "components": alternative.get("components", {}), "assessment": assessment,
            "internalGridStepM": alternative.get("navigation", {}).get("gridStepM")}


def build_payload(directory, development, holdout, selection_path=None):
    files = {name: directory / (name + ".json") for name in ["baseline", "cases", "protocol", "decision_policy"]}
    data = {name: read_json(path) for name, path in files.items()}
    baseline, cases_doc, protocol, policy = (data[name] for name in files)
    selection = read_json(selection_path or directory / "selection.json")
    for path_key, hash_key in [("baselineSource", "baselineSourceSha256"), ("baselineHtml", "baselineHtmlSha256"), ("planManifest", "planManifestSha256")]:
        if digest(inside_root(baseline[path_key])) != baseline[hash_key]:
            raise ValueError("The frozen before implementation, HTML or neural-plan manifest changed.")
    if tuple(protocol.get("seeds", [])) != SEEDS:
        raise ValueError("The actual protocol must record the three predeclared seeds.")
    require_binding(protocol, "casesSha256", digest(files["cases"]), "Frozen protocol")
    if cases_doc.get("sourcePlanManifestSha256") != baseline["planManifestSha256"]:
        raise ValueError("Task cases must preserve the frozen neural-plan manifest.")
    verify_source_map(protocol.get("sourceSha256"))
    cases = cases_doc["cases"]
    if len(cases) != 18 or len({case["id"] for case in cases}) != 18:
        raise ValueError("The complete unique 18-case task manifest is required.")
    partitions = {name: [case for case in cases if case["partition"] == name] for name in ["development", "holdout"]}
    if len(partitions["development"]) != 8 or len(partitions["holdout"]) != 10:
        raise ValueError("Expected eight development and ten task-holdout cases.")
    common_hashes = {name: digest(path) for name, path in files.items()}
    result, evidence = {}, {}
    for partition, folder in [("development", development), ("holdout", holdout)]:
        loaded = load_partition(folder, partition, partitions[partition], baseline, common_hashes)
        application_path = folder / "application_decision.json"
        application = read_json(application_path)
        verify_application_decision(application, policy, common_hashes["decision_policy"], loaded["summary"], loaded["hashes"], partition)
        loaded["hashes"]["applicationDecision"] = digest(application_path)
        evidence[partition] = {"hashes": loaded["hashes"], "summary": loaded["summary"], "execution": loaded["execution"], "applicationDecision": application}
        for case in partitions[partition]:
            result[case["id"]] = {}
            for seed in SEEDS:
                result[case["id"]][str(seed)] = {}
                for method in METHODS:
                    key = (case["id"], seed, method)
                    raw, assessed = loaded["raw"][key], loaded["oracle"][key]
                    alternatives = (raw.get("result") or {}).get("alternatives", [])
                    result[case["id"]][str(seed)][method] = {"status": raw.get("status"), "timedOut": raw.get("timedOut"),
                        "error": raw.get("error"), "runtimeMs": raw.get("runtimeMs"), "work": raw.get("work"),
                        "inputSha256": raw["inputSha256"], "representativeIndex": assessed.get("representativeIndex"),
                        "distinctFeasibleAlternatives": assessed.get("distinctFeasibleAlternatives"),
                        "firstReturned": assessed.get("firstReturned"), "representative": assessed.get("representative"),
                        "explanation": (raw.get("result") or {}).get("explanation"),
                        "alternatives": [slim_alternative(a, b) for a, b in zip(alternatives, assessed["alternatives"])]}
    require_binding(selection, "developmentSummarySha256", evidence["development"]["hashes"]["summary"], "Captured development selection")
    require_binding(selection, "developmentComparisonSha256", evidence["development"]["hashes"]["comparison"], "Captured development selection")
    require_binding(selection, "developmentApplicationDecisionSha256", evidence["development"]["hashes"]["applicationDecision"], "Captured development selection")
    require_binding(selection, "decisionPolicySha256", common_hashes["decision_policy"], "Captured development selection")
    require_binding(selection, "protocolSha256", common_hashes["protocol"], "Captured development selection")
    require_binding(selection, "casesSha256", common_hashes["cases"], "Captured development selection")
    require_binding(selection, "selectedCandidateSha256", digest(RECORDED_CANDIDATE), "Captured development selection")
    require_binding(selection, "baselineSourceSha256", digest(inside_root(baseline["baselineSource"])), "Captured development selection")
    verify_source_map(selection.get("sourceSha256"))
    if selection.get("schemaVersion") != 1 or selection.get("partition") != "development" or not selection.get("rationale"):
        raise ValueError("A real frozen development decision and rationale are required.")
    for partition in ["development", "holdout"]:
        execution = evidence[partition]["execution"]
        if execution["sourceSha256"] != selection["sourceSha256"] or execution["options"] != selection.get("options"):
            raise ValueError("Development selection, final inputs and executable sources/options must remain identical.")
    decision = datetime.fromisoformat(selection["frozenAtUtc"].replace("Z", "+00:00"))
    development_end = datetime.fromisoformat(evidence["development"]["execution"]["finishedAtUtc"].replace("Z", "+00:00"))
    holdout_start = datetime.fromisoformat(evidence["holdout"]["execution"]["startedAtUtc"].replace("Z", "+00:00"))
    if any(value.tzinfo is None for value in [decision, development_end, holdout_start]) or not development_end <= decision <= holdout_start:
        raise ValueError("The candidate must be captured after measured development and before any final holdout execution.")
    policy_time = datetime.fromisoformat(policy["frozenAtUtc"].replace("Z", "+00:00"))
    if policy_time.tzinfo is None or not development_end <= policy_time <= decision <= holdout_start:
        raise ValueError("The adaptive application policy must be declared after development and before the captured selection and holdout.")
    for key, expected in [("developmentSummarySha256", evidence["development"]["hashes"]["summary"]),
                          ("candidateSourceSha256", selection["selectedCandidateSha256"]), ("baselineSourceSha256", selection["baselineSourceSha256"]),
                          ("protocolSha256", common_hashes["protocol"]), ("casesSha256", common_hashes["cases"])]:
        require_binding(policy, key, expected, "Frozen separate application policy")
    if inside_root(policy["developmentSummary"]) != (development / "summary.json").resolve():
        raise ValueError("The adaptive policy references another development measurement directory.")
    if policy.get("minimumDoorApproachCoverageGain") != .1 or not all(policy.get(key) is True for key in ["requireDoorDetourNonIncreasing", "requireDefaultFeasibleCompletionNonLower", "requireNoFixedDoorPairsLost"]):
        raise ValueError("The separately declared application conditions differ from this report's explanation.")
    if selection.get("eligibleUnderOriginalBenchmark") != evidence["development"]["summary"]["promotion"]["eligible"] or selection.get("eligibleUnderAdaptiveApplicationPolicy") != evidence["development"]["applicationDecision"]["eligible"]:
        raise ValueError("Captured development eligibility must preserve both separate outcomes.")
    if evidence["holdout"]["execution"].get("selection", {}).get("selectionSha256") != digest(selection_path or directory / "selection.json"):
        raise ValueError("The final holdout must bind the exact captured development selection.")
    display_cases = []
    for case in cases:
        reference = case["reference"]
        display_cases.append({key: case[key] for key in ["id", "partition", "kind", "plan", "calibration", "furniture"]} | {
            "reference": {"grid": reference["grid"], "doorTasks": len(reference["doorPairs"]), "servicePairs": sum(len(r["referenceIds"]) for r in reference["serviceRequests"]),
            "unavailableDoors": reference["unavailableDoors"], "excludedDoorPairs": reference["excludedDoorPairs"],
            "roomFallbackReferences": sum(ref.get("kind") == "room-access-fallback" for ref in reference["references"])}})
    exceptions = []
    for case in partitions["holdout"]:
        for seed in SEEDS:
            run = result[case["id"]][str(seed)]["candidate"]
            for index, alternative in enumerate(run["alternatives"]):
                assessed = alternative["assessment"]
                if not assessed.get("physicallyFeasible"):
                    exceptions.append({"caseId": case["id"], "seed": seed, "alternativeIndex": index, "placed": assessed["placed"],
                        "served": assessed["feasiblePlaced"], "doorReachability": assessed["doorReachability"], "internalGridStepM": alternative["internalGridStepM"],
                        "rawAlternatives": len(run["alternatives"]), "certifiedDistinct": run["distinctFeasibleAlternatives"]})
    return {"cases": display_cases, "seeds": SEEDS, "protocol": protocol, "baseline": baseline, "selection": selection, "runs": result,
            "decisionPolicy": policy, "applicationDecision": evidence["holdout"]["applicationDecision"], "localCertificationExceptions": exceptions,
            "evidence": evidence, "summary": evidence["holdout"]["summary"], "scope": "Actual same-input geometry/search experiment; no new neural inference. All displayed walking assessments come from the common external oracle."}


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Furniture Arrangement — Controlled Comparison</title><style>__STYLE__
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.layout-svg{width:100%;height:410px;background:#f5f8fa;border:1px solid #c8d6df;border-radius:8px}.controls{display:flex;gap:16px;flex-wrap:wrap;margin:18px 0}.controls label{min-width:180px;flex:1}.metrics td{white-space:normal}.gate{font-size:20px;font-weight:700}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin:12px 0}.key{border-left:15px solid;padding-left:5px}.layout-heading{display:flex;align-items:center;gap:8px}.diagram-note{font-size:13px;color:#526875}.request-table{margin-top:18px}@media(max-width:760px){.pair{grid-template-columns:1fr}.layout-svg{height:360px}} </style></head><body>
<header><div class="eyebrow">EF2039 / independent geometry and walking evaluation</div><h1>Arrange the same furniture, then check how people can move.</h1><p>Compare the previous and revised browser search using the exact same plan, scale, requests, locks, walking width and seed. Common external checks assess both outputs.</p><p class="notice gate" id="outcome"></p><p class="notice warning" id="policy-history"></p><p class="notice">This offline report displays completed recorded experiments. It does not run a neural model or either furniture search, and changing a selector never changes the aggregate result.</p><p><a href="RoomPlanner.html">Open current Room Planner</a> · <a href="RoomPlannerBeforeArrangement.html">Open frozen before version</a> · <a href="https://github.com/wodoa44-dot/TermProj_infgi">Source and reproduction</a></p></header>
<nav aria-label="Arrangement comparison stages"><button data-step="inputs" aria-current="step">1. Same inputs</button><button data-step="constraints">2. Hard constraints</button><button data-step="walking">3. Walking tasks</button><button data-step="overlay">4. Before &amp; after</button><button data-step="alternatives">5. Alternatives</button><button data-step="results">6. Actual results</button></nav>
<main><section class="step" id="inputs"><div class="panel"><h2>Start with identical requests and reviewed geometry.</h2><p>Eight development tasks and ten task holdouts use three fixed search seeds each. Seeds repeat the same task; they are not independent houses. Synthetic measured cases and tasks on real-image predictions are labeled separately.</p><div class="controls"><label>Recorded case<select id="case-picker"></select></label><label>Recorded search seed<select id="seed-picker"></select></label></div><p class="notice" id="case-source"></p><p id="input-counts"></p><div class="table-wrap request-table"><table><thead><tr><th>Original request</th><th>Size</th><th>Assigned room</th><th>Rotation</th><th>Locked</th></tr></thead><tbody id="requests"></tbody></table></div><p>Original request counts stay in every denominator. Missing furniture is not a successful empty room.</p><p class="question">Why would removing a difficult desk make walking look better without satisfying the user's request?</p></div></section>
<section class="step" id="constraints" hidden><div class="panel"><h2>Footprints and walking access are different checks.</h2><p>The independent GEOS oracle checks complete rotated footprints, room boundaries and holes, walls, marked door clearance, fixtures, furniture collisions, preserved dimensions, rotation permissions and locked poses. Missing regions stay explicit.</p><div class="pair"><div><h3>Previous search</h3><div id="baseline-checks"></div></div><div><h3>Revised search</h3><div id="candidate-checks"></div></div></div><p class="notice warning">A marked door region is not an inferred complete door swing. Unrecognized obstacles and an incorrect scale remain incorrect in both methods. Furniture may be reached from any usable side; front-facing service is not assumed.</p><p class="question">Can a desk avoid every wall but still block the path to another room?</p></div></section>
<section class="step" id="walking" hidden><div class="panel"><h2>Use the same external walking tasks.</h2><p>The common 0.10 m graph checks an entire walking square at each node and its complete swept footprint along each edge. Door-approach references are fixed in empty supplied geometry before either arrangement. A vanished task cannot become a zero-length success.</p><p id="walking-conditions"></p><p class="notice" id="grid-comparison"></p><div class="table-wrap"><table><thead><tr><th>Independent metric</th><th>Previous search</th><th>Revised search</th></tr></thead><tbody id="walking-metrics"></tbody></table></div><p class="notice warning">Door detour and furniture service distance average reached tasks only. Read them beside reachability, coverage and original request counts. A shorter survivor-only average can conceal lost access.</p><p>Internal heuristic scores guide each optimizer. Legacy connectivity, revised circulation quality and the independent oracle outcome are separate quantities. Undefined measurements stay “n/a”.</p></div></section>
<section class="step" id="overlay" hidden><div class="panel"><h2>Inspect an actual same-case, same-seed pair.</h2><p>The diagrams share the same coordinate frame. They show returned furniture and independently recovered path samples, rather than a new design generated for this report. The default inspection uses the common independent rule to select a comparison representative among each method's returned layouts. This is not necessarily the first layout shown by the app; first-returned outcomes are reported separately.</p><div class="legend"><span class="key" style="border-color:#dce9f1">Room</span><span class="key" style="border-color:#687c8e">Wall</span><span class="key" style="border-color:#e3b660">Door clearance</span><span class="key" style="border-color:#cb9b89">Fixture</span><span class="key" style="border-color:#83abc4">Furniture</span><span class="key" style="border-color:#168b76">Common oracle path</span></div><div class="pair"><figure><h3>Previous search</h3><svg id="baseline-svg" class="layout-svg" role="img" aria-label="Actual previous-search arrangement and common oracle paths"></svg><figcaption id="baseline-caption"></figcaption></figure><figure><h3>Revised search</h3><svg id="candidate-svg" class="layout-svg" role="img" aria-label="Actual revised-search arrangement and common oracle paths"></svg><figcaption id="candidate-caption"></figcaption></figure></div><p class="diagram-note">The current oracle may record only the first six reached paths per alternative. Green samples do not establish complete coverage. Full task counts and failures remain in the metric tables. Geometry is shown directly; this is not a photorealistic reconstruction.</p><p id="pair-runtime"></p></div></section>
<section class="step" id="alternatives" hidden><div class="panel"><h2>Inspect physically different alternatives and missing items.</h2><div id="certification-exceptions"></div><p>Selecting another stored alternative changes the case inspection only. Aggregate comparisons retain the recorded evaluation policy. Copy-ID swaps or rotations of square furniture do not make a physically new arrangement.</p><div class="controls"><label>Previous-search alternative<select id="baseline-alternative"></select></label><label>Revised-search alternative<select id="candidate-alternative"></select></label></div><div class="pair"><div id="baseline-alternatives"></div><div id="candidate-alternatives"></div></div><p>Identical movable copies are matched with Hungarian assignment for the declared displacement/rotation threshold. Locked objects stay fixed. Fewer than three found alternatives is a bounded-search outcome, not a proof of impossibility.</p></div></section>
<section class="step" id="results" hidden><div class="panel"><h2>Read actual paired results and the extra work.</h2><p>Both methods have the same declared restart upper bound. The revised search can examine several feasible placements before choosing one, so actual validation work and runtime can increase. Equal limits do not establish equal compute.</p><div id="aggregate-results"></div><details><summary>Every original case/seed pair</summary><div class="table-wrap"><table><thead><tr><th>Partition / case / seed</th><th>Before usable / requested (nominal)</th><th>After usable / requested (nominal)</th><th>Before task reach</th><th>After task reach</th><th>Before / after time</th><th>Timeouts</th></tr></thead><tbody id="all-pairs"></tbody></table></div></details><p class="notice warning">These are task-level geometry and finite-grid proxy outcomes. Assumed scales on predicted real-image plans are not surveyed dimensions. The study does not establish ergonomic comfort, continuous accessibility or globally optimal packing. No CNN or checkpoint changed.</p><details><summary>Frozen source, input, protocol and report bindings</summary><pre id="provenance"></pre></details><h3>Rebuild from the completed evidence</h3><pre id="rebuild-command"></pre><p>This builder does not perform inference or optimization. Opening this HTML needs no model, account, API key, package installation or external runtime file.</p></div></section></main>
<footer><p>Underlying CubiCasa data adaptations retain CC BY-NC-SA 4.0 attribution; model/source retains applicable CC BY-NC 4.0 terms. Synthetic arrangement tasks are identified as such.</p><details><summary>Attribution notices</summary><pre>__NOTICES__</pre></details><p>An educational application report, not an LLM-generated presentation.</p></footer>
<script>
"use strict";const DATA=__DATA__,NS="http://www.w3.org/2000/svg",id=x=>document.getElementById(x),write=(x,v)=>id(x).textContent=String(v),pct=x=>typeof x==="number"&&Number.isFinite(x)?(100*x).toFixed(1)+"%":"n/a",number=(x,unit="")=>typeof x==="number"&&Number.isFinite(x)?x.toFixed(2)+unit:"n/a";
let current=DATA.cases.find(c=>c.partition==="holdout")||DATA.cases[0],seed=String(DATA.seeds[0]),chosen={baseline:null,candidate:null};
function row(parent,values){const tr=document.createElement("tr");for(const value of values){const td=document.createElement(parent.tagName==="THEAD"?"th":"td");if(parent.tagName==="THEAD")td.scope="col";td.textContent=String(value);tr.append(td);}parent.append(tr);}function option(parent,value,label){const node=document.createElement("option");node.value=value;node.textContent=label;parent.append(node);}function paragraph(parent,text,kind=""){const p=document.createElement("p");p.textContent=text;if(kind)p.className=kind;parent.append(p);}
function stage(key){if(![...document.querySelectorAll(".step")].some(s=>s.id===key))key="inputs";document.querySelectorAll(".step").forEach(s=>s.hidden=s.id!==key);document.querySelectorAll("nav button").forEach(b=>{if(b.dataset.step===key)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current");});history.replaceState(null,"","#"+key);}document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>stage(b.dataset.step));stage(location.hash.slice(1));
const metrics=[["feasiblePlaced","Independently usable returned requests",x=>String(x??"n/a")],["feasibleCompletion","Primary physical request completion",pct],["placed","Nominal returned requests",x=>String(x??"n/a")],["completion","Nominal request completion",pct],["taskReachability","All eligible task reachability",pct],["doorReachability","Fixed door task reachability",pct],["serviceRequestCoverage","Original service-request coverage",pct],["minApproachCoverage","Minimum fixed door-approach coverage",pct],["meanDoorDetour","Reached-only mean door detour",x=>number(x,"×")],["meanServiceDistanceM","Reached-only service distance",x=>number(x," m")],["minRouteClearanceM","Sampled minimum route clearance",x=>number(x," m")]];
function run(method){return DATA.runs[current.id][seed][method];}function alternative(method){const r=run(method);return chosen[method]===null?null:r.alternatives[chosen[method]];}function assessment(method){return alternative(method)?.assessment||null;}
function svgNode(name,attrs={},text){const node=document.createElementNS(NS,name);for(const [k,v]of Object.entries(attrs))node.setAttribute(k,String(v));if(text!==undefined)node.textContent=String(text);return node;}function polygonPath(feature){return [feature.polygon,...(feature.holes||[])].map(ring=>"M"+ring.map(p=>p.join(",")).join("L")+"Z").join("");}function shape(svg,feature,fill,stroke,width=2){if(!feature.polygon?.length)return;svg.append(svgNode("path",{d:polygonPath(feature),fill,stroke,"stroke-width":width,"fill-rule":"evenodd","vector-effect":"non-scaling-stroke"}));}function corners(item,ppm){const a=(item.rotation||0)*Math.PI/180,c=Math.cos(a),s=Math.sin(a),w=item.widthM*ppm/2,d=item.depthM*ppm/2;return [[-w,-d],[w,-d],[w,d],[-w,d]].map(([x,y])=>[item.x+x*c-y*s,item.y+x*s+y*c]);}
function draw(method){const svg=id(method+"-svg"),plan=current.plan,a=alternative(method),m=a?.assessment;svg.replaceChildren();svg.setAttribute("viewBox","0 0 "+plan.imageSize.width+" "+plan.imageSize.height);for(const room of plan.rooms||[])shape(svg,room,"#e2edf4","#b5cbd9",1);for(const [group,fill,stroke]of [["walls","#687c8e","#394c5b"],["doors","#e3b660","#98732d"],["fixtures","#cb9b89","#8c6252"]])for(const feature of plan[group]||[])shape(svg,feature,fill,stroke);for(const item of a?.items||[]){shape(svg,{polygon:corners(item,current.calibration.pixelsPerMeter)},"#9abed2",item.locked?"#704ba0":"#3c6279",item.locked?3:1.5);const label=svgNode("text",{x:item.x,y:item.y,"text-anchor":"middle","font-size":Math.max(10,plan.imageSize.width/80),fill:"#16384e"},(item.locked?"L · ":"")+(item.label||item.id));svg.append(label);}for(const [index,points]of (m?.routeSamples||[]).entries()){const path=svgNode("polyline",{points:points.map(p=>p.join(",")).join(" "),fill:"none",stroke:"#168b76","stroke-width":2.5,"stroke-dasharray":"6 3","vector-effect":"non-scaling-stroke",role:"img","aria-label":"Common oracle recovered path sample "+(index+1)});path.append(svgNode("title",{},"Common oracle recovered path sample "+(index+1)));svg.append(path);}const r=run(method);write(method+"-caption",a?(r.representativeIndex===chosen[method]?"Recorded comparison representative. ":r.representativeIndex===null?"No qualifying representative; inspecting raw output. ":"Inspection only; aggregate uses the recorded representative. ")+"Actual returned alternative "+(chosen[method]+1)+"; "+(a.objective||"objective not recorded")+"; "+a.items.length+" / "+current.furniture.length+" requested items. Geometry "+(m.geometryValid?"passed":"failed")+"; independently usable "+(m.feasiblePlaced??"n/a")+"; fixed doors "+(m.allDoorTasksPreserved?"preserved":"not preserved")+"; task reach "+pct(m.taskReachability)+".":(r.timedOut?"Timed out; no successful arrangement assumed.":"No returned alternative; inspect recorded failure/explanation."));}
function checks(method){const box=id(method+"-checks"),m=assessment(method),r=run(method);box.replaceChildren();if(!m){paragraph(box,r.timedOut?"Timed out; no geometry or walking pass claimed.":"No assessed alternative was returned.","notice warning");return;}paragraph(box,"Independent footprints: "+(m.geometryValid?"passed in supplied geometry":"failed"),m.geometryValid?"notice":"notice warning");for(const error of m.geometryErrors||[])paragraph(box,error);paragraph(box,"All original door tasks: "+(m.allDoorTasksPreserved?"preserved":"not preserved")+". Independently usable returned items: "+(m.feasiblePlaced??"n/a")+" / "+m.requested+".");paragraph(box,"Displayed-route clearance errors: "+(m.displayedRouteErrors||[]).length);paragraph(box,"Task reachability: "+pct(m.taskReachability)+". Request coverage: "+pct(m.serviceRequestCoverage)+".");if(!current.plan.walls?.length)paragraph(box,"No wall regions were supplied; missing walls are not checked.");if(!current.plan.doors?.length)paragraph(box,"No door regions supplied. No physical door-clearance pass or door-route result is claimed.");}
function alternatives(method){const box=id(method+"-alternatives"),r=run(method),a=alternative(method);box.replaceChildren();paragraph(box,"Returned alternatives: "+r.alternatives.length+"; independently qualifying distinct count: "+(r.distinctFeasibleAlternatives??"n/a")+". Check walking task coverage separately.");paragraph(box,r.explanation||"No optimizer explanation recorded.");if(!a)return;paragraph(box,"Internal heuristic score: "+number(a.score," / 100")+". This score is not compared as an independent before/after gain.");const returned=new Set(a.items.map(item=>item.id));for(const request of current.furniture.filter(item=>!returned.has(item.id))){const detail=a.unplaced.find(item=>item.id===request.id);paragraph(box,(request.label||request.id)+": "+(detail?.reason||"Not returned; no optimizer reason was recorded."),"notice warning");}const served=new Set((a.assessment.serviceTasks||[]).filter(task=>task.reached).map(task=>task.itemId));for(const request of current.furniture.filter(item=>returned.has(item.id)&&!served.has(item.id)))paragraph(box,(request.label||request.id)+": returned, but no access was certified from its fixed eligible references.","notice warning");if(returned.size===current.furniture.length)paragraph(box,"All original requests were returned; this does not guarantee that every item has independent service access.");}
function refreshSelected(){for(const method of ["baseline","candidate"]){draw(method);checks(method);alternatives(method);}id("walking-metrics").replaceChildren();for(const [key,label,format]of metrics)row(id("walking-metrics"),[label,format(assessment("baseline")?.[key]),format(assessment("candidate")?.[key])]);const maps=["baseline","candidate"].map(method=>Object.fromEntries((assessment(method)?.doorTasks||[]).map(task=>[task.id,task]))),shared=Object.keys(maps[0]).filter(key=>key in maps[1]),matched=shared.filter(key=>maps[0][key].reached&&maps[1][key].reached);row(id("walking-metrics"),["Matched Door-pair IDs reached by both",matched.length,matched.length]);row(id("walking-metrics"),["Mean detour on those exact matched IDs",...maps.map(map=>number(matched.length?matched.reduce((sum,key)=>sum+map[key].stretch,0)/matched.length:null,"×"))]);write("grid-comparison","Common independent graph: "+number(current.reference.grid.stepM," m")+". App grids for these selected alternatives: before "+number(alternative("baseline")?.internalGridStepM," m")+", after "+number(alternative("candidate")?.internalGridStepM," m")+". Independently defined finite-grid/ANY-SIDE access tolerances can disagree; all three app alternatives are not automatically certified.");const before=run("baseline"),after=run("candidate");write("pair-runtime","Actual runtime: before "+number(before.runtimeMs," ms")+", after "+number(after.runtimeMs," ms")+". Timeouts before/after: "+Boolean(before.timedOut)+" / "+Boolean(after.timedOut)+". Equal restart limits can still involve different work.");}
function caseView(){write("case-source",current.kind+" · "+current.partition+" · calibration: "+(current.calibration.status||"not described")+" · "+number(current.calibration.pixelsPerMeter," pixels/m")+". On real-image prediction tasks, the image-width 10 m calibration is assumed, not surveyed.");write("input-counts",current.furniture.length+" original requests; "+current.furniture.filter(i=>i.locked).length+" locked; same input hash in both arms.");id("requests").replaceChildren();for(const item of current.furniture)row(id("requests"),[item.label||item.id,number(item.widthM)+" × "+number(item.depthM)+" m",item.roomId||"Any supplied room",item.allowRotation===false?"Fixed rotation":"Allowed quarter-turns",item.locked?"Yes":"No"]);const ref=current.reference;write("walking-conditions",number(ref.grid.stepM," m grid")+"; "+number(ref.grid.walkwayM," m walking square")+"; "+ref.doorTasks+" eligible fixed door pairs; "+ref.servicePairs+" original service pairs; "+ref.unavailableDoors.length+" doors without usable original references; "+ref.roomFallbackReferences+" fixed room-access fallback references. Fallback service is not physical door access. The full excluded-pair counts remain in frozen evidence.");for(const method of ["baseline","candidate"]){const picker=id(method+"-alternative"),r=run(method);picker.replaceChildren();chosen[method]=r.representativeIndex;if(chosen[method]===null&&r.alternatives.length)chosen[method]=0;r.alternatives.forEach((a,index)=>option(picker,index,"Alternative "+(index+1)+" / "+(a.objective||"objective unavailable")+(r.representativeIndex===index?" / recorded representative":"")+(a.assessment.physicallyFeasible?" / independently feasible":" / independent access or geometry not certified")));picker.value=chosen[method]??"";}refreshSelected();}
DATA.cases.forEach(c=>option(id("case-picker"),c.id,c.partition+" / "+c.id+" / "+c.kind));id("case-picker").value=current.id;DATA.seeds.forEach(s=>option(id("seed-picker"),s,s));id("seed-picker").value=seed;id("case-picker").onchange=()=>{current=DATA.cases.find(c=>c.id===id("case-picker").value);caseView();};id("seed-picker").onchange=()=>{seed=id("seed-picker").value;caseView();};for(const method of ["baseline","candidate"])id(method+"-alternative").onchange=()=>{chosen[method]=Number(id(method+"-alternative").value);refreshSelected();};caseView();
const promotion=DATA.summary.promotion,application=DATA.applicationDecision;write("rebuild-command",DATA.rebuildCommand);write("outcome","Final task holdout: original benchmark "+(promotion.eligible?"PASS":"FAIL")+"; separately frozen adaptive application policy "+(application.eligible?"PASS":"FAIL")+". These are fixed-task geometry/walking outcomes, not new model training or a physical-safety guarantee.");write("policy-history","Development original 2% detour gate: "+(DATA.evidence.development.summary.promotion.eligible?"PASS":"FAIL")+". A separate application policy was chosen after development and frozen before any final holdout outputs. The original failure remains preserved. "+DATA.decisionPolicy.rationale);
const exceptionBox=id("certification-exceptions");paragraph(exceptionBox,"Returned layouts and independently certified layouts differ. In the final test, candidate exceptions are listed below; they remain in the evaluation.","notice warning");for(const problem of DATA.localCertificationExceptions){const button=document.createElement("button");button.textContent="Inspect "+problem.caseId+", seed "+problem.seed+", alternative "+(problem.alternativeIndex+1)+": "+problem.placed+" returned / "+problem.served+" independently usable; "+problem.rawAlternatives+" raw / "+problem.certifiedDistinct+" certified distinct layouts";button.onclick=()=>{current=DATA.cases.find(c=>c.id===problem.caseId);seed=String(problem.seed);id("case-picker").value=current.id;id("seed-picker").value=seed;caseView();chosen.candidate=problem.alternativeIndex;id("candidate-alternative").value=chosen.candidate;refreshSelected();stage("overlay");};exceptionBox.append(button);}
const aggregateFields=[["meanBestFeasibleCompletion","Primary independently usable completion",pct],["meanBestNominalCompletion","Nominal returned-request completion",pct],["meanDistinctFeasibleAlternatives","Mean physically distinct feasible alternatives",x=>number(x)],["representativeDoorReachability","Representative fixed-door reachability",pct],["representativeServiceRequestCoverage","Representative original service-request coverage",pct],["representativeTaskReachability","Representative all-task reachability",pct],["meanMinimumDoorApproachCoverage","Mean minimum fixed door-approach coverage",pct],["matchedDoorMeanDetour","Detour on identical door-pair IDs reached by both",x=>number(x,"×")],["firstReturnedFeasibleCompletion","First-returned physical completion",pct],["firstReturnedDoorReachability","First-returned door reachability",pct],["runtimeMedianMs","Actual search median time",x=>number(x," ms")],["runtimeMaxMs","Actual search maximum time",x=>number(x," ms")],["timeouts","Timeouts",x=>String(x??"n/a")],["errors","Execution errors",x=>String(x??"n/a")]];
function summaryTable(parent,summary,application){const wrap=document.createElement("div"),table=document.createElement("table"),head=document.createElement("thead"),body=document.createElement("tbody");wrap.className="table-wrap";row(head,["Common external result","Previous search","Revised search"]);for(const [key,label,format]of aggregateFields)row(body,[label,format(summary.aggregate.baseline[key]),format(summary.aggregate.candidate[key])]);table.append(head,body);wrap.append(table);parent.append(wrap);paragraph(parent,"Original benchmark gate: "+(summary.promotion.eligible?"PASS":"FAIL")+". Separate adaptive application policy: "+(application.eligible?"PASS":"FAIL")+". The application policy was fixed after development, before final testing.","notice");paragraph(parent,"Relative mean door-detour reduction on matched reachable pair IDs: "+pct(summary.delta.matchedDoorDetourRelativeImprovement)+". Physical-placement regressions: "+summary.delta.feasiblePlacedRegressions+"; nominal-count regressions: "+summary.delta.rawPlacedRegressions+"; door pairs lost/gained: "+summary.delta.doorPairsLost+" / "+summary.delta.doorPairsGained+".");const work=document.createElement("details"),label=document.createElement("summary"),pre=document.createElement("pre");label.textContent="Actual work counters and declared outcome conditions";pre.textContent=JSON.stringify({work:{baseline:summary.aggregate.baseline.meanWork,candidate:summary.aggregate.candidate.meanWork},originalBenchmarkGate:summary.promotion,separateApplicationDecision:application,scope:summary.scope},null,2);work.append(label,pre);parent.append(work);}
for(const partition of ["development","holdout"]){const box=id("aggregate-results"),h=document.createElement("h3");h.textContent=partition==="holdout"?"Task holdout — separate final conditions":"Development — inspected separately";box.append(h);summaryTable(box,DATA.evidence[partition].summary,DATA.evidence[partition].applicationDecision);}
for(const c of DATA.cases)for(const s of DATA.seeds){const pair=DATA.runs[c.id][String(s)],b=pair.baseline.representative,a=pair.candidate.representative;row(id("all-pairs"),[c.partition+" / "+c.id+" / "+s,b?b.feasiblePlaced+" / "+b.requested+" ("+b.placed+")":"No representative",a?a.feasiblePlaced+" / "+a.requested+" ("+a.placed+")":"No representative",pct(b?.taskReachability),pct(a?.taskReachability),number(pair.baseline.runtimeMs," ms")+" / "+number(pair.candidate.runtimeMs," ms"),Boolean(pair.baseline.timedOut)+" / "+Boolean(pair.candidate.timedOut)]);}
write("provenance",JSON.stringify({baseline:DATA.baseline,protocol:DATA.protocol,adaptiveDecisionPolicy:DATA.decisionPolicy,capturedDevelopmentSelection:DATA.selection,evidence:Object.fromEntries(Object.entries(DATA.evidence).map(([k,v])=>[k,{hashes:v.hashes,originalBenchmarkGate:v.summary.promotion,applicationDecision:v.applicationDecision,execution:v.execution}]))},null,2));
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "ArrangementComparison.html")
    args = parser.parse_args()
    try:
        folder = inside_root(args.directory)
        payload = build_payload(folder, inside_root(args.development or folder / "development"), inside_root(args.holdout or folder / "holdout"), inside_root(args.selection) if args.selection else None)
        payload["rebuildCommand"] = "python scripts/build_arrangement_comparison.py " + " ".join([
            "--directory " + rebuild_argument(folder), "--development " + rebuild_argument(args.development or folder / "development"),
            "--holdout " + rebuild_argument(args.holdout or folder / "holdout"), "--selection " + rebuild_argument(args.selection or folder / "selection.json"),
            "--output " + rebuild_argument(args.output)])
        css = re.search(r"<style>(.*?)</style>", MODEL_PAGE, re.S).group(1)
        encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        page = PAGE.replace("__STYLE__", css, 1).replace("__DATA__", encoded, 1).replace("__NOTICES__", html.escape((ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")), 1)
        if re.search(r'<script[^>]+src=|<link[^>]+rel=["\']stylesheet|<image[^>]+href=["\']https?://', page):
            raise ValueError("The standalone report must not load external runtime resources.")
        output = inside_root(args.output)
        output.write_text(page, encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Arrangement comparison not built: {error}\n")
    print(json.dumps({"file": str(output), "bytes": output.stat().st_size, "sha256": digest(output),
        "cases": len(payload["cases"]), "seeds": len(SEEDS), "externalRuntimeDependencies": False}, indent=2))


if __name__ == "__main__":
    main()
