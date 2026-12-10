"""Compare observed decode work with explicit migration and destination costs."""


def migration_decision(source, destination, costs, capacity=8):
    requests = source.get("requests", [])
    result = {"action": "drain", "reason": "Insufficient progress or destination capacity."}
    if not requests or destination.get("load", 0) + len(requests) > capacity:
        return result
    if not destination.get("ready") or destination.get("sleeping"):
        return result
    if source["version"] != destination["version"]:
        return {"action": "drain", "reason": "Destination weights have another version."}
    if any(r["generated_tokens"] < costs["minimum_progress_tokens"] or r["elapsed_s"] <= 0 for r in requests):
        return result
    rate = costs["prefill_tokens_per_s"]
    if rate <= 0:
        return {"action": "drain", "reason": "Prefix restoration calibration is unavailable."}
    drain = max((r["max_tokens"] - r["generated_tokens"]) * r["elapsed_s"] / r["generated_tokens"]
                for r in requests)
    restore = costs["fixed_s"] + sum(r["prompt_tokens"] + r["generated_tokens"] for r in requests) / rate
    interference = costs["destination_interference_s_per_request"] * destination.get("load", 0)
    saved = drain - restore - interference
    return {"action": "migrate" if saved >= costs["minimum_saved_s"] else "drain",
            "reason": "Token-budget estimate compared with configured restoration costs.",
            "drain_estimate_s": drain, "restoration_estimate_s": restore,
            "destination_interference_s": interference, "estimated_saved_s": saved,
            "estimate_scope": "Remaining token budget at observed mean decode rate. Early EOS can finish sooner."}
