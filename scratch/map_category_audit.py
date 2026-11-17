import re
import subprocess
from camera_analytics.communication.envelope import map_category as new_map_category

def orig_map_category(event_type: str, plugin_name: str = "") -> str:
    et = str(event_type).upper()
    pn = str(plugin_name).lower()
    if "VEHICLE" in et or "LPR" in et or "plate" in pn or "vehicle" in pn:
        return "vehicle"
    if et.startswith("FACE") or "FACE" in et or "DEMOGRAPHIC" in et or et == "BIOMETRIC" or "face" in pn or "biometric" in pn:
        return "biometric"
    if "ZONE" in et or "DWELL" in et or "spatial" in pn:
        return "zone"
    if "COUNT" in et or "CROSS" in et or "people" in pn:
        return "counting"
    if "ALERT" in et or "LOITER" in et or "CROWD" in et or "QUEUE" in et or "DIRECTION" in et or et in ("ENTER", "STAY", "EXIT"):
        return "behavior"
    if "ALARM" in et or "HEALTH" in et or "STATUS" in et:
        return "system"
    return "analytics"

res = subprocess.run(
    ["git", "-C", "camera_analytics", "grep", "-h", "-o", "-E", "[A-Z0-9_]{3,}_(ALERT|EVENT|DETECTED|READ|UPDATE|OPEN|CLOSE|ENTER|EXIT|STAY|COUNT|CROSS|STATE|CHANGE|STATUS|ALARM)"],
    capture_output=True,
    text=True
)
grepped_types = set(res.stdout.split())

extra_types = {
    "RUNTIME_ERROR", "RUNTIME_INIT", "RUNTIME_SHUTDOWN", "RUNTIME_HEALTH", "RUNTIME_STATUS",
    "SYSTEM_ALARM", "SYSTEM_STATUS", "SYSTEM_HEALTH", "SYSTEM_ERROR",
    "RUNNING_DETECTED", "RUN_ALERT", "RUNNER_DETECTED", "SPRINTING_EVENT",
    "FALL_DETECTED", "FALL_ALERT", "FALLING_EVENT",
    "PPE_VIOLATION", "NO_PPE_ALERT", "PPE_HELMET_MISSING",
    "LOITERING_ALERT", "CROWD_ALERT", "DIRECTION_ALERT",
    "VEHICLE_LPR", "VEHICLE_LPR_READ", "FACE_IDENTIFIED", "FACE_DETECTED",
    "ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL", "ZONE_VISIT_CLOSE",
    "PEOPLE_COUNT", "LINE_CROSS", "ENTER", "STAY", "EXIT",
    "ABANDONED_OBJECT_ALERT", "TAILGATING_ALERT", "TAILGATING_ENTER", "TAILGATING_EXIT", "QUEUE_ALERT",
}

all_test_types = sorted(grepped_types | extra_types)
print(f"Total event types tested: {len(all_test_types)}\n")

col1 = "Event Type"
col2 = "Original 7f948f3"
col3 = "New map_category"
col4 = "Match / Status"
print(f"| {col1:<32} | {col2:<16} | {col3:<16} | {col4:<25} |")
print("|" + "-"*34 + "|" + "-"*18 + "|" + "-"*18 + "|" + "-"*27 + "|")

diffs = []
for et in all_test_types:
    o_cat = orig_map_category(et)
    n_cat = new_map_category(et)
    if o_cat == n_cat:
        status = "MATCH (identical)"
    else:
        status = f"INTENDED NEW: {n_cat}"
        diffs.append((et, o_cat, n_cat))
    print(f"| {et:<32} | {o_cat:<16} | {n_cat:<16} | {status:<25} |")

print(f"\nTotal differences: {len(diffs)}")
for et, o, n in diffs:
    print(f"  - {et}: was '{o}' -> now '{n}'")
