"""
simulate_delivery_enhanced.py

Enhanced simulator for the FastBox assignment with multiple bonus features:
 - Nearest-agent assignment (agent -> warehouse)
 - Greedy warehouse visits + nearest-next deliveries
 - Optional 2-opt route improvement per agent
 - Optional stochastic delivery delays simulation
 - Optional dynamic agent joining (reassign remaining packages when new agent appears)
 - ASCII route output and CSV export of report & route logs
 - Deterministic tie-breaking and run_id for uniqueness
"""

import json
import math
import random
import time
import csv
import argparse
import uuid
from collections import defaultdict
from copy import deepcopy
from datetime import datetime

# -------------------------
# Utility functions
# -------------------------
def euclidean(a, b):
    """Euclidean distance between two (x,y)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])

def now_id():
    """Unique run id using timestamp + uuid4 short."""
    return f"{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"

# -------------------------
# 2-opt (route improvement)
# -------------------------
def two_opt_route(points, distance_fn=euclidean, max_iter=100):
    """
    Improve order of `points` (list of (x,y)) using 2-opt local search.
    Returns improved order (list of points).
    """
    if len(points) <= 2:
        return points[:]
    # start with nearest-neighbor order
    unvisited = points[:]
    order = [unvisited.pop(0)]
    while unvisited:
        last = order[-1]
        nxt = min(unvisited, key=lambda p: distance_fn(last, p))
        unvisited.remove(nxt)
        order.append(nxt)

    def route_distance(route):
        d = 0.0
        for i in range(len(route)-1):
            d += distance_fn(route[i], route[i+1])
        return d

    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        n = len(order)
        for i in range(0, n - 2):
            for j in range(i + 2, n):
                # propose reversing segment (i+1..j)
                new_order = order[:i+1] + list(reversed(order[i+1:j+1])) + order[j+1:]
                if route_distance(new_order) + 1e-9 < route_distance(order):
                    order = new_order
                    improved = True
                    break
            if improved:
                break
    return order

# -------------------------
# Core: load / assign / simulate
# -------------------------
def load_data(path='data.json'):
    with open(path, 'r') as f:
        return json.load(f)

def assign_packages_to_nearest_agent(data, agents):
    """
    Assign each package to the nearest agent based on agent start -> warehouse distance.
    agents: dict of agent_name -> [x,y] (this allows dynamic agents)
    Returns dict agent_name -> list of package dicts.
    """
    warehouses = data['warehouses']
    assignments = {a: [] for a in agents}
    # Stable ordering of packages ensures determinism for ties
    for pkg in data['packages']:
        wh_pos = warehouses[pkg['warehouse']]
        # choose nearest agent (tie-breaker: sorted agent name)
        best_agent = min(sorted(agents.keys()), key=lambda ag: euclidean(tuple(agents[ag]), tuple(wh_pos)))
        assignments[best_agent].append(deepcopy(pkg))
    return assignments

def ascii_route_map(path_coords, title="", width=60, height=20, padding=1):
    """
    Create a very simple ASCII map of the path.
    Scales coordinates to a grid of width x height and marks path with numbers.
    Returns string.
    """
    if not path_coords:
        return f"{title}\n(no path)\n"
    xs = [p[0] for p in path_coords]
    ys = [p[1] for p in path_coords]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    dx = maxx - minx or 1.0
    dy = maxy - miny or 1.0

    grid = [[" " for _ in range(width)] for __ in range(height)]
    def proj(p):
        x = int((p[0] - minx) / dx * (width - 1 - 2*padding) + padding)
        y = int((p[1] - miny) / dy * (height - 1 - 2*padding) + padding)
        # invert y for display (row 0 at top)
        return (height - 1 - y, x)

    for i, p in enumerate(path_coords):
        r, c = proj(p)
        ch = str((i+1) % 10)
        grid[r][c] = ch

    lines = [title]
    for row in grid:
        lines.append("".join(row))
    return "\n".join(lines)

def simulate_agent(agent_name, start_pos, assigned_pkgs, warehouses,
                   enable_twoopt=False, enable_delays=False, rng=None):
    """
    Simulate an agent delivering their assigned_pkgs.
    - start_pos: [x,y]
    - assigned_pkgs: list of packages (each with id, warehouse, destination)
    Returns a dict with:
      packages_delivered, total_distance (float), total_delay_seconds (float),
      route (list of coords in order traveled), delivery_log (list of events)
    """
    if rng is None:
        rng = random.Random()

    cur = tuple(start_pos)
    total_distance = 0.0
    total_delay = 0.0
    delivered = 0
    route_coords = [cur]
    delivery_log = []

    # Group packages by warehouse
    pkgs_by_wh = defaultdict(list)
    for p in assigned_pkgs:
        pkgs_by_wh[p['warehouse']].append(deepcopy(p))

    # While there are packages left
    while pkgs_by_wh:
        # Go to nearest warehouse with remaining packages (greedy)
        nearest_wh = min(pkgs_by_wh.keys(), key=lambda w: euclidean(cur, warehouses[w]))
        wh_pos = tuple(warehouses[nearest_wh])
        dist = euclidean(cur, wh_pos)
        total_distance += dist
        cur = wh_pos
        route_coords.append(cur)
        delivery_log.append({"action": "goto_warehouse", "warehouse": nearest_wh, "position": cur, "travelled": round(dist, 6)})

        # Collect that warehouse's packages
        remaining = pkgs_by_wh.pop(nearest_wh)

        # Prepare a list of destinations to deliver from this warehouse
        dests = [tuple(p['destination']) for p in remaining]
        pkg_map = {tuple(p['destination']): p for p in remaining}  # pick any if same dest

        # Optionally improve delivery order using 2-opt
        if enable_twoopt and len(dests) > 2:
            optimized = two_opt_route(dests)
            dests = optimized

        # Deliver each package greedily in the (optimized) order
        for dest in dests:
            d = euclidean(cur, dest)
            total_distance += d
            cur = dest
            route_coords.append(cur)
            delivered += 1

            # Simulate optional delay: with small probability, add delay seconds
            delay_seconds = 0.0
            if enable_delays:
                # 10% chance of a small delay, 2% chance of a large delay (example)
                roll = rng.random()
                if roll < 0.02:
                    delay_seconds = rng.uniform(300, 900)  # large delay 5-15 min
                elif roll < 0.12:
                    delay_seconds = rng.uniform(30, 300)   # small delay 0.5-5 min
                total_delay += delay_seconds

            pkg = pkg_map.get(dest, {"id": f"autogen_{delivered}"})
            delivery_log.append({
                "action": "deliver",
                "package_id": pkg.get('id'),
                "to": dest,
                "travelled": round(d, 6),
                "delay_seconds": round(delay_seconds, 2)
            })

    return {
        "packages_delivered": delivered,
        "total_distance": total_distance,
        "total_delay_seconds": total_delay,
        "route": route_coords,
        "delivery_log": delivery_log
    }

# -------------------------
# Overall simulation runner
# -------------------------
def run_simulation(data, *,
                   enable_twoopt=False,
                   enable_delays=False,
                   enable_dynamic_agent=False,
                   ascii_maps=True,
                   export_csv=True,
                   rng_seed=None):
    rng = random.Random(rng_seed)
    run_id = now_id()
    agents = deepcopy(data['agents'])  # dict name -> [x,y]
    warehouses = deepcopy(data['warehouses'])

    # 1) Assign packages initially (agent start -> warehouse)
    assignments = assign_packages_to_nearest_agent(data, agents)

    # Data structures to collect results
    per_agent_report = {}
    route_logs = {}

    # Simulate each agent in deterministic order
    sorted_agents = sorted(agents.keys())

    # Optionally: dynamic agent will join after first agent finishes (simple simulation)
    dynamic_agent_added = False
    dynamic_agent_name = f"DynamicAgent_{run_id[:6]}"

    # We'll create a mutable list of packages not yet delivered so we can reassign if dynamic agent joins
    remaining_packages = deepcopy(data['packages'])

    # Helper to remove delivered pkgs from remaining_packages
    def remove_delivered(pkgs):
        ids = {p['id'] for p in pkgs}
        nonlocal remaining_packages
        remaining_packages = [p for p in remaining_packages if p['id'] not in ids]

    # Simulate agents one by one (sequential simulation)
    for agent in sorted_agents:
        pkgs = assignments.get(agent, [])
        result = simulate_agent(agent, agents[agent], pkgs, warehouses,
                                enable_twoopt=enable_twoopt,
                                enable_delays=enable_delays,
                                rng=rng)
        per_agent_report[agent] = result
        route_logs[agent] = result['delivery_log']
        remove_delivered(pkgs)

        # If dynamic agent feature enabled and we haven't added new agent yet, do it now:
        if enable_dynamic_agent and (not dynamic_agent_added):
            # Add dynamic agent at a random position near the centroid of remaining packages' warehouses
            if remaining_packages:
                # compute centroid of warehouses containing remaining packages
                wh_positions = [warehouses[p['warehouse']] for p in remaining_packages]
                avgx = sum(p[0] for p in wh_positions) / len(wh_positions)
                avgy = sum(p[1] for p in wh_positions) / len(wh_positions)
                # place new agent slightly jittered around centroid
                jitter = lambda: rng.uniform(-2.0, 2.0)
                agents[dynamic_agent_name] = [avgx + jitter(), avgy + jitter()]
                # Reassign all *remaining* packages among current agents + new agent
                assignments = assign_packages_to_nearest_agent(
                    {"warehouses": warehouses, "packages": remaining_packages}, agents
                )
                dynamic_agent_added = True
                # ensure dynamic agent also in sorted_agents to simulate later
                sorted_agents = sorted(list(set(sorted_agents) | {dynamic_agent_name}))
                print(f"[info] Dynamic agent '{dynamic_agent_name}' joined at {agents[dynamic_agent_name]} and remaining packages were reassigned.")

    # If dynamic agent was added but hasn't been simulated (if it sorts later), simulate it now
    if enable_dynamic_agent and dynamic_agent_added and dynamic_agent_name not in per_agent_report:
        pkgs = assignments.get(dynamic_agent_name, [])
        result = simulate_agent(dynamic_agent_name, agents[dynamic_agent_name], pkgs, warehouses,
                                enable_twoopt=enable_twoopt,
                                enable_delays=enable_delays,
                                rng=rng)
        per_agent_report[dynamic_agent_name] = result
        route_logs[dynamic_agent_name] = result['delivery_log']
        remove_delivered(pkgs)

    # Build report data required by assignment
    report = {}
    for agent, res in per_agent_report.items():
        delivered = res['packages_delivered']
        total_dist = round(res['total_distance'], 2)
        eff = round(total_dist / delivered, 2) if delivered > 0 else 0.0
        report[agent] = {
            "packages_delivered": delivered,
            "total_distance": total_dist,
            "efficiency": eff,
            "total_delay_seconds": round(res["total_delay_seconds"], 2)
        }

    # Determine best_agent (lowest efficiency among those who delivered >0)
    candidates = [a for a in report if report[a]['packages_delivered'] > 0]
    best_agent = None
    if candidates:
        best_agent = min(candidates, key=lambda a: report[a]['efficiency'])
    report['best_agent'] = best_agent
    report['run_id'] = run_id
    report['timestamp_utc'] = datetime.utcnow().isoformat() + "Z"

    # ASCII maps output
    ascii_output = {}
    if ascii_maps:
        for agent, res in per_agent_report.items():
            coords = res['route']
            title = f"Agent {agent} route (delivered {res['packages_delivered']})"
            ascii_output[agent] = ascii_route_map(coords, title=title)

    # CSV export route logs / summary
    csv_paths = {}
    if export_csv:
        # summary CSV
        summary_csv = f"report_summary_{run_id}.csv"
        with open(summary_csv, 'w', newline='') as csvf:
            writer = csv.writer(csvf)
            writer.writerow(["run_id", "agent", "packages_delivered", "total_distance", "efficiency", "total_delay_seconds"])
            for agent, r in report.items():
                if agent in ("best_agent", "run_id", "timestamp_utc"):
                    continue
                writer.writerow([run_id, agent, r['packages_delivered'], r['total_distance'], r['efficiency'], r['total_delay_seconds']])
        csv_paths['summary'] = summary_csv

        # detailed logs CSV (one per agent)
        details_csv = f"route_logs_{run_id}.csv"
        with open(details_csv, 'w', newline='') as csvf:
            writer = csv.writer(csvf)
            writer.writerow(["run_id", "agent", "event_index", "action", "package_id", "warehouse", "to_x", "to_y", "travelled", "delay_seconds"])
            for agent, logs in route_logs.items():
                for i, ev in enumerate(logs):
                    action = ev.get("action")
                    pid = ev.get("package_id", "")
                    wh = ev.get("warehouse", "")
                    pos = ev.get("position", ev.get("to", ("","")))
                    tx = pos[0] if isinstance(pos, (list, tuple)) else ""
                    ty = pos[1] if isinstance(pos, (list, tuple)) else ""
                    travelled = ev.get("travelled", "")
                    delay_s = ev.get("delay_seconds", "")
                    writer.writerow([run_id, agent, i, action, pid, wh, tx, ty, travelled, delay_s])
        csv_paths['details'] = details_csv

    # Save report.json
    report_path = f"report_{run_id}.json"
    with open(report_path, 'w') as jf:
        json.dump(report, jf, indent=2)

    return {
        "report": report,
        "report_path": report_path,
        "ascii_maps": ascii_output,
        "csv_paths": csv_paths
    }

# -------------------------
# Helper: example data generator for testing
# -------------------------
def generate_example_data(path='data.json'):
    data = {
        "agents": {
            "AgentA": [0, 0],
            "AgentB": [10, 0]
        },
        "warehouses": {
            "W1": [2, 1],
            "W2": [12, 1],
            "W3": [6, 6]
        },
        "packages": [
            {"id": "p1", "warehouse": "W1", "destination": [3, 4]},
            {"id": "p2", "warehouse": "W1", "destination": [4, 5]},
            {"id": "p3", "warehouse": "W2", "destination": [13, 2]},
            {"id": "p4", "warehouse": "W3", "destination": [7, 7]},
            {"id": "p5", "warehouse": "W3", "destination": [5, 8]}
        ]
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Example data written to {path}")

# -------------------------
# CLI Entrypoint
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="FastBox delivery simulator (enhanced with bonuses).")
    parser.add_argument("--data", default="data.json", help="Path to data.json")
    parser.add_argument("--twoopt", action="store_true", help="Enable 2-opt route optimization (bonus).")
    parser.add_argument("--delays", action="store_true", help="Enable stochastic delivery delays (bonus).")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic agent joining (bonus).")
    parser.add_argument("--noascii", action="store_true", help="Disable ASCII maps in output.")
    parser.add_argument("--nocsv", action="store_true", help="Disable CSV export.")
    parser.add_argument("--genexample", action="store_true", help="Generate example data.json and exit.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    if args.genexample:
        generate_example_data(args.data)
        return

    data = load_data(args.data)

    out = run_simulation(
        data,
        enable_twoopt=args.twoopt,
        enable_delays=args.delays,
        enable_dynamic_agent=args.dynamic,
        ascii_maps=not args.noascii,
        export_csv=not args.nocsv,
        rng_seed=args.seed
    )

    print("\n==== Report summary ====")
    print(json.dumps(out['report'], indent=2))
    if out['ascii_maps']:
        print("\n==== ASCII maps (per agent) ====")
        for agent, ascii_map in out['ascii_maps'].items():
            print("\n" + ascii_map)
    if out['csv_paths']:
        print("\nCSV files created:")
        for k, p in out['csv_paths'].items():
            print(f" - {k}: {p}")
    print(f"\nReport JSON: {out['report_path']}")
    print("\nSimulation complete.")

if __name__ == "__main__":
    main()
