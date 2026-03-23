"""Download ControlEval data from GitHub and consolidate into a single JSON file."""

import json
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/ControlAgent/ControlAgent/main/ControlEval"

FILES = {
    "first_order_stable_fast": "first_order_stable_fast_data.json",
    "first_order_stable_moderate": "first_order_stable_moderate_data.json",
    "first_order_stable_slow": "first_order_stable_slow_data.json",
    "first_order_unstable": "first_order_unstable_data.json",
    "first_order_w_delay": "first_order_w_delay_data.json",
    "second_order_stable_fast": "second_order_stable_fast_data.json",
    "second_order_stable_moderate": "second_order_stable_moderate_data.json",
    "second_order_stable_slow": "second_order_stable_slow_data.json",
    "second_order_unstable": "second_order_unstable_data.json",
    "higher_order": "higher_order_data.json",
}


def main():
    all_tasks = []
    global_id = 0

    for category, filename in FILES.items():
        url = f"{BASE_URL}/{filename}"
        print(f"Downloading {filename}...")
        with urllib.request.urlopen(url) as resp:
            data = json.loads(resp.read().decode())

        for task in data:
            task["id"] = str(global_id)
            task["category"] = category
            global_id += 1
            all_tasks.append(task)

        print(f"  {len(data)} tasks from {category}")

    # Sort by id for stable ordering
    all_tasks.sort(key=lambda t: int(t["id"]))

    out_path = "controleval.json"
    with open(out_path, "w") as f:
        json.dump(all_tasks, f, indent=2)

    print(f"\nTotal: {len(all_tasks)} tasks saved to {out_path}")

    # Print a sample task
    print(f"\nSample task (id=0):")
    print(json.dumps(all_tasks[0], indent=2))


if __name__ == "__main__":
    main()
