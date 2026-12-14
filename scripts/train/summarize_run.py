"""Summarize a training run: speed, CPU, memory, and an estimate for a full training round.

Usage: .venv/bin/python scripts/train/summarize_run.py [TRAIN_LOG] [RES_LOG]
       (default: logs/mac_test.log logs/mac_test_res.log)
Works while training is still running too (uses the steps logged so far).
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
train_log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "logs/mac_test.log")
res_log = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "logs/mac_test_res.log")

# Full round 1 (WORK_GUIDE Step 8): ~5,000 handwriting labels + 20,000 printed images per epoch.
FULL_IMAGES_PER_EPOCH = 25_000
EPOCH_CHOICES = (10, 20, 50)

text = open(train_log, encoding="utf-8", errors="replace").read()
steps = re.findall(r"global_step: (\d+).*?avg_batch_cost: ([\d.]+) s, avg_samples: ([\d.]+)", text)
evals = re.findall(r"cur metric, (.*)", text)
best = re.findall(r"best metric, (.*)", text)

print("=" * 60)
print("RUN SUMMARY")
print("=" * 60)
if not steps:
    print("No training steps logged yet.")
    sys.exit(0)

# Each log line averages the last print_batch_step steps; skip the first line (warm-up).
used = steps[1:] or steps
sec_per_step = sum(float(c) for _, c, _ in used) / len(used)
imgs_per_step = sum(float(s) for _, _, s in used) / len(used)
ips = imgs_per_step / sec_per_step
print(f"Steps done:        {steps[-1][0]}")
print(f"Speed:             {sec_per_step:.1f} s per step, {imgs_per_step:.0f} images per step "
      f"-> {ips:.2f} images/s")

if evals:
    print(f"Last val check:    {evals[-1].strip()}")
if best:
    print(f"Best val check:    {best[-1].strip()}")

if os.path.exists(res_log):
    rows = []
    for line in open(res_log):
        m = re.search(r"cpu%=(\d+) rssGB=([\d.]+) swapUsed=([\d.]+)M", line)
        if m:
            rows.append((float(m[1]), float(m[2]), float(m[3])))
    if rows:
        cpus = [r[0] for r in rows[3:]] or [r[0] for r in rows]  # skip start-up samples
        print(f"CPU:               avg {sum(cpus) / len(cpus):.0f}%, max {max(r[0] for r in rows):.0f}%  "
              f"(100% = 1 core; this Mac has {os.cpu_count()} cores = {os.cpu_count() * 100}%)")
        print(f"Memory (RAM):      peak {max(r[1] for r in rows):.1f} GB of 16 GB")
        print(f"Swap used:         {rows[0][2] / 1024:.1f} GB at start -> max {max(r[2] for r in rows) / 1024:.1f} GB")
        print(f"Duration:          {len(rows) * 10 / 60:.0f} min (resource samples every 10 s)")

print()
print(f"ESTIMATE for a full round on this Mac ({FULL_IMAGES_PER_EPOCH:,} images per epoch, "
      f"training only, val checks add more):")
hours_per_epoch = FULL_IMAGES_PER_EPOCH / ips / 3600
print(f"  1 epoch:   {hours_per_epoch:.1f} hours")
for e in EPOCH_CHOICES:
    h = hours_per_epoch * e
    print(f"  {e:>2} epochs: {h:.0f} hours (~{h / 24:.1f} days)")
print("=" * 60)
