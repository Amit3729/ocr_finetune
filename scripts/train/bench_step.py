"""Time a few training steps of the recognition model on CPU, with random images (no data needed).

Usage: .venv/bin/python scripts/train/bench_step.py THREADS BATCH
Prints seconds per step and images per second. Used by bench.sh.
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, "PaddleOCR"))
import paddle, yaml
from ppocr.modeling.architectures import build_model
from ppocr.losses import build_loss
from ppocr.postprocess import build_post_process

threads, B = int(sys.argv[1]), int(sys.argv[2])
paddle.set_device("cpu")
if hasattr(paddle, "set_num_threads"):
    paddle.set_num_threads(threads)
cfg = yaml.safe_load(open("configs/mac_test.yml"))
n = len(build_post_process(cfg["PostProcess"], cfg["Global"]).character)
cfg["Architecture"]["Head"]["out_channels_list"] = {"CTCLabelDecode": n, "NRTRLabelDecode": n + 3}
model = build_model(cfg["Architecture"]); model.train()
loss_fn = build_loss(cfg["Loss"])
opt = paddle.optimizer.Adam(1e-4, parameters=model.parameters())
T, times = 25, []
for i in range(4):
    x = paddle.rand([B, 3, 48, 320])
    ctc = paddle.randint(1, n, [B, T]); gtc = paddle.randint(3, n, [B, T + 2])
    length = paddle.full([B], 8, "int64"); vr = paddle.ones([B])
    t = time.time()
    loss = loss_fn(model(x, [ctc, gtc, length, vr]), [x, ctc, gtc, length, vr])["loss"]
    loss.backward(); opt.step(); opt.clear_grad()
    times.append(time.time() - t)
    print(f"  step {i + 1}: {times[-1]:.1f}s", flush=True)
s = sorted(times[1:])[len(times[1:]) // 2]  # median, first step skipped (warm-up)
print(f"RESULT threads={threads} batch={B} sec_per_step={s:.1f} images_per_sec={B / s:.2f}")
