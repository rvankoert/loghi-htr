# Memory Results — 2026-09-25

## Summary

Scope: the **training code path** (`src/main.py` → `modes/training.py` →
`data/manager.py` → `data/loader.py` / `data/augment_layers.py`), i.e. the run
produced by `/home/rutger/projects/niod/train-model-niod-pseudo.sh` →
`niod-pseudo-2026-09-22-augmented.log`. Complements
`plans/MEMORY-RESULTS-2026-09-24.md` (which covered the API service/tools, not
the training loop). **No JS/TS frontend exists in this repo** (no
`.js/.ts/.vue/.html` files outside `.venv/`), so the frontend checklist is N/A.

**Observation** (from the run's own instrumentation,
`src/model/custom_callback.py:245-274`; run started 22/09 14:37, killed during
epoch 4 at 25/09 08:56):

| Epoch end | RSS | Δ vs prev | Threads | GPU cur/peak |
|---|---|---|---|---|
| 0 (23/09 10:08) | 42,198.4 MB | — | 1 | 428.3 / 3,265.7 MB |
| 1 (23/09 23:18) | 48,638.4 MB | **+6,440.0 MB** | 2 | 428.3 / 3,389.4 MB |
| 2 (24/09 11:29) | 54,148.4 MB | **+5,510.0 MB** | 2 | 428.3 / 3,389.4 MB |
| 3 (24/09 23:40) | 58,997.5 MB | **+4,849.1 MB** | 2 | 428.3 / 3,389.4 MB |

2,713,761 train samples = 339,221 steps at batch 8; width 8192;
`MALLOC_ARENA_MAX=2`; 125 GB RAM machine; GPU memory flat → the leak is
**host-side**. (Threads 1→2 is the model-save worker thread starting after the
first `on_epoch_end`.) The earlier 09-16 run (batch 32, width 65536, no
mitigations) died at step 22,338/84,806 — consistent with OOM. The 09-22 run
already contained commit `ce0a702` ("improve memory usage": bounded save queue,
width cap, and the RSS logging itself) and *still* leaked.

Growth = **~1.8–2.4 KB per sample ≈ ~14–19 KB per step ≈ ~0.9–1.2 KB per
`tf.py_function` call**, because the pipeline contains exactly **two per-sample
`tf.py_function` ops** (below).

**Findings: 2 leaks — both are per-sample `tf.py_function` (EagerPyFunc) ops in
the tf.data pipeline. This is a known, unbounded per-call memory leak in
TensorFlow, reported for TF 2.0 (#35084), 2.7 (#51839) and 2.13 (#61344), never
fixed upstream (all closed as stale; still present in 2.21). #61344 documents
the same signature as this run: "<3 GB in the initial epoch, upwards of 30 GB
during a model.fit() loop".**

| # | Where | Calls/epoch | Fix | Measured impact |
|---|---|---|---|---|
| 1 | `src/data/loader.py:27-32` (`safe_decode_image`) | 2,713,761 | `tf.py_function` → `tf.numpy_function` (PyFuncStateless kernel) | 30k-element bench: both variants flat after a one-time ~100–107 MB ramp (below); authoritative A/B = the run's own per-epoch RSS line |
| 2 | `src/data/augment_layers.py:132-138` → `elasticdeform.tf.deform_grid` → `tensorflow.py_function` inside the pinned lib (`site-packages/elasticdeform/tf.py:66`) | 2,713,761 | Call the identical numpy `elasticdeform.deform_grid` directly under `tf.numpy_function` | not measurable at small scale (GIL-serialized scipy; 12k deformations > 30 s bench budget); same rationale as Fix 1 |

Estimated impact: removes the only unbounded per-sample Python-callback sites in
the training loop. If these two ops are the cause (upstream evidence + the rate
arithmetic above), RSS plateaus at ~40–45 GB (baseline + one-time ramp) instead
of +5.5 GB/epoch. Current trajectory reaches the OOM limit (~110 GB usable on
the 125 GB box) around epoch 12–15; with the fix, all 100 epochs fit with
headroom.

## Fixes

### Fix 1 — Safe image decode: `tf.py_function` → `tf.numpy_function`

- **What was leaking:** `src/data/loader.py:27-32` — `safe_decode_image` wraps
  `tf.io.decode_image` in `tf.py_function` (EagerPyFunc op) purely to catch
  `InvalidArgumentError` on corrupt PNGs (fallback: 64×64 zero image; commit
  596a455). It is called once per sample from `load_image`
  (`src/data/loader.py:90`) inside `dataset.map(num_parallel_calls=AUTOTUNE)`
  (`src/data/manager.py:539-543`) → 2.71M EagerPyFunc kernel calls per epoch.
  The EagerPyFunc kernel path is a known unbounded per-call leak in tf.data
  pipelines: tensorflow/tensorflow #35084 (TF 2.0), #51839 (TF 2.7), #61344
  (TF 2.13; ~19–20 MiB per 1000 elements; reporter's real `model.fit()` went
  from <3 GB first epoch to >30 GB). All closed as stale; no fix landed as of
  TF 2.21.
- **The fix** (`src/data/loader.py`, replaces lines 13-32; add
  `import numpy as np` to the imports block):

```python
def safe_decode_image_py(image_bytes, channels=3, expand_animations=False):
    """Callback for tf.numpy_function — receives/returns numpy arrays."""
    if isinstance(image_bytes, np.ndarray):
        image_bytes = image_bytes.item()
    if isinstance(channels, np.ndarray):
        channels = int(channels)
    if isinstance(expand_animations, np.ndarray):
        expand_animations = bool(expand_animations)
    try:
        image = tf.io.decode_image(
            image_bytes, channels=channels,
            expand_animations=expand_animations)
    except tf.errors.InvalidArgumentError:
        image = tf.zeros([64, 64, channels], dtype=tf.uint8)
    return image.numpy()


def safe_decode_image(image_bytes, channels=3, expand_animations=False):
    # tf.numpy_function (PyFuncStateless kernel) instead of tf.py_function
    # (EagerPyFunc): the latter leaks unboundedly per call in tf.data
    # pipelines (tensorflow/tensorflow#35084, #51839, #61344).
    return tf.numpy_function(
        func=safe_decode_image_py,
        inp=[image_bytes, channels, expand_animations],
        Tout=tf.uint8
    )
```

- **What now bounds it:** the PyFuncStateless kernel is a different code path
  (numpy in/out, no eager-tensor bridging) with no upstream leak report. The
  per-sample decode, the corrupt-image fallback (64×64 zeros) and the dtype
  (uint8) are unchanged → identical pipeline outputs.
- **Before/after:** at 30,000 elements (5 × 6,000, single repeated iterator,
  CPU, `MALLOC_ARENA_MAX=2`; same RSS metric as the production log):
  `py_function` +102.8 MB one-time then flat (epoch deltas
  +3.2/+6.3/−8.3/−0.1 MB); `numpy_function` +107.5 MB one-time then flat
  (+0.0/+7.9/+1.1/+8.6 MB). The per-call leak does not manifest at this scale
  (production is ~90× larger); the authoritative before/after is the production
  run's own `Epoch N memory … RSS:` line after the fix — expected ≤ ~1 GB/epoch
  (one-time ramp) instead of +5.5 GB/epoch (see Verification).
- **Behavior:** byte-identical pipeline outputs (same decode op, same fallback,
  same `Tout`).

### Fix 2 — Elastic transform: route `elasticdeform` through `tf.numpy_function`, not `tf.py_function`

- **What was leaking:** `src/data/augment_layers.py:132-138` —
  `ElasticTransformLayer.call` calls `etf.deform_grid(...)` (enabled by
  `--aug_elastic_transform`). `elasticdeform.tf.deform_grid` (pinned git dep,
  `requirements.txt:9`) wraps the scipy-based numpy deformation in
  `tensorflow.py_function` (`site-packages/elasticdeform/tf.py:66`) plus a
  second `py_function` for the gradient (`elasticdeform/tf.py:56`). The
  gradient is **dead code in this repo**: the augmentation model is only run in
  the tf.data pipeline (`src/data/loader.py:113-119`) and the one-shot
  `visualize_augments` — gradients never flow through tf.data, so only the
  forward EagerPyFunc op executes, once per sample (2.71M/epoch, same leak
  class as Fix 1). Elastic is also the heaviest per-sample Python callback
  (scipy `map_coordinates` on 64×W×1, GIL-serialized).
- **The fix** (`src/data/augment_layers.py`): call the identical numpy function
  directly under `tf.numpy_function`. Replace the import at line 8
  (`import elasticdeform.tf as etf`) with `import elasticdeform` (the numpy
  implementation, already installed as the same package) and replace
  `ElasticTransformLayer` (lines 83-140) with:

```python
class ElasticTransformLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(ElasticTransformLayer, self).__init__(**kwargs)
        self.sigma = 5
        self.points = 3
        self.order = 3
        self.mode = 'nearest'
        self.cval = 0.0
        self.prefilter = False

    @staticmethod
    def _deform_grid_npy(image, displacement, order, mode, cval,
                         prefilter, axis):
        """Same numpy computation as elasticdeform.tf.deform_grid (fwd).

        Runs under tf.numpy_function (PyFuncStateless kernel) instead of
        tf.py_function (EagerPyFunc), which leaks unboundedly per call in
        tf.data pipelines (tensorflow/tensorflow#35084, #51839, #61344).
        """
        return elasticdeform.deform_grid(
            [image], displacement,
            order=int(order),
            mode=str(mode),
            cval=float(cval),
            prefilter=bool(prefilter),
            axis=(int(axis[0]), int(axis[1])))[0]

    @tf.function
    def call(self, inputs, training=None):
        if not training:
            return inputs

        displacement_val = tf.random.normal(
            [2, self.points, self.points]) * self.sigma

        x_deformed = tf.numpy_function(
            self._deform_grid_npy,
            [inputs, displacement_val, self.order, self.mode, self.cval,
             self.prefilter, (1, 2)],
            Tout=[inputs.dtype])
        x_deformed = x_deformed[..., :inputs.shape[-1]]
        return x_deformed
```

  (`inputs` keeps shape `[1, H, W, C]` exactly as before — `deform_grid`
  receives `[image]` with `axis=(1,2)` and returns `[0]`, mirroring the
  `fwd` closure of `etf.deform_grid` line for line; the trailing channel crop
  is preserved. Keep the original docstring on `call`.)
- **What now bounds it:** the PyFuncStateless kernel instead of EagerPyFunc;
  the deformation math is unchanged (same `elasticdeform.deform_grid`, same
  `sigma/points/order/mode/cval/prefilter/axis`) → same augmented pixel
  distribution.
- **Before/after:** not measurable at small scale — elastic is
  GIL-serialized (scipy holds the GIL; 12,000 deformations already exceed the
  30-second scratch-bench budget) and the per-call leak signal at ≤30k elements
  is below the ±10 MB noise floor (see Fix 1). Authoritative A/B = the
  production run's per-epoch RSS line after the fix.
- **Behavior:** identical forward computation. The original
  `@tensorflow.custom_gradient` backward (a second `py_function` running
  `deform_grid_gradient`) is never executed in this repo (no gradient path
  through the data pipeline or `visualize_augments`), so dropping it changes
  nothing for training. If elastic ever becomes part of a differentiable
  computation graph, it would then provide no gradient (previously: the custom
  numpy backward) — flagged for completeness.

### Verification (authoritative before/after)

1. Deploy Fix 1 + Fix 2; re-run the same `train-model-niod-pseudo.sh` (same
   lists, same flags).
2. Watch the existing instrumentation line
   (`src/model/custom_callback.py:274`):
   `Epoch N memory - GPU0: … | RSS: …MB | threads: …`. Expect the per-epoch RSS
   delta to drop from +4.8–6.4 GB to ≤ ~1 GB (one-time ramp) from epoch 0→1 on.
3. Optional pre-check (minutes, CPU-only): re-run the 30k-element decode bench
   below (`CASE=decode_py` vs `CASE=decode_np`).
4. If growth continues: ablate one factor at a time (one epoch is enough to
   read the rate): (a) `--aug_elastic_transform` off (isolates Fix 2's op),
   (b) Fix 1 only (isolates Fix 1's op). Residual growth then points at the
   fit loop / allocator at production scale — see "Not fixed" #4.

Benchmark used for the numbers in this report (run with the conda env python,
env var `CASE=decode_py|decode_np`; writes nothing):

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["MALLOC_ARENA_MAX"] = "2"
import io, gc, time
import numpy as np, psutil
import tensorflow as tf
from PIL import Image

CASE = os.environ["CASE"]
N, EPOCHS, POOL = 6000, 5, 200

def make_png(w, h=64, seed=0):
    arr = (np.random.default_rng(seed).random((h, w)) * 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(arr, "L").save(buf, format="PNG")
    return buf.getvalue()

rng = np.random.default_rng(42)
pool = [make_png(int(w), seed=i)
        for i, w in enumerate(np.sort(rng.integers(400, 2500, size=POOL)))]
bytes_list = (pool * ((N + POOL - 1) // POOL))[:N]
proc = psutil.Process()
rss = lambda: proc.memory_info().rss / 1e6

def decode_pyfunc(b):                      # current code (tf.py_function)
    def _py(image_bytes, channels, expand_animations):
        if isinstance(channels, tf.Tensor): channels = int(channels.numpy())
        if isinstance(expand_animations, tf.Tensor):
            expand_animations = bool(expand_animations.numpy())
        try:
            image = tf.io.decode_image(image_bytes, channels=channels,
                                       expand_animations=expand_animations)
        except tf.errors.InvalidArgumentError:
            image = tf.zeros([64, 64, channels], dtype=tf.uint8)
        return image
    return tf.py_function(_py, [b, 1, False], Tout=tf.uint8)

def decode_npfunc(b):                       # proposed code (tf.numpy_function)
    def _py(image_bytes, channels, expand_animations):
        bts = image_bytes.item() if isinstance(image_bytes, np.ndarray) else image_bytes
        try:
            image = tf.io.decode_image(bts, channels=int(channels),
                                       expand_animations=bool(expand_animations))
        except tf.errors.InvalidArgumentError:
            image = tf.zeros([64, 64, int(channels)], dtype=tf.uint8)
        return image.numpy()
    return tf.numpy_function(_py, [b, 1, False], Tout=tf.uint8)

decode = decode_pyfunc if CASE == "decode_py" else decode_npfunc

@tf.function
def process(b):
    img = decode(b)
    img.set_shape([None, None, 1])
    return tf.cast(img, tf.float32) / 255.0

nbatch = N // 8
ds = (tf.data.Dataset.from_tensor_slices(bytes_list)
      .map(process, num_parallel_calls=tf.data.AUTOTUNE)
      .padded_batch(8, padded_shapes=[None, None, 1],
                    padding_values=tf.constant(-10, dtype=tf.float32))
      .repeat(EPOCHS))
it = iter(ds)
for _ in range(2): next(it)                 # warmup
gc.collect(); rss0 = prev = rss(); t0 = time.time()
for ep in range(1, EPOCHS + 1):
    for _ in range(nbatch - (2 if ep == 1 else 0)): next(it)
    gc.collect(); r = rss()
    print(f"[{CASE}] ep{ep}: el~{ep*N} rss={r:.1f}MB eD={r-prev:+.1f} "
          f"tD={r-rss0:+.1f} t={time.time()-t0:.0f}s", flush=True)
    prev = r
```

Measured results of this analysis (CPU, TF 2.21.0, Keras 3.12.3):

| Case | Elements | One-time ramp | Per-epoch deltas after ramp | Steady-state growth |
|---|---|---|---|---|
| decode via `py_function` (current) | 30,000 | +102.8 MB | +3.2 / +6.3 / −8.3 / −0.1 MB | flat (1352–1362 MB) |
| decode via `numpy_function` (fixed) | 30,000 | +107.5 MB | +0.0 / +7.9 / +1.1 / +8.6 MB | flat (1361–1379 MB) |
| mini end-to-end fit (py_function pipeline + small CNN + `train_on_batch`, 400 steps / 2 epochs) | 3,200 | +442.3 MB (first 100 steps) | +53.0 / +3.2 / +5.2 MB per 100 steps | flat (~1250 MB) |
| **production (log)** | **2,713,761/epoch** | — | **+6,440 / +5,510 / +4,849 MB per epoch** | **sustained** |

Interpretation: neither op shows a measurable sustained per-call leak at
≤30k-element scale (±10 MB noise floor); the production signal only appears at
2.71M samples/epoch, consistent with the upstream reports (per-call magnitude
varies with build/payload). The mini end-to-end fit additionally rules out a
visible per-step leak in the Keras 3.12.3 `train_on_batch` loop at 400-step
scale.

## Not fixed

1. **One-time ~42 GB baseline at end of epoch 0** — bounded, not a per-epoch
   leak, so out of scope, but the constituents (estimates): 3×2,713,761 Python
   strings in `DataManager.raw_data` (`src/data/manager.py:89-95`) ~1 GB; the
   `list(zip(...))` at `manager.py:518-520` + `shuffle(buffer_size=len(files))`
   (`manager.py:524-525`) ~1–2.5 GB (constant per epoch); TF/CUDA runtime +
   model/optimizer ~3–5 GB; measured one-time pipeline/model/allocator ramp
   ~100–500 MB. Trimming is a separate project (e.g. drop the Python string
   lists after dataset construction — but `raw_data` also backs the
   evaluation helpers `get_filename`/`get_ground_truth`
   (`manager.py:477-483`), so it is not a one-liner).
2. **Progress bar writes ~98 MB to the log file per epoch** (one ~98 MB log
   line per epoch; the 507 MB log covers ~3.5 epochs;
   `verbose=config["training_verbosity_mode"]` = "auto" → 1,
   `src/modes/training.py:94`). Disk bloat, not RSS. Optional: set
   `training_verbosity_mode` to 0 for file-logged runs (changes log content
   only; no effect on training).
3. **The pinned `elasticdeform` git dep** (`requirements.txt:9`) — its `tf.py`
   wrapper uses `py_function`; fixed at the call site (Fix 2) instead of
   patching the library, so no new dependency and no dependency change. If the
   upstream ever fixes `elasticdeform.tf`, Fix 2 remains valid (it simply
   stops using the wrapper).
4. **Per-step fit-loop leak hypothesis** (the ~14–19 KB/step arithmetic) — not
   reproduced in the 400-step mini e2e fit (flat after warmup); no upstream
   report for Keras 3.12.3 / TF 2.21 training loops. If per-epoch RSS growth
   continues after Fix 1+2, next steps: the ablation sequence in
   "Verification" #4, then sample RSS every 10k steps inside a production
   epoch (e.g. in `on_train_batch_end`) to distinguish per-sample vs
   per-step vs per-epoch growth.
5. **Frontend / JavaScript checklist** — N/A: no JS/TS frontend exists in the
   repo (verified: no `.js/.ts/.jsx/.tsx/.vue/.html` outside `.venv/`).
6. **API service and tools findings** — out of scope for this report; see
   `plans/MEMORY-RESULTS-2026-09-24.md` (status ledger, `Predicted` queue, API
   width cap, unclosed matplotlib figures, HTML report builder).
7. **`BinarizeLayer`** (`src/data/augment_layers.py:405`) — already uses
   `tf.numpy_function` (the safe kernel); disabled in this run
   (`aug_binarize_*: false`). No change; note that enabling binarization adds
   a per-sample numpy_function call, which is fine.

## Assumptions

1. The OOM run in `niod-pseudo-2026-09-22-augmented.log` (started 22/09 14:37)
   contained the full changeset of commit `ce0a702` ("improve memory usage") —
   evidenced by it printing the `Epoch N memory` lines introduced in that
   commit, and by the run config showing `width: 8192` with
   `MALLOC_ARENA_MAX=2` set in the script. The save-queue bound and width cap
   were therefore already in place when the growth was observed; this report
   addresses the residual growth.
2. Fix 2 is behavior-preserving because the augmentation model is only used in
   the tf.data pipeline (`src/data/loader.py:113-119`) and the one-shot
   `visualize_augments` — gradients never flow through it, so the dead
   `custom_gradient` backward of `etf.deform_grid` is never executed; the
   replacement runs the identical numpy forward with identical parameters.
3. Fix 1 preserves corrupt-image behavior exactly (same `tf.io.decode_image`,
   same `InvalidArgumentError` → 64×64-zero fallback, same uint8 `Tout`).
4. Per-call leak magnitude varies with TF build/payload; scratch benchmarks
   (≤30k elements, ≤400 steps, CPU) sit below the production signal (±10 MB
   noise floor vs +4.8–6.4 GB/epoch in production), so the small-scale "after"
   numbers cannot prove the fix on their own — the production run's own
   per-epoch RSS log line is the authoritative before/after.
5. `MALLOC_ARENA_MAX=2` is kept (already in `train-model-niod-pseudo.sh`): it
   mitigates glibc arena fragmentation but does not fix a true per-call leak.
6. Per the task, no repository code was modified during this analysis; all
   fixes are specified with code in this report. The report is a new file
   alongside (not a replacement for) `plans/MEMORY-RESULTS-2026-09-24.md`.
7. Per-epoch deltas were taken between consecutive `on_epoch_end` readings;
   the first epoch's delta includes one-time allocations (warmup), which is
   why it is slightly larger (+6.4 GB vs ~5 GB).
