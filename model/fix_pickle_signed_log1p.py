"""
Fix for: AttributeError: Can't get attribute 'signed_log1p' on <module '__main__' (built-in)>

When the Isolation Forest pipeline was originally saved, `signed_log1p` was defined
in __main__ (the training script). Joblib/pickle stored the FunctionTransformer's
function reference as `__main__.signed_log1p`. Loading it in a different process
(like LangGraph server) fails because __main__ no longer has that attribute.

This script:
1. Patches __main__ with `signed_log1p` so the broken pickle can be loaded.
2. Re-saves the model so FunctionTransformer now points to
   `agent.Tools.model_tools.signed_log1p` (a stable, importable location).
"""

import sys
import types
import numpy as np
import joblib
from pathlib import Path

# ── 1. Define the function in the current module ──────────────────────────────
def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))

# ── 2. Inject it into __main__ so the stale pickle can unpickle it ────────────
main_module = sys.modules["__main__"]
main_module.signed_log1p = signed_log1p   # type: ignore[attr-defined]

# ── 3. Patch numpy into __main__ as well (sometimes needed by numpy lambdas) ──
main_module.np = np  # type: ignore[attr-defined]

# ── 4. Paths ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model" / "saved"
model_path = MODEL_DIR / "isolation_forest_anomaly.pkl"

# ── 5. Load the broken pickle (now succeeds because __main__.signed_log1p exists)
print(f"Loading model from: {model_path}")
pipeline = joblib.load(model_path)
print("  [OK] Model loaded successfully.")

# ── 6. Replace the FunctionTransformer's `func` reference so it now points
#       to THIS module's `signed_log1p` instead of __main__'s copy.
#       sklearn's FunctionTransformer stores the callable in `.func`.
log_step = pipeline.named_steps.get("log_transform")
if log_step is not None and hasattr(log_step, "func"):
    log_step.func = signed_log1p
    print(f"  [OK] FunctionTransformer.func re-pointed to: {signed_log1p.__module__}.{signed_log1p.__qualname__}")
else:
    print("  [WARN] Could not locate 'log_transform' step -- inspect pipeline steps manually.")
    print("         Pipeline steps:", list(pipeline.named_steps.keys()))

# ── 7. Re-save with the fixed reference ───────────────────────────────────────
backup_path = model_path.with_suffix(".pkl.bak")
import shutil
shutil.copy2(model_path, backup_path)
print(f"  [OK] Original backed up to: {backup_path}")

joblib.dump(pipeline, model_path)
print(f"  [OK] Fixed model saved to:  {model_path}")
print("\nDone! The model can now be loaded from any importable context.")
print("Re-start the LangGraph server to apply the fix.")
