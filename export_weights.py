"""Export trained Stable-Baselines3 PPO policy weights to lightweight NumPy .npz files."""

from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO

MODES = ("shaped", "naive_hover", "sparse")
MODELS_DIR = Path("models")
OUTPUT_DIR = Path("backend") / "models_web"


def extract_mlp_weights(model: PPO) -> dict[str, np.ndarray]:
    """Extract policy_net hidden Linear layers (with Tanh) and action_net weights."""
    policy = model.policy
    layers_w: list[np.ndarray] = []
    layers_b: list[np.ndarray] = []

    for module in policy.mlp_extractor.policy_net:
        if isinstance(module, torch.nn.Linear):
            layers_w.append(module.weight.detach().cpu().numpy().astype(np.float32))
            layers_b.append(module.bias.detach().cpu().numpy().astype(np.float32))
        elif not isinstance(module, torch.nn.Tanh):
            raise ValueError(f"Unsupported activation/module in policy_net: {type(module).__name__}")

    if not layers_w:
        raise ValueError("No Linear layers found in policy.mlp_extractor.policy_net")

    action_w = policy.action_net.weight.detach().cpu().numpy().astype(np.float32)
    action_b = policy.action_net.bias.detach().cpu().numpy().astype(np.float32)

    payload: dict[str, np.ndarray] = {
        "n_hidden": np.array(len(layers_w), dtype=np.int32),
        "action_w": action_w,
        "action_b": action_b,
    }
    for idx, (w, b) in enumerate(zip(layers_w, layers_b)):
        payload[f"hidden_w_{idx}"] = w
        payload[f"hidden_b_{idx}"] = b
    return payload


def numpy_forward(obs: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Run pure-NumPy MLP forward pass: returns (action_probs, last_hidden_activations)."""
    h = np.asarray(obs, dtype=np.float32)
    n_hidden = int(weights["n_hidden"])
    for idx in range(n_hidden):
        w = weights[f"hidden_w_{idx}"]
        b = weights[f"hidden_b_{idx}"]
        h = np.tanh(h @ w.T + b)

    logits = h @ weights["action_w"].T + weights["action_b"]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return probs, h


def verify_against_pytorch(model: PPO, npz_path: Path, tol: float = 1e-5) -> float:
    """Verify NumPy forward pass matches PyTorch policy output within `tol`."""
    loaded = dict(np.load(npz_path))
    rng = np.random.default_rng(12345)
    test_obs = np.vstack([
        np.zeros((1, 8), dtype=np.float32),
        rng.uniform(-1.5, 1.5, size=(32, 8)).astype(np.float32),
    ])

    max_diff = 0.0
    for obs in test_obs:
        np_probs, _ = numpy_forward(obs, loaded)
        with torch.no_grad():
            obs_t, _ = model.policy.obs_to_tensor(obs)
            dist = model.policy.get_distribution(obs_t)
            pt_probs = dist.distribution.probs.cpu().numpy()[0]

        diff = float(np.max(np.abs(np_probs - pt_probs)))
        max_diff = max(max_diff, diff)
        assert diff < tol, f"Mismatch for {npz_path}: max_diff={diff:.3e} >= {tol:.1e}"

        pt_act, _ = model.predict(obs, deterministic=True)
        np_act = int(np.argmax(np_probs))
        assert np_act == int(pt_act), f"Action mismatch: numpy={np_act} vs torch={int(pt_act)}"

    return max_diff


def find_model_path(mode: str) -> Path | None:
    """Return best_model.zip or final_model.zip for `mode`, or None if absent."""
    mode_dir = MODELS_DIR / mode
    for fname in ("best_model.zip", "final_model.zip"):
        candidate = mode_dir / fname
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exported = 0

    for mode in MODES:
        model_path = find_model_path(mode)
        if model_path is None:
            print(f"[SKIP] No trained model found for mode '{mode}' in {MODELS_DIR / mode}")
            continue

        print(f"[LOAD] {mode}: {model_path}")
        model = PPO.load(model_path, device="cpu")
        weights = extract_mlp_weights(model)

        out_path = OUTPUT_DIR / f"{mode}.npz"
        np.savez_compressed(out_path, **weights)
        max_diff = verify_against_pytorch(model, out_path, tol=1e-5)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[OK]   Exported {out_path} ({size_kb:.1f} KB) | max prob diff = {max_diff:.2e}")
        exported += 1

    if exported == 0:
        raise SystemExit("No models were found to export.")
    print(f"Done. Exported {exported} policy file(s) to {OUTPUT_DIR}/.")


if __name__ == "__main__":
    main()
