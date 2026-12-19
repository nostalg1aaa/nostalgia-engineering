"""Train a small mass estimator, then evaluate it in a separate tracking trial."""

import numpy as np

DT, L, G, B = 0.005, 0.3, 9.81, 0.15
FEATURES = (
    "applied impulse",
    "integral of velocity",
    "change in velocity",
    "integral of sin(angle)",
)


def trial(mass, target, compensation, steps):
    """Same dynamics and gains as main.c, starting at the target step."""
    angle = np.zeros_like(mass, dtype=float)
    speed = np.zeros_like(angle)
    records = []
    for _ in range(steps):
        pd = 12 * (target - angle) - 2 * speed
        torque = np.clip(pd + compensation * G * L * np.sin(angle), -5.0, 5.0)
        records.append((angle, speed, torque))
        acceleration = (torque - B * speed - mass * G * L * np.sin(angle)) / (
            mass * L**2
        )
        speed = speed + DT * acceleration
        angle = angle + DT * speed
    return np.array(records), speed


def signals(mass, target, rng, noise=True):
    """The controller uses exact state. Noise affects the estimator's logs only."""
    logs, last = trial(mass, target, 0.0, 80)
    angle, speed, torque = logs.transpose(1, 0, 2)
    if noise:
        angle += rng.normal(0, 0.002, angle.shape)
        speed += rng.normal(0, 0.02, speed.shape)
        torque += rng.normal(0, 0.05, torque.shape)
        last += rng.normal(0, 0.02, last.shape)
    return np.column_stack(
        [
            DT * torque.sum(0),
            DT * speed.sum(0),
            last - speed[0],
            DT * np.sin(angle).sum(0),
        ]
    )


def physics(x):
    impulse, travel, delta, gravity = x.T
    excitation = L**2 * delta + G * L * gravity
    if np.any(np.abs(excitation) < 1e-6):
        raise ValueError("Mass cannot be estimated without sufficient excitation")
    return (impulse - B * travel) / excitation


def dataset(seed, count, low, high):
    rng = np.random.default_rng(seed)
    mass = rng.uniform(low, high, count)
    target = np.deg2rad(rng.uniform(15, 40, count))
    return signals(mass, target, rng), mass


def train(x, y, seed=12):
    """Full-batch Adam on MSE with one 16-unit tanh layer."""
    mu, sd = x.mean(0), x.std(0)
    center, scale = y.mean(), y.std()
    z = (x - mu) / sd
    rng = np.random.default_rng(seed)
    params = [
        rng.normal(0, 0.4, (x.shape[1], 16)),
        np.zeros(16),
        rng.normal(0, 0.25, 16),
        np.zeros(1),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    w, b, c, d = params
    for step in range(1, 801):
        hidden = np.tanh(z @ w + b)
        err = hidden @ c + d - (y - center) / scale
        grad = 2 * err / len(y)
        back = grad[:, None] * c * (1 - hidden**2)
        grads = [z.T @ back, back.sum(0), hidden.T @ grad, grad.sum(keepdims=True)]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= (
                0.015
                * (m[i] / (1 - 0.9**step))
                / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
            )

    def predict(features):
        return center + scale * (np.tanh(((features - mu) / sd) @ w + b) @ c + d)

    return predict


def tracking(mass, estimate):
    """New 30-degree step, reset to rest. Evaluate the last 200 samples."""
    desired = np.deg2rad(30.0)
    history, _ = trial(mass, desired, estimate, 900)
    return np.abs(np.rad2deg(desired - history[-200:, 0])).mean()


def experiment():
    x, y = dataset(101, 1024, 0.7, 1.5)
    models = [train(x, y, seed) for seed in range(12, 17)]
    weights = np.linalg.lstsq(np.column_stack([x, np.ones(len(y))]), y, rcond=None)[0]
    for label, seed, lo, hi in [
        ("in-range", 202, 0.7, 1.5),
        ("heavier", 303, 1.55, 2.0),
    ]:
        test, truth = dataset(seed, 256, lo, hi)
        predictions = {
            "fixed": np.ones_like(truth),
            "linear": test @ weights[:-1] + weights[-1],
            "physics": physics(test),
        }
        predictions.update(
            {f"MLP-{i}": model(test) for i, model in enumerate(models, 12)}
        )
        for pred in predictions.values():
            if not np.isfinite(pred).all():
                raise ArithmeticError("Non-finite prediction")
        metrics = {
            k: (np.mean(np.abs(pred - truth)), tracking(truth, pred))
            for k, pred in predictions.items()
        }
        for method in ("fixed", "linear", "physics"):
            yield label, method, *metrics[method]
        mlp = np.array([v for k, v in metrics.items() if k.startswith("MLP-")])
        yield label, "MLP-mean", *mlp.mean(0)
        yield label, "MLP-sd", *mlp.std(0, ddof=1)


if __name__ == "__main__":
    print("Mass band    estimator   mass MAE (kg)   tracking MAE (deg)")
    for band, name, error, angle in experiment():
        print(f"{band:12s} {name:9s} {error:14.6f} {angle:20.6f}")
