import numpy as np

def iterative_polynomial_denoising(raw_ratings, opponent_strength, degree=6, iterations=3):
    """
    Filters external opponent-strength bias from raw performance time-series
    using iterative polynomial curve fitting.
    """
    adjusted = np.array(raw_ratings, dtype=float)
    opp = np.array(opponent_strength, dtype=float)

    for _ in range(iterations):
        coeffs = np.polyfit(opp, adjusted, deg=degree)
        expected_baseline = np.polyval(coeffs, opp)
        mean_level = np.mean(adjusted)
        adjusted = raw_ratings - (expected_baseline - mean_level)

    return adjusted

def ridge_regression_cv(X, y, lambdas=(1.0, 10.0, 50.0, 150.0), k_folds=5):
    """
    Trains an L2-regularized linear model with Z-score standardization
    and k-fold cross-validation to select optimal regularization strength.
    """
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd[sd < 1e-8] = 1.0
    Xz = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    folds = np.array_split(np.arange(len(y)), k_folds)
    best_lam, best_mae = lambdas[0], float("inf")

    for lam in lambdas:
        fold_maes = []
        for i in range(k_folds):
            val_idx = folds[i]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != i])
            reg = lam * np.eye(Xz.shape[1])
            reg[0, 0] = 0.0
            w = np.linalg.solve(Xz[tr_idx].T @ Xz[tr_idx] + reg, Xz[tr_idx].T @ y[tr_idx])
            preds = Xz[val_idx] @ w
            fold_maes.append(float(np.mean(np.abs(y[val_idx] - preds))))
        avg_mae = float(np.mean(fold_maes))
        if avg_mae < best_mae:
            best_mae, best_lam = avg_mae, lam

    reg = best_lam * np.eye(Xz.shape[1])
    reg[0, 0] = 0.0
    w_final = np.linalg.solve(Xz.T @ Xz + reg, Xz.T @ y)
    return w_final, best_lam, best_mae

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X_demo = rng.normal(size=(500, 12))
    true_w = rng.uniform(-0.3, 0.3, size=12)
    y_demo = 7.0 + X_demo @ true_w + rng.normal(0, 0.1, size=500)

    weights, opt_lambda, cv_mae = ridge_regression_cv(X_demo, y_demo)
    print(f"Optimal Lambda: {opt_lambda} | 5-Fold CV MAE: {cv_mae:.4f}")
