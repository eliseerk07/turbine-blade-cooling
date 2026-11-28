import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

# data[M] = (x_over_w, eta) arrays from Appendix C, for M in 0.5, 1.0, 1.5, 2.5
def features(x, M, physics):
    cols = [x, np.full_like(x, M)]
    if physics:
        cols.append(np.log1p(x / M))        # slot film scaling: eta depends on x / (M w)
    return np.column_stack(cols)

def test(data, train_Ms, test_M, physics):
    X = np.vstack([features(data[m][0], m, physics) for m in train_Ms])
    y = np.concatenate([data[m][1] for m in train_Ms])
    model = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0)
    model.fit(X, y)
    x, eta = data[test_M]
    return np.mean(np.abs(model.predict(features(x, test_M, physics)) - eta))

# inside the training range:  test(data, [0.5, 1.0, 2.5], 1.5, physics=True)
# outside the training range: test(data, [0.5, 1.0, 1.5], 2.5, physics=True)
