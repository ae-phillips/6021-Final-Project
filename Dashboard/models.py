"""Model code for the dashboard.

Each function reproduces the final model from one of the project
notebooks, using the same data, features, settings and random seeds,
and returns plain results (numbers and tables) for app.py to plot.

- run_linear():     02_Models_No_Regularization/Sleep_LR_V1_lasso.ipynb
- run_knn():        06_Clustering/knn.ipynb
- run_clustering(): 06_Clustering/hierarchical_clustering.ipynb
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, lasso_path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICALS = [
    "gender",
    "occupation_status",
    "country_region",
    "primary_device_used_at_night",
    "bedtime_routine_type",
]

# Sleep outcomes left out of both models' inputs
OUTCOMES = ["sleep_quality_category", "sleep_quality_score", "weekly_sleep_debt_hours"]

QUALITY_ORDER = ["Poor", "Fair", "Good"]

BINARIES = [
    "uses_night_mode",
    "keeps_phone_in_bedroom",
    "consumes_negative_news_content",
    "uses_sleep_tracking_app",
    "doomscroller",
]


def pretty_feature(name):
    """Turn a pipeline feature name into a readable label.

    'num__bedtime_screen_time_minutes' -> 'Bedtime Screen Time Minutes'
    'cat__country_region_India'        -> 'Country Region: India'
    """
    name = name.split("__", 1)[-1]
    for cat in CATEGORICALS:
        if name.startswith(cat + "_"):
            level = name[len(cat) + 1:]
            return f"{cat.replace('_', ' ').title()}: {level}"
    return name.replace("_", " ").title()


# ==================================================
# LINEAR REGRESSION (NO REGULARIZATION AND LASSO)
# ==================================================

def _regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def run_linear(sleep):
    """Predict sleep_hours_per_night with plain and Lasso linear regression."""
    data = sleep.drop(columns=["weekly_sleep_debt_hours", "sleep_quality_score",
                               "daytime_fatigue_score", "sleep_quality_category"])

    y = data["sleep_hours_per_night"]
    X = data.drop(columns="sleep_hours_per_night")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=12)

    numerics = [c for c in X.columns if c not in CATEGORICALS + BINARIES]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numerics),
        ("bin", "passthrough", BINARIES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="warn",
                              sparse_output=False), CATEGORICALS),
    ])

    results = {"n_train": len(X_train), "n_test": len(X_test)}

    for key, regressor in [("ols", LinearRegression()),
                           ("lasso", LassoCV(cv=5, random_state=12))]:
        model = Pipeline([("transformers", clone(preprocessor)),
                          ("regressor", regressor)])
        model.fit(X_train, y_train)

        y_test_pred = model.predict(X_test)
        names = model["transformers"].get_feature_names_out()

        results[key] = {
            "train": _regression_metrics(y_train, model.predict(X_train)),
            "test": _regression_metrics(y_test, y_test_pred),
            "predictions": pd.DataFrame({"actual": y_test.to_numpy(),
                                         "predicted": y_test_pred}),
            "coefs": pd.DataFrame({
                "feature": [pretty_feature(n) for n in names],
                "coef": model["regressor"].coef_,
            }),
            "n_features": len(names),
        }

        if key == "lasso":
            lasso = model["regressor"]
            results[key]["alpha"] = lasso.alpha_
            results[key]["n_kept"] = int(np.sum(lasso.coef_ != 0))
            results[key]["cv_curve"] = pd.DataFrame({
                "alpha": lasso.alphas_,
                "mse_mean": lasso.mse_path_.mean(axis=1),
                "mse_std": lasso.mse_path_.std(axis=1),
            })

            # Coefficient paths: how each coefficient shrinks as alpha grows
            Xt = model["transformers"].transform(X_train)
            Xt_c = Xt - Xt.mean(axis=0)
            y_c = y_train - y_train.mean()
            alphas, paths, _ = lasso_path(Xt_c, y_c, alphas=lasso.alphas_)
            results[key]["paths"] = pd.DataFrame(
                paths.T, columns=[pretty_feature(n) for n in names]
            ).assign(alpha=alphas)

    return results


# ==================================================
# KNN
# ==================================================

def _knn_search(X_train, y_train, numerics, categoricals):
    """Grid-search k and weighting with 5-fold CV, as in the notebook."""
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numerics),
    ]
    if categoricals:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categoricals))

    pipe = Pipeline([("prep", ColumnTransformer(transformers)),
                     ("knn", KNeighborsClassifier())])

    param_grid = {"knn__n_neighbors": list(range(1, 152, 2)),
                  "knn__weights": ["uniform", "distance"]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=6021)

    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid


def run_knn(sleep):
    """Predict sleep_quality_category with KNN."""
    y = sleep["sleep_quality_category"]
    X = sleep.drop(columns=OUTCOMES)
    numerics = [c for c in X.columns if c not in CATEGORICALS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=12)

    grid = _knn_search(X_train, y_train, numerics, CATEGORICALS)
    y_pred = grid.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    cv_curve = (
        pd.DataFrame(grid.cv_results_)
        [["param_knn__n_neighbors", "param_knn__weights", "mean_test_score"]]
        .rename(columns={"param_knn__n_neighbors": "k",
                         "param_knn__weights": "weights",
                         "mean_test_score": "cv_accuracy"})
    )
    cv_curve["k"] = cv_curve["k"].astype(int)

    recall = pd.Series(
        recall_score(y_test, y_pred, labels=QUALITY_ORDER, average=None),
        index=QUALITY_ORDER,
    )

    # Same search without the text categoricals
    grid_num = _knn_search(X_train, y_train, numerics, [])

    return {
        "best_k": grid.best_params_["knn__n_neighbors"],
        "best_weights": grid.best_params_["knn__weights"],
        "cv_accuracy": grid.best_score_,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "baseline_accuracy": baseline.score(X_test, y_test),
        "numeric_only_test_accuracy": grid_num.score(X_test, y_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "cv_curve": cv_curve,
        "confusion": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=QUALITY_ORDER),
            index=QUALITY_ORDER, columns=QUALITY_ORDER,
        ),
        "recall": recall,
    }


# ==================================================
# HIERARCHICAL CLUSTERING
# ==================================================

def run_clustering(sleep):
    """Gower distance + complete linkage, cut into 2 clusters."""
    data = sleep.drop(columns=OUTCOMES).copy()
    for c in ["caffeine_intake_mg_per_day", "exercise_minutes_per_day"]:
        data[c] = data[c].fillna(data[c].median())

    numerics = [c for c in data.columns if c not in CATEGORICALS]

    # Gower distance: range-scaled Manhattan for numbers,
    # mismatch count for categories, averaged over all variables
    numbers = data[numerics]
    numbers_scaled = (numbers - numbers.min()) / (numbers.max() - numbers.min()).replace(0, 1)
    d_num = pdist(numbers_scaled.to_numpy(), metric="cityblock")

    codes = data[CATEGORICALS].apply(lambda x: x.astype("category").cat.codes).to_numpy()
    d_cat = pdist(codes, metric="hamming") * len(CATEGORICALS)

    D = (d_num + d_cat) / (len(numerics) + len(CATEGORICALS))
    D_square = squareform(D)

    Z = linkage(D, method="complete")

    # Silhouette for K = 2..10
    silhouettes = []
    for k in range(2, 11):
        groups_k = cut_tree(Z, n_clusters=[k]).ravel()
        silhouettes.append({"K": k,
                            "silhouette": silhouette_score(D_square, groups_k, metric="precomputed")})
    silhouettes = pd.DataFrame(silhouettes)

    clusters = fcluster(Z, t=2, criterion="maxclust")
    data["cluster"] = clusters

    # How far apart the clusters are on each variable,
    # in standard deviations (cluster 2 minus cluster 1)
    profile = data.groupby("cluster")[numerics].mean().T
    profile["std_diff"] = (profile[2] - profile[1]) / data[numerics].std()
    profile = profile.reindex(profile["std_diff"].abs().sort_values(ascending=False).index)

    # Truncated dendrogram coordinates (top 30 branches) for plotting
    dendro = dendrogram(Z, truncate_mode="lastp", p=30, no_plot=True)

    outcomes = sleep[OUTCOMES].copy()
    outcomes["cluster"] = clusters
    quality_by_cluster = (
        pd.crosstab(outcomes["cluster"], outcomes["sleep_quality_category"], normalize="index")
        [QUALITY_ORDER]
    )

    return {
        "data": data,
        "numerics": numerics,
        "sizes": pd.Series(clusters).value_counts().sort_index(),
        "silhouette": silhouette_score(D_square, clusters, metric="precomputed"),
        "silhouettes": silhouettes,
        "profile": profile,
        "dendro_icoord": dendro["icoord"],
        "dendro_dcoord": dendro["dcoord"],
        "quality_by_cluster": quality_by_cluster,
        "outcome_means": outcomes.groupby("cluster")[["sleep_quality_score",
                                                      "weekly_sleep_debt_hours"]].mean(),
    }
