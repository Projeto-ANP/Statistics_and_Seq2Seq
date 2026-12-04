import argparse
import os
import time
from all_functions import *
from datetime import datetime
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error as mape
import multiprocessing
import traceback
from sklearn.svm import SVR
from sklearn.svm import LinearSVR
from catboost import CatBoostRegressor
import optuna
from sklearn.linear_model import Ridge, RidgeCV

# from cisia.datasets import DatasetLoader
from streamfuels.datasets import DatasetLoader
from tsml.feature_based import FPCARegressor

warnings.filterwarnings("ignore")

date_only_freqs = {"D"}
def print_log(message):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{current_time}] {message}")


def parse_bool(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y", "t"}:
        return True
    if value in {"false", "0", "no", "n", "f"}:
        return False

    raise argparse.ArgumentTypeError(
        f"Valor booleano inválido: {value}. Use True/False."
    )


def objective_optuna(trial):
    global X_train_v, y_train_v, X_test_v
    global train_original, test_val
    global regr, format_v, horizon
    global representation, wavelet, level
    global use_image_recursive, only_features_optuna, freq_optuna

    if regr == "xgb":
        param = {
            "learning_rate": trial.suggest_categorical(
                "learning_rate", [0.2, 0.3, 0.4]
            ),
            "subsample": trial.suggest_categorical("subsample", [0.7, 0.8, 0.9]),
            "n_estimators": trial.suggest_categorical(
                "n_estimators", [50, 100, 150, 200]
            ),
            "random_state": 42,
        }
        model = xgboost.XGBRegressor(**param)

    elif regr == "rf":
        param = {
            "n_estimators": trial.suggest_categorical(
                "n_estimators", [50, 100, 150, 200]
            ),
            "random_state": 42,
        }
        model = RandomForestRegressor(**param)

    elif regr == "knn":
        param = {
            "n_neighbors": trial.suggest_categorical("n_neighbors", [1, 3, 5, 7, 9])
        }
        model = KNeighborsRegressor(**param)

    elif regr == "svr":
        param = {
            "kernel": trial.suggest_categorical("kernel", ["rbf"]),
            "C": trial.suggest_categorical("C", [0.1, 1, 10]),
            "gamma": trial.suggest_categorical(
                "gamma", [0.0001, 0.001, 0.005, 0.1, 1, 3, 5]
            ),
            "epsilon": trial.suggest_categorical("epsilon", [0.1, 0.2, 0.5, 0.3]),
            # 'random_state': 42
        }
        model = SVR(**param)
        
    elif regr == "linear_svr":
        param = {
                "C": trial.suggest_float("C", 1e-4, 100.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 1e-5, 1.0, log=True),
                "loss": trial.suggest_categorical("loss", ["epsilon_insensitive", "squared_epsilon_insensitive"]),
                "tol": trial.suggest_float("tol", 1e-5, 1e-1, log=True),
                "max_iter": 5000,          # Recomendado aumentar para garantir convergência
                "random_state": 42         # Reprodutibilidade
            }
        model = LinearSVR(**param)

    elif regr == "catboost":
        param = {
            "iterations": trial.suggest_categorical("iterations", [100, 200, 500]),
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.05), 
            "depth": trial.suggest_int("depth", 4, 8),
            
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 5.0, 20.0),
            "loss_function": "MAE",
            "random_state": 42,
            "verbose": 0,

            "leaf_estimation_backtracking": "AnyImprovement",
            "leaf_estimation_iterations": 1,
            "bootstrap_type": "Bernoulli",
            "subsample": trial.suggest_float("subsample", 0.5, 0.8),
            "early_stopping_rounds": 20 
        }
        model = CatBoostRegressor(**param)

    else:
        raise ValueError(f"MODELO {regr} nao existe")

    try:
        if regr == "catboost":
            model.fit(X_train_v, y_train_v, verbose=0)
        else:
            model.fit(X_train_v, y_train_v)

        if use_image_recursive:
            predictions = recursive_step(
                X_test_v,
                train_original,
                model,
                horizon,
                horizon,
                format_v,
                representation,
                wavelet,
                level,
                only_features=only_features_optuna,
                freq=freq_optuna,
            )
            preds_real = pd.Series(predictions, index=test_val.index)
        else:
            predictions = recursive_multistep_forecasting(X_test_v, model, horizon)
            preds = pd.Series(predictions, index=test_val.index)
            preds_real = reverse_regressors(
                train_original, preds, window=horizon, format=format_v
            )

        mape_result = mape(test_val, preds_real)
    except Exception as e:
        print_log(f"Error: {format_v}")
        print_log("X_TRAIN\n")
        print_log(X_train_v)
        print_log("y_TRAIN\n")
        print_log(y_train_v)
        print(e)
        return float("inf")

    return mape_result


def checkFolder(pasta, arquivo, tipo):
    if not os.path.exists(pasta):
        return True

    caminho_arquivo = os.path.join(pasta, arquivo)
    try:
        if not os.path.exists(caminho_arquivo):
            return True

        df = pd.read_csv(caminho_arquivo, sep=";")

        if "test_range" not in df.columns:
            return True

        if tipo not in df["test_range"].values:
            print_log(f'Continuando... {tipo} em "{pasta}/{arquivo}".')
            return True
    except Exception as e:
        print_log(f"Erro em: {caminho_arquivo} | {e}")
    return False


def generate_experiment(caminho_arquivo, dataset_index, final_test, freq):
    try:
        if not os.path.exists(caminho_arquivo):
            print_log(f"Arquivo nao encontrado: {caminho_arquivo}")
            return True

        df = pd.read_csv(caminho_arquivo, sep=";")
        df = df[df["dataset_index"] == dataset_index]

        if "final_test" not in df.columns:
            print_log("Coluna 'final_test' nao encontrada no arquivo.")
            return True

        str_final_test = str(final_test)
        if freq in date_only_freqs:
            str_final_test = str(pd.Timestamp(final_test).date())
            
        if str_final_test not in df["final_test"].values:
            print_log(f'CHECK {final_test} != {df["final_test"].values} em "{caminho_arquivo}".')
            return True
    except Exception as e:
        print_log(f"Erro em: {caminho_arquivo} | {e}")
    return False


def find_best_parameter_optuna(
    train_x,
    test_x,
    train_y,
    train_v,
    test_v,
    format,
    use_recursive_image=False,
    only_features=False,
    freq=None,
    horizon_steps=None,
):
    global X_train_v
    global y_train_v
    global X_test_v
    global train_original
    global regr
    global test_val
    global format_v
    global use_image_recursive
    global only_features_optuna
    global freq_optuna
    global horizon

    if horizon_steps is not None:
        horizon = int(horizon_steps)

    X_train_v = train_x
    y_train_v = train_y
    X_test_v = test_x
    train_original = train_v
    test_val = test_v
    format_v = format
    use_image_recursive = use_recursive_image
    only_features_optuna = only_features
    freq_optuna = freq
    if regr == "ridge":
        return {"alphas": np.logspace(-3, 3, 10)}

    study = optuna.create_study(direction="minimize")
    n_trials = int(os.environ.get("TSF_N_TRIALS", "35"))
    study.optimize(objective_optuna, n_trials=n_trials)

    return study.best_params


train_tf_v = pd.Series()
train_v_real = pd.Series()
test_v_real = pd.Series()
test_v = pd.Series()
horizon = 12
window = 12
transformacao = "normal"
format_v = "sem"
regr = "SEM MODELO"
representation = "NONE"
level = -1
wavelet = "none"
use_image_recursive = False
only_features_optuna = False
freq_optuna = None


def run_tsf_image_series(args):
    (
        frequency,
        horizon,
        line,
        i,
        regressor,
        dataset,
        representation_tf,
        only_features,
    ) = args
    global regr
    global representation
    global wavelet
    global level
    representation = representation_tf
    # only_features =
    wavelet = "bior2.2"
    level = 2  # only DWT/SWT
    # horizon = 12
    window = horizon
    regr = regressor
    transformations = ["log"]
    chave = ""

    cols_serie = [
        "dataset_index",
        "horizon",
        "regressor",
        "mape",
        "pocid",
        "smape",
        "rmse",
        "msmape",
        "mae",
        "test",
        "predictions",
        "start_test",
        "final_test",
    ]

    # transform = "normal"
    # representation = ""
    # dataset = "ANP_MONTHLY"

    train_test_splits = []
    min_train_size = 36  # + (12 * 30)

    series_value = line["series_value"].tolist()
    start_timestamp = line["start_timestamp"]

    # freq = "M" if frequency == "monthly" else "Y"

    # index_series = pd.date_range(start=start_timestamp, periods=len(series_value), freq=freq)
    # series = pd.Series(series_value, index=index_series)

    freq_map = {
        "yearly": "Y",
        "monthly": "M",
        "weekly": "W",
        "daily": "D",
        "hourly": "H",
        "half_hourly": "30min",  # 30T
        "15min": "15min",
    }

    freq = freq_map.get(frequency)
    if freq is None:
        raise ValueError(f"Frequência desconhecida: {frequency}")

    index_series = pd.date_range(
        start=start_timestamp, periods=len(series_value), freq=freq
    )
    series = pd.Series(series_value, index=index_series)
    isProb = False

    aux_series = series
    max_k = int(os.environ.get("TSF_MAX_SPLITS", "4"))
    min_train_factor = 3

    qtd_series = horizon * max_k

    while qtd_series >= len(aux_series) or (len(aux_series) - qtd_series) < (
        horizon * min_train_factor
    ):
        qtd_series -= horizon
        if qtd_series < horizon:
            raise ValueError(
                "Série muito curta para satisfazer as condições com esse horizon."
            )

    min_train_size = len(aux_series) - qtd_series

    splits_realizados = 0
    while len(aux_series) >= min_train_size + horizon and splits_realizados < max_k:
        train, test = aux_series[:-horizon], aux_series[-horizon:]
        train_test_splits.append((train, test))
        aux_series = train
        splits_realizados += 1

    # aux_series = series
    # while len(aux_series) > horizon + min_train_size:
    #     train, test = aux_series[:-horizon], aux_series[-horizon:]
    #     train_test_splits.append((train, test))
    #     aux_series = train

    for train, test in train_test_splits:
        train_stl = train
        _, test_val = train_test_stats(train, horizon)
        if "noresid" in chave:
            print_log("----------- SEM RESIDUO NA SERIE ---------")
            transformer = STLTransformer(sp=12)
            stl = transformer.fit(train)
            train_stl = stl.seasonal_ + stl.trend_

        train_val, _ = train_test_stats(train_stl, horizon)
        start_train = train_stl.index.tolist()[0]
        final_train = train_stl.index.tolist()[-1]

        start_test = test.index.tolist()[0]
        final_test = test.index.tolist()[-1]

        train_range = f"{start_train}_{final_train}"
        test_range = f"{start_test}_{final_test}"

        for transform in transformations:
            # path_derivado = f'{results_file}/{derivado}/{transform}'
            # flag = checkFolder(path_derivado, f"transform_{uf}.csv", test_range)
            if only_features:
                representation_mod = f"ONLY_{representation}"
            else:
                representation_mod = representation
            exp_name = f"{representation_mod}_{regr}_{transform}"
            path_experiments = f"./timeseries/mestrado/resultados/{representation_mod}_{regr}/normal"
            path_csv = f"{path_experiments}/{dataset}.csv"
            os.makedirs(path_experiments, exist_ok=True)
            flag = True
            start_exp = time.perf_counter()
            flag = generate_experiment(path_csv, i, final_test, freq)
            if flag:
                train_tf = transform_regressors(train_stl, transform)
                train_tf_val = transform_regressors(train_val, format=transform)
                # try:
                data = rolling_window_image(
                    pd.concat([train_tf, pd.Series([0] * horizon, index=test.index)]),
                    window,
                    representation,
                    wavelet,
                    level,
                    only_features,
                )
                data = data.replace([np.inf, -np.inf], np.nan).dropna()
                if len(data) <= horizon:
                    print_log(
                        f"Dados insuficientes após limpeza (train) | dataset={dataset} | line={i} | transform={transform}"
                    )
                    continue
                X_train, X_test, y_train, _ = train_test_split(data, horizon)

                results_rg = {"alphas": np.logspace(-3, 3, 10)}
                # necessita fazer isso para nao implicar na sazonalidade do val com train
                if regr != "ridge" and regr != "fpca":
                    data_val = rolling_window_image(
                        pd.concat(
                            [train_tf_val, pd.Series([0] * horizon, index=test.index)]
                        ),
                        window,
                        representation,
                        wavelet,
                        level,
                        only_features,
                    )
                    data_val = data_val.replace([np.inf, -np.inf], np.nan).dropna()
                    if len(data_val) <= horizon:
                        print_log(
                            f"Dados insuficientes após limpeza (val) | dataset={dataset} | line={i} | transform={transform}"
                        )
                        continue

                    X_train_v, X_test_v, y_train_v, _ = train_test_split(
                        data_val, horizon
                    )
                    results_rg = find_best_parameter_optuna(
                        X_train_v,
                        X_test_v,
                        y_train_v,
                        train_val,
                        test_val,
                        transform,
                        use_recursive_image=True,
                        only_features=only_features,
                        freq=freq,
                        horizon_steps=horizon,
                    )

                if regr == "rf":
                    results_rg["random_state"] = 42
                    rg = RandomForestRegressor(**results_rg)
                elif regr == "knn":
                    rg = KNeighborsRegressor(**results_rg)
                elif regr == "catboost":
                    results_rg["random_state"] = 42
                    rg = CatBoostRegressor(**results_rg)
                elif regr == "ridge":
                    rg = RidgeCV(**results_rg)
                elif regr == "svr":
                    rg = SVR(**results_rg)
                elif regr == "fpca":
                    rg = FPCARegressor(
                        n_jobs=1,
                        bspline=True,
                        order=4,
                        # estimator=RidgeCV(**{'alphas': np.logspace(-3, 3, 10)}),
                        n_basis=10,
                        # n_basis=None
                    )
                else:
                    raise ValueError("nao existe esse regressor")
                rg.fit(X_train, y_train)

                predictions = recursive_step(
                    X_test,
                    train_stl,
                    rg,
                    horizon,
                    window,
                    transform,
                    representation,
                    wavelet,
                    level,
                    only_features=only_features,
                    freq=freq,
                )
                preds_real = pd.Series(predictions, index=test.index)
                end_exp = time.perf_counter()

                # error_series = [a - b for a, b in zip(test.tolist(), preds_real)]
                # y_baseline = train[-horizon*1:].values
                # rmse_result = rmse(test, preds_real)
                # mape_result = mape(test, preds_real)
                # pocid_result = pocid(test, preds_real)
                # pbe_result = pbe(test, preds_real)
                # mcpm_result = mcpm(rmse_result, mape_result, pocid_result)
                # mase_result = mase(test, preds_real, y_baseline)

                preds_real_array = np.array(preds_real.values, dtype=float)
                if not np.all(np.isfinite(preds_real_array)):
                    print_log(
                        f"Predições não finitas em image | dataset={dataset} | line={i} | transform={transform} | regr={regr}"
                    )
                    continue
                preds_real_reshaped = preds_real_array.reshape(1, -1)
                test_reshaped = test.values.reshape(1, -1)
                smape_result = calculate_smape(preds_real_reshaped, test_reshaped)
                # print(smape_result)
                rmse_result = calculate_rmse(preds_real_reshaped, test_reshaped)
                msmape_result = calculate_msmape(preds_real_reshaped, test_reshaped)
                # mase_result = calculate_mase(preds_real_reshaped, test_reshaped, training_set, seasonality)
                mae_result = calculate_mae(preds_real_reshaped, test_reshaped)
                mape_result = mape(test.values, preds_real_array)
                pocid_result = pocid(test.values, preds_real_array)

                data_serie = {
                    "dataset_index": f"{i}",
                    "horizon": horizon,
                    "regressor": exp_name,
                    "mape": mape_result,
                    "pocid": pocid_result,
                    "smape": smape_result,
                    "rmse": rmse_result,
                    "msmape": msmape_result,
                    "mae": mae_result,
                    "test": [test.tolist()],
                    "predictions": [preds_real.values],
                    "start_test": start_test,
                    "final_test": final_test,
                    # 'training_time': times[0],
                    # 'prediction_time': times[1],
                }

                if not os.path.exists(path_csv):
                    pd.DataFrame(columns=cols_serie).to_csv(
                        path_csv, sep=";", index=False
                    )

                df_new = pd.DataFrame(data_serie)
                df_new.to_csv(path_csv, sep=";", mode="a", header=False, index=False)

                # except Exception as e:
                #     print_log(e)
                #     traceback.print_exc()


def run_tsf_normal_series(args):
    (
        frequency,
        horizon,
        line,
        i,
        regressor,
        dataset,
        representation_tf,
        only_features,
    ) = args
    global regr
    # horizon = 12
    window = horizon
    regr = regressor
    transformations = ["log"]
    chave = ""

    cols_serie = [
        "dataset_index",
        "horizon",
        "regressor",
        "mape",
        "pocid",
        "smape",
        "rmse",
        "msmape",
        "mae",
        "test",
        "predictions",
        "start_test",
        "final_test",
    ]
    # dataset = "ANP_MONTHLY"

    train_test_splits = []

    series_value = line["series_value"].tolist()
    start_timestamp = line["start_timestamp"]

    # freq = "M" if frequency == "monthly" else "Y"
    freq_map = {
        "yearly": "Y",
        "monthly": "M",
        "weekly": "W",
        "daily": "D",
        "hourly": "H",
        "half_hourly": "30min",  # 30T
        "15min": "15min",
    }

    freq = freq_map.get(frequency)
    if freq is None:
        raise ValueError(f"Frequência desconhecida: {frequency}")

    index_series = pd.date_range(
        start=start_timestamp, periods=len(series_value), freq=freq
    )
    series = pd.Series(series_value, index=index_series)
    isProb = False

    aux_series = series
    max_k = int(os.environ.get("TSF_MAX_SPLITS", "4"))
    min_train_factor = 3

    qtd_series = horizon * max_k

    while qtd_series >= len(aux_series) or (len(aux_series) - qtd_series) < (
        horizon * min_train_factor
    ):
        qtd_series -= horizon
        if qtd_series < horizon:
            raise ValueError(
                "Série muito curta para satisfazer as condições com esse horizon."
            )

    min_train_size = len(aux_series) - qtd_series

    splits_realizados = 0
    while len(aux_series) >= min_train_size + horizon and splits_realizados < max_k:
        train, test = aux_series[:-horizon], aux_series[-horizon:]
        train_test_splits.append((train, test))
        aux_series = train
        splits_realizados += 1

    for train, test in train_test_splits:
        train_stl = train
        _, test_val = train_test_stats(train, horizon)
        if "noresid" in chave:
            print_log("----------- SEM RESIDUO NA SERIE ---------")
            transformer = STLTransformer(sp=12)
            stl = transformer.fit(train)
            train_stl = stl.seasonal_ + stl.trend_

        train_val, _ = train_test_stats(train_stl, horizon)
        start_test = test.index.tolist()[0]
        final_test = test.index.tolist()[-1]

        for transform in transformations:
            # path_derivado = f'{results_file}/{derivado}/{transform}'
            # flag = checkFolder(path_derivado, f"transform_{uf}.csv", test_range)
            exp_name = f"{regr}_{transform}"
            path_experiments = f"./timeseries/mestrado/resultados/{regr}/{transform}"
            path_csv = f"{path_experiments}/{dataset}.csv"
            os.makedirs(path_experiments, exist_ok=True)
            # flag = True
            flag = generate_experiment(path_csv, i, start_test, freq)
            if flag:
                train_tf = transform_regressors(train_stl, transform)
                train_tf_val = transform_regressors(train_val, format=transform)
                try:
                    data = rolling_window(
                        pd.concat(
                            [train_tf, pd.Series([0] * horizon, index=test.index)]
                        ),
                        window,
                    )
                    data = data.replace([np.inf, -np.inf], np.nan).dropna()
                    if len(data) <= horizon:
                        print_log(
                            f"Dados insuficientes após limpeza (train) | dataset={dataset} | line={i} | transform={transform}"
                        )
                        continue
                    X_train, X_test, y_train, _ = train_test_split(data, horizon)

                    results_rg = {"alphas": np.logspace(-3, 3, 10)}
                    # necessita fazer isso para nao implicar na sazonalidade do val com train
                    if regr != "ridge" and regr != "fpca":
                        data_val = rolling_window(
                            pd.concat(
                                [
                                    train_tf_val,
                                    pd.Series([0] * horizon, index=test.index),
                                ]
                            ),
                            window,
                        )
                        data_val = data_val.replace([np.inf, -np.inf], np.nan).dropna()
                        if len(data_val) <= horizon:
                            print_log(
                                f"Dados insuficientes após limpeza (val) | dataset={dataset} | line={i} | transform={transform}"
                            )
                            continue

                        X_train_v, X_test_v, y_train_v, _ = train_test_split(
                            data_val, horizon
                        )
                        results_rg = find_best_parameter_optuna(
                            X_train_v,
                            X_test_v,
                            y_train_v,
                            train_val,
                            test_val,
                            transform,
                            horizon_steps=horizon,
                        )

                    if regr == "rf":
                        results_rg["random_state"] = 42
                        rg = RandomForestRegressor(**results_rg)
                    elif regr == "knn":
                        rg = KNeighborsRegressor(**results_rg)
                    elif regr == "catboost":
                        results_rg["random_state"] = 42
                        rg = CatBoostRegressor(**results_rg)
                    elif regr == "ridge":
                        rg = RidgeCV(**results_rg)
                    elif regr == "svr":
                        rg = SVR(**results_rg)
                    elif regr == "linear_svr":
                            rg = LinearSVR(**results_rg)
                    elif regr == "fpca":
                        rg = FPCARegressor(
                            n_jobs=1,
                            bspline=True,
                            order=4,
                            # estimator=RidgeCV(**{'alphas': np.logspace(-3, 3, 10)}),
                            n_basis=10,
                            # n_basis=None
                        )
                    else:
                        raise ValueError("nao existe esse regressor")
                    rg.fit(X_train, y_train)

                    predictions = recursive_multistep_forecasting(X_test, rg, horizon)
                    preds = pd.Series(predictions, index=test.index)
                    preds_real = reverse_regressors(
                        train_stl, preds, window, format=transform
                    )
                    end_exp = time.perf_counter()

                    # error_series = [a - b for a, b in zip(test.tolist(), preds_real)]
                    # y_baseline = train[-horizon*1:].values
                    # rmse_result = rmse(test, preds_real)
                    # mape_result = mape(test, preds_real)
                    # pocid_result = pocid(test, preds_real)
                    # pbe_result = pbe(test, preds_real)
                    # mcpm_result = mcpm(rmse_result, mape_result, pocid_result)
                    # mase_result = mase(test, preds_real, y_baseline)

                    preds_real_array = np.array(preds_real.values, dtype=float)
                    if not np.all(np.isfinite(preds_real_array)):
                        print_log(
                            f"Predições não finitas em normal | dataset={dataset} | line={i} | transform={transform} | regr={regr}"
                        )
                        continue
                    preds_real_reshaped = preds_real_array.reshape(1, -1)
                    test_reshaped = test.values.reshape(1, -1)
                    smape_result = calculate_smape(preds_real_reshaped, test_reshaped)
                    # print(smape_result)
                    rmse_result = calculate_rmse(preds_real_reshaped, test_reshaped)
                    msmape_result = calculate_msmape(preds_real_reshaped, test_reshaped)
                    # mase_result = calculate_mase(preds_real_reshaped, test_reshaped, training_set, seasonality)
                    mae_result = calculate_mae(preds_real_reshaped, test_reshaped)
                    mape_result = mape(test.values, preds_real_array)
                    pocid_result = pocid(test.values, preds_real_array)

                    data_serie = {
                        "dataset_index": f"{i}",
                        "horizon": horizon,
                        "regressor": exp_name,
                        "mape": mape_result,
                        "pocid": pocid_result,
                        "smape": smape_result,
                        "rmse": rmse_result,
                        "msmape": msmape_result,
                        "mae": mae_result,
                        "test": [test.tolist()],
                        "predictions": [preds_real.values],
                        "start_test": start_test,
                        "final_test": final_test,
                        # 'training_time': times[0],
                        # 'prediction_time': times[1],
                    }

                    if not os.path.exists(path_csv):
                        pd.DataFrame(columns=cols_serie).to_csv(
                            path_csv, sep=";", index=False
                        )

                    df_new = pd.DataFrame(data_serie)
                    df_new.to_csv(
                        path_csv, sep=";", mode="a", header=False, index=False
                    )

                except Exception as e:
                    print_log(f" ==== DATASET {dataset} line {i}")
                    print_log(f" ==== FINAL_TEST {final_test}")
                    print_log(f" ==== LINE {line}")
                    print_log(e)
                    traceback.print_exc()


if __name__ == "__main__":
    # start = time.perf_counter()
    # file_path = '../mes_11_venda_mensal.tsf'
    # loader = DatasetLoader()
    # df, metadata = loader.read_tsf(path_tsf=file_path)
    # df["series_value"] = df["series_value"].apply(np.array)
    # def should_remove(series, window_size=24):
    #     for i in range(0, len(series), window_size):
    #         window = series[i : i + window_size]
    #         if (window == 0).mean() > 0.5:
    #             return True

    #     return False

    # mask = df["series_value"].apply(should_remove)
    # # df_removed = df[mask]
    # df = df[~mask]
    # frequency = metadata['frequency']
    # horizon = metadata['horizon']
    # regr = 'catboost'
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regr",
        type=str,
        required=True,
        help="Regressor name (e.g. NaiveSeasonal, catboost, etc.)"
    )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        help="Type of series to run: [image, normal]"
    )
    
    parser.add_argument(
        "--transform",
        type=str,
        required=True,
        help="Type of transformation to apply: [CWT, DWT, FT, None]"
    )
    
    parser.add_argument(
        "--only_feat",
        type=parse_bool,
        required=True,
        help="Add features to training data? [True, False]"
    )

    args = parser.parse_args()
    regr = args.regr
    type_series = args.type
    representation_tf = args.transform
    only_features = args.only_feat
    
    
    allowed_representations = ["CWT", "DWT", "FT", "None"]
    if representation_tf not in allowed_representations:
        raise ValueError(f"Transformação desconhecida: {representation_tf}. Escolha entre {allowed_representations}.")

    allowed_type = ["image", "normal"]
    if type_series not in allowed_type:
        raise ValueError(f"Tipo de série desconhecido: {type_series}. Escolha entre {allowed_type}.")
    
    files = [
        # "m4_daily_dataset.tsf",
        # "nn5_daily_dataset_without_missing_values.tsf",
        # "nn5_weekly_dataset.tsf",
        # "pedestrian_counts_dataset.tsf",
        "us_births_dataset.tsf",
        # "australian_electricity_demand_dataset.tsf",
        # "m4_hourly_dataset.tsf",
        "m4_weekly_dataset.tsf",
        # "nn5_daily_dataset_without_missing_values.tsf",
        "nn5_weekly_dataset.tsf",
        # "ETTH1.tsf",
        # "ETTH2.tsf",
        # "ETTM1.tsf",
        # "ETTM2.tsf",
        # "tourism_monthly_dataset.tsf",
        # "traffic_hourly_dataset.tsf",
        # "traffic_weekly_dataset.tsf",
    ]

    for tsf_file in files:
        dataset = tsf_file.split(".")[0].upper()
        file_path = f"../forecasting_datasets/{tsf_file}"
        loader = DatasetLoader()
        df, metadata = loader.read_tsf(path_tsf=file_path)

        if metadata["horizon"] == None:
            if metadata["frequency"] == "hourly":
                metadata["horizon"] = 24
            elif metadata["frequency"] == "daily":
                metadata["horizon"] = 14
            elif metadata["frequency"] == "half_hourly":
                metadata["horizon"] = 48

        df["series_value"] = df["series_value"].apply(np.array)

        frequency = metadata["frequency"]
        horizon = metadata["horizon"]
        # regr = "catboost"

        def run_wrapper(args):
            # frequency, horizon, line, i = args
            if type_series == "image":
                run_tsf_image_series(args)
            elif type_series == "normal":  
                run_tsf_normal_series(args)

        tasks = [
            (
                frequency,
                horizon,
                df.iloc[i],
                i,
                regr,
                dataset,
                representation_tf,
                only_features,
            )
            for i in range(len(df))
        ]

        with multiprocessing.Pool(processes=6) as pool:
            pool.map(run_wrapper, tasks)

    print_log(
        "--------------------- [FIM DE TODOS EXPERIMENTOS] ------------------------"
    )
