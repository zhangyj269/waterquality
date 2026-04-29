import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from joblib import Parallel, delayed
from collections import defaultdict
from tqdm import tqdm
from skopt import BayesSearchCV
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="skopt")
warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

excel_file_path = r"8_16x.xlsx"       
sheet_name = 'AN'                      


y_column = "AN"                      
x_columns = [
    "Forest", "NDVI", "si10", "Napp", "Cropland", "RSoil", "Pop",
    "Soil_TN", "Soil_pH", "ndep", "Csoil", "Soil_TP", "t2m", "ssrd",
    "tp", "Grassland"
]

x_label_ticks = [
    "AN", "T2m", "Precip", "Si10", "Ssrd", "RSoil", "NDVI",
    "Csoil", "Napp", "Pop", "Soil_pH", "Soil_TN", "Soil_TP",
    "Cropland", "Forest", "Grassland", "Ndep"
]

data_col_start = 3    
data_col_end   = 20  

output_base_dir = r"output"            

min_features = 5                       
bayes_n_runs = 50                    
bayes_min_test_r2 = 0.56             
bayes_max_r2_gap = 0.2               

df = pd.read_excel(excel_file_path, sheet_name=sheet_name)
X = df[x_columns]
y = df[y_column]


def filter_y_by_quantile(X, y, lower=0.025, upper=0.975):
    y_lower = np.quantile(y, lower)
    y_upper = np.quantile(y, upper)
    mask = (y >= y_lower) & (y <= y_upper)
    return X.loc[mask], y.loc[mask]


def custom_split(X, y, random_state):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def step1_pearson_correlation(df, output_dir):
    print("\n" + "=" * 60)
    print("Pearson")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    df_selected = df.iloc[:, data_col_start:data_col_end]

    correlation_matrix = df_selected.corr()
    p_values = df_selected.corr(method=lambda x, y: pearsonr(x, y)[1]) - np.eye(len(df_selected.columns))

    alpha = 0.05

    annotations = np.full(correlation_matrix.shape, '', dtype=object)
    for i in range(len(p_values)):
        for j in range(len(p_values)):
            if p_values.iloc[i, j] < alpha:
                annotations[i, j] = '*'

    target_index = df_selected.columns.get_loc(y_column)
    target_corr = correlation_matrix.iloc[target_index, :]
    target_p_values = p_values.iloc[target_index, :]

    results = pd.DataFrame({
        'Variable': df_selected.columns,
        'Pearson Correlation': target_corr,
        'P-Value': target_p_values,
        'Significance': np.where(target_p_values < alpha, '*', '')
    })
    output_excel = os.path.join(output_dir, f"{y_column}_Correlation_Results.xlsx")
    results.to_excel(output_excel, index=False)

    plt.figure(figsize=(12, 8))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm',
                annot_kws={"size": 13}, linewidths=0.1, cbar_kws={'location': 'left'})

    ax = plt.gca()
    for i in range(correlation_matrix.shape[0]):
        for j in range(correlation_matrix.shape[1]):
            if i >= j:
                correlation = correlation_matrix.iloc[i, j]
                text = f"{correlation:.2f}"
                if annotations[i, j] == '*':
                    text += "*"
                ax.text(j + 0.5, i + 0.5, text, ha='center', va='center', fontsize=13, color='black')

    x_new = np.arange(0.5, len(df_selected.columns) + 0.5)
    plt.xticks(x_new, x_label_ticks[:len(df_selected.columns)], rotation=45, fontsize=13)
    ax.set_yticklabels([])

    y_new = np.arange(0.5, len(df_selected.columns) + 0.5)
    n_cols = len(df_selected.columns)
    offsets = np.linspace(-n_cols + 1, 0, n_cols)
    for i, label in enumerate(x_label_ticks[:n_cols]):
        ax.text(n_cols + offsets[i], i + 0.5, label, ha='left', va='center', fontsize=13)

    ax.tick_params(axis='both', which='both', length=0)

    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(labelsize=16)
    colorbar.ax.yaxis.set_ticks_position('right')
    colorbar.ax.set_position([0.92, 0.1, 0.03, 0.8])

    output_heatmap = os.path.join(output_dir, f"{y_column}_heatmap.png")
    plt.savefig(output_heatmap, dpi=300, bbox_inches='tight')
    plt.close()

    return results



def evaluate_params_recursive(params, X, y, current_features, n_runs=100, n_splits=5):
    y_train_preds = defaultdict(list)
    y_test_preds = defaultdict(list)
    feature_importance = defaultdict(list)
    cv_r2_means = []
    cv_r2_stds = []

    def single_run(i):
        X_train, X_test, y_train, y_test = custom_split(X[current_features], y, random_state=i)
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        run_result = {
            'y_test_idx': X_test.index,
            'y_test_pred': y_test_pred,
            'y_train_idx': X_train.index,
            'y_train_pred': y_train_pred,
            'feature_importance': dict(zip(current_features, model.feature_importances_))
        }

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=i)
        r2_scores = []
        for train_idx, val_idx in kf.split(X_train):
            X_cv_train = X_train.iloc[train_idx][current_features]
            X_cv_val = X_train.iloc[val_idx][current_features]
            y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            model_cv = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
            model_cv.fit(X_cv_train, y_cv_train)
            y_cv_pred = model_cv.predict(X_cv_val)
            r2_scores.append(r2_score(y_cv_val, y_cv_pred))

        run_result['cv_r2_mean'] = np.mean(r2_scores)
        run_result['cv_r2_std'] = np.std(r2_scores)
        return run_result

    results = Parallel(n_jobs=10)(delayed(single_run)(i) for i in range(n_runs))

    for result in results:
        for idx, pred in zip(result['y_test_idx'], result['y_test_pred']):
            y_test_preds[idx].append(pred)
        for idx, pred in zip(result['y_train_idx'], result['y_train_pred']):
            y_train_preds[idx].append(pred)
        for feature, imp in result['feature_importance'].items():
            feature_importance[feature].append(imp)
        cv_r2_means.append(result['cv_r2_mean'])
        cv_r2_stds.append(result['cv_r2_std'])

    train_avg_preds = {idx: np.mean(preds) for idx, preds in y_train_preds.items()}
    test_avg_preds = {idx: np.mean(preds) for idx, preds in y_test_preds.items()}

    y_train_true = y.loc[list(train_avg_preds.keys())]
    y_test_true = y.loc[list(test_avg_preds.keys())]
    y_train_pred = pd.Series(train_avg_preds)
    y_test_pred = pd.Series(test_avg_preds)

    train_r2 = r2_score(y_train_true, y_train_pred)
    test_r2 = r2_score(y_test_true, y_test_pred)

    return {
        'params': params,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'r2_gap': train_r2 - test_r2,
        'train_mae': metrics.mean_absolute_error(y_train_true, y_train_pred),
        'test_mae': metrics.mean_absolute_error(y_test_true, y_test_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train_true, y_train_pred)),
        'test_rmse': np.sqrt(mean_squared_error(y_test_true, y_test_pred)),
        'cv_r2_mean': np.mean(cv_r2_means),
        'cv_r2_std': np.mean(cv_r2_stds),
        'avg_feature_importance': {f: np.mean(imps) for f, imps in feature_importance.items()},
        'y_train_true': y_train_true,
        'y_train_pred': y_train_pred,
        'y_test_true': y_test_true,
        'y_test_pred': y_test_pred
    }


def plot_combined_figure(y_true, y_pred, feature_importance, iteration, output_dir):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = metrics.mean_absolute_error(y_true, y_pred)

    sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    features, importance_scores = zip(*sorted_importance)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].barh(features, importance_scores, color='skyblue')
    axes[0].set_xlabel('Feature Importance')
    axes[0].set_title(f'Feature Importance\nIteration {iteration}')

    regression_model = LinearRegression().fit(y_true.values.reshape(-1, 1), y_pred)
    slope_value = regression_model.coef_[0]
    intercept_value = regression_model.intercept_

    axes[1].scatter(y_true, y_pred, alpha=0.8, edgecolors='w', linewidth=0.5)
    x_vals = np.linspace(y_true.min(), y_true.max(), 100)
    y_fit = slope_value * x_vals + intercept_value
    axes[1].plot(x_vals, y_fit, 'r--', label=f'Fit: y={slope_value:.4f}x+{intercept_value:.4f}')

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='1:1 Line')
    axes[1].text(min_val + 0.05 * (max_val - min_val), max_val - 0.2 * (max_val - min_val),
                 f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}',
                 bbox=dict(facecolor='white', alpha=0.8))
    axes[1].set_xlabel('Observed Values')
    axes[1].set_ylabel('Predicted Values')
    axes[1].set_title(f'Prediction vs Observation\nIteration {iteration}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'Combined_Figure_Iter_{iteration}.png'), dpi=300)
    plt.close()


def plot_cumulative_importance(results_list, output_dir):
    plt.figure(figsize=(10, 6))
    for result in results_list:
        iteration = result['Iteration']
        features = [feat for feat, _ in result['Feature_Importance']]
        importances = [imp for _, imp in result['Feature_Importance']]
        cumulative_importance = np.cumsum(importances)
        plt.plot(range(1, len(features) + 1), cumulative_importance,
                 marker='^', markersize=10, label=f'Iter {iteration} ({len(features)} features)')
    plt.xlabel('Number of Features')
    plt.ylabel('Cumulative Importance')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Cumulative_Feature_Importance.png'), dpi=300, bbox_inches='tight')
    plt.close()


def step2_recursive_feature_elimination(X, y, x_columns, output_dir):
    print("\n" + "=" * 60)
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    X_filtered, y_filtered = filter_y_by_quantile(X, y)

    results_list = []
    current_features = x_columns.copy()

    while len(current_features) > min_features:
        random_seed = 99 + len(x_columns) - len(current_features) + 1
        np.random.seed(random_seed)
        param_samples = [{
            'n_estimators': np.random.randint(100, 350),
            'max_depth': np.random.randint(6, 30),
            'min_samples_split': np.random.randint(3, 10),
            'min_samples_leaf': np.random.randint(3, 10),
            'max_features': np.random.choice(['sqrt', 'log2']),
            'bootstrap': True,
            'oob_score': True
        } for _ in range(30)]

        best_in_current = None
        pbar = tqdm(param_samples, desc=f"Features({len(current_features)}):", leave=False)
        for params in pbar:
            res = evaluate_params_recursive(params, X_filtered, y_filtered, current_features)
            if res['test_r2'] > 0.55 and res['r2_gap'] < 0.2:
                best_in_current = res
                break
            if best_in_current is None or res['test_r2'] > best_in_current['test_r2']:
                best_in_current = res

        sorted_importance = sorted(
            [(f, imp) for f, imp in best_in_current['avg_feature_importance'].items()],
            key=lambda x: x[1], reverse=True
        )

        results_list.append({
            'Iteration': len(x_columns) - len(current_features) + 1,
            'Features': ', '.join(current_features),
            'Train_R²': best_in_current['train_r2'],
            'Test_R²': best_in_current['test_r2'],
            'R²_Gap': best_in_current['r2_gap'],
            'Train_MAE': best_in_current['train_mae'],
            'Test_MAE': best_in_current['test_mae'],
            'Train_RMSE': best_in_current['train_rmse'],
            'Test_RMSE': best_in_current['test_rmse'],
            'CV_R2_mean': best_in_current['cv_r2_mean'],
            'CV_R2_std': best_in_current['cv_r2_std'],
            'Best_Params': best_in_current['params'],
            'Feature_Importance': sorted_importance,
            'Condition_Met': (best_in_current['test_r2'] > 0.55 and best_in_current['r2_gap'] < 0.2)
        })

        iteration = len(results_list)
        plot_combined_figure(
            y_true=best_in_current['y_test_true'],
            y_pred=best_in_current['y_test_pred'],
            feature_importance=best_in_current['avg_feature_importance'],
            iteration=iteration,
            output_dir=output_dir
        )

        if sorted_importance:
            least_important = sorted_importance[-1][0]
            if least_important in current_features:
                current_features.remove(least_important)
            else:
                break

    plot_cumulative_importance(results_list, output_dir)

    output_file = os.path.join(output_dir, "RF_recursive_result.xlsx")
    results_df = pd.DataFrame(results_list)
    with pd.ExcelWriter(output_file) as writer:
        results_df.to_excel(writer, index=False, sheet_name='Summary')
        for i, row in enumerate(results_list):
            fi_df = pd.DataFrame(row['Feature_Importance'], columns=['Feature', 'Importance'])
            fi_df.to_excel(writer, sheet_name=f"Iter_{i + 1}"[:31], index=False)

    return current_features


def evaluate_params_bayes(params, X, y, x_columns, n_runs=100, n_splits=5):
    y_train_preds = defaultdict(list)
    y_test_preds = defaultdict(list)
    feature_importance = defaultdict(list)
    cv_r2_means = []
    cv_r2_stds = []

    def single_run(i):
        X_train, X_test, y_train, y_test = custom_split(X[x_columns], y, random_state=i)
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        run_result = {
            'y_test_idx': X_test.index,
            'y_test_pred': y_test_pred,
            'y_train_idx': X_train.index,
            'y_train_pred': y_train_pred,
            'feature_importance': dict(zip(x_columns, model.feature_importances_))
        }
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=i)
        r2_scores = []
        for train_idx, val_idx in kf.split(X_train):
            X_cv_train = X_train.iloc[train_idx][x_columns]
            X_cv_val = X_train.iloc[val_idx][x_columns]
            y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            model_cv = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
            model_cv.fit(X_cv_train, y_cv_train)
            y_cv_pred = model_cv.predict(X_cv_val)
            r2_scores.append(r2_score(y_cv_val, y_cv_pred))
        run_result['cv_r2_mean'] = np.mean(r2_scores)
        run_result['cv_r2_std'] = np.std(r2_scores)
        return run_result

    results = Parallel(n_jobs=10)(delayed(single_run)(i) for i in range(n_runs))

    for result in results:
        for idx, pred in zip(result['y_test_idx'], result['y_test_pred']):
            y_test_preds[idx].append(pred)
        for idx, pred in zip(result['y_train_idx'], result['y_train_pred']):
            y_train_preds[idx].append(pred)
        for feature, imp in result['feature_importance'].items():
            feature_importance[feature].append(imp)
        cv_r2_means.append(result['cv_r2_mean'])
        cv_r2_stds.append(result['cv_r2_std'])

    train_avg_preds = {idx: np.mean(preds) for idx, preds in y_train_preds.items()}
    test_avg_preds = {idx: np.mean(preds) for idx, preds in y_test_preds.items()}
    y_train_true = y.loc[list(train_avg_preds.keys())]
    y_test_true = y.loc[list(test_avg_preds.keys())]
    y_train_pred_s = pd.Series(train_avg_preds)
    y_test_pred_s = pd.Series(test_avg_preds)

    train_r2 = r2_score(y_train_true, y_train_pred_s)
    test_r2 = r2_score(y_test_true, y_test_pred_s)

    return {
        'params': params,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'r2_gap': train_r2 - test_r2,
        'train_mae': metrics.mean_absolute_error(y_train_true, y_train_pred_s),
        'test_mae': metrics.mean_absolute_error(y_test_true, y_test_pred_s),
        'train_rmse': np.sqrt(mean_squared_error(y_train_true, y_train_pred_s)),
        'test_rmse': np.sqrt(mean_squared_error(y_test_true, y_test_pred_s)),
        'cv_r2_mean': np.mean(cv_r2_means),
        'cv_r2_std': np.mean(cv_r2_stds),
        'avg_feature_importance': {f: np.mean(imps) for f, imps in feature_importance.items()}
    }


def step3_bayesian_optimization(X, y, selected_features, output_dir):
    print("\n" + "=" * 60)
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "RF_Bayes_result.xlsx")

    all_results = []
    all_feature_importances = []
    best_evaluation = None
    best_run_idx = -1

    for run_idx in tqdm(range(bayes_n_runs), desc="BayesSearchCV Runs"):
        max_iter = 100

        search_spaces = {
            'n_estimators': (100, 300),
            'max_depth': (6, 30),
            'min_samples_split': (3, 10),
            'min_samples_leaf': (3, 10),
            'max_features': ['sqrt', 'log2'],
            'bootstrap': [True],
            'oob_score': [True]
        }

        X_search, _, y_search, _ = custom_split(X[selected_features], y, random_state=run_idx)

        bayes_search = BayesSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=-1),
            search_spaces,
            n_iter=20,
            cv=5,
            random_state=run_idx,
            n_jobs=-1,
            verbose=0
        )

        total_iterations = 0
        best_params = None
        best_score = -np.inf

        while total_iterations < max_iter:
            bayes_search.fit(X_search, y_search)
            total_iterations += bayes_search.n_iter

            current_params = bayes_search.best_params_
            evaluation_results = evaluate_params_bayes(current_params, X, y, selected_features, n_runs=100)

            if (evaluation_results['test_r2'] > bayes_min_test_r2 and
                    evaluation_results['r2_gap'] < bayes_max_r2_gap):
                best_params = current_params
                break

            if evaluation_results['test_r2'] > best_score:
                best_score = evaluation_results['test_r2']
                best_params = current_params

            remaining = min(20, max_iter - total_iterations)
            if remaining > 0:
                bayes_search.n_iter = remaining
            else:
                break

        final_evaluation = evaluate_params_bayes(best_params, X, y, selected_features, n_runs=100)

        current_result = {
            'Run': run_idx,
            'Total_Iterations': total_iterations,
            'Best_Params': str(best_params),
            'Train_R2': final_evaluation['train_r2'],
            'Test_R2': final_evaluation['test_r2'],
            'R2_Gap': final_evaluation['r2_gap'],
            'Train_MAE': final_evaluation['train_mae'],
            'Test_MAE': final_evaluation['test_mae'],
            'Train_RMSE': final_evaluation['train_rmse'],
            'Test_RMSE': final_evaluation['test_rmse'],
            'CV_R2_Mean': final_evaluation['cv_r2_mean'],
            'CV_R2_Std': final_evaluation['cv_r2_std'],
            'Feature_Importance': final_evaluation['avg_feature_importance'],
            'Condition_Met': (final_evaluation['test_r2'] > bayes_min_test_r2 and
                             final_evaluation['r2_gap'] < bayes_max_r2_gap)
        }
        all_results.append(current_result)

        if (current_result['Condition_Met'] and
                (best_evaluation is None or current_result['Test_R2'] > best_evaluation['Test_R2'])):
            best_evaluation = current_result
            best_run_idx = run_idx

        for feat, imp in final_evaluation['avg_feature_importance'].items():
            all_feature_importances.append({'Run': run_idx, 'Feature': feat, 'Importance': imp})

    results_df = pd.DataFrame(all_results)
    feature_importance_df = pd.DataFrame(all_feature_importances)
    with pd.ExcelWriter(output_file) as writer:
        results_df.drop(columns=['Feature_Importance']).to_excel(writer, index=False, sheet_name='Performance_Summary')
        feature_importance_df.to_excel(writer, index=False, sheet_name='Feature_Importance')

    if best_evaluation is not None:
        print(f"- Test R²: {best_evaluation['Test_R2']:.4f}")
        print(f"- R² Gap: {best_evaluation['R2_Gap']:.4f}")

        feature_imp = best_evaluation['Feature_Importance']
        sorted_features = sorted(feature_imp.items(), key=lambda x: x[1], reverse=True)
        features, importances = zip(*sorted_features)

        plt.figure(figsize=(10, 6))
        bars = plt.barh(features, importances, color='skyblue')
        plt.xlabel('Feature Importance Score')
        plt.title(f'Best Model Feature Importance (Run {best_run_idx})\n'
                  f'Test R²={best_evaluation["Test_R2"]:.4f}, R² Gap={best_evaluation["R2_Gap"]:.4f}')
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.005, bar.get_y() + bar.get_height() / 2, f'{width:.3f}', va='center')
        plt.savefig(os.path.join(output_dir, 'Best_Model_Feature_Importance.png'), dpi=300, bbox_inches='tight')
        plt.close()

        best_params_str = best_evaluation['Best_Params']
        best_params_str = best_params_str.replace('OrderedDict', 'dict')
        best_params = eval(best_params_str)
        params = best_params

        def train_and_predict(i, X, y, params):
            X_train, X_test, y_train, y_test = custom_split(X, y, random_state=i)
            rf_model = RandomForestRegressor(**params, random_state=42)
            rf_model.fit(X_train, y_train)
            y_pred = rf_model.predict(X_test)
            return y_test.index, y_pred, rf_model

        results = Parallel(n_jobs=16)(
            delayed(train_and_predict)(i, X[selected_features], y, params) for i in range(100)
        )

        predictions = {i: [] for i in X.index}
        feature_importance_final = {feat: [] for feat in selected_features}

        for indices, preds, model in results:
            importances_arr = model.feature_importances_
            for feat, imp in zip(selected_features, importances_arr):
                feature_importance_final[feat].append(imp)
            for idx, pred in zip(indices, preds):
                predictions[idx].append(pred)

        average_predictions = np.array([np.mean(predictions[idx]) for idx in X.index])

        final_r2 = r2_score(y, average_predictions)
        final_rmse = np.sqrt(mean_squared_error(y, average_predictions))
        final_mae = metrics.mean_absolute_error(y, average_predictions)

        avg_fi = {feat: np.mean(scores) for feat, scores in feature_importance_final.items()}
        for feat, score in sorted(avg_fi.items(), key=lambda x: x[1], reverse=True):
            print(f"  {feat}: {score:.4f}")

        plt.figure(figsize=(6, 6))
        plt.scatter(y, average_predictions, alpha=0.6, color='blue', edgecolor='w', s=60)

        regression_model = LinearRegression().fit(y.values.reshape(-1, 1), average_predictions)
        slope = regression_model.coef_[0]
        intercept = regression_model.intercept_

        min_val = min(y.min(), average_predictions.min())
        max_val = max(y.max(), average_predictions.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='1:1 Line')
        plt.plot([min_val, max_val],
                 [slope * min_val + intercept, slope * max_val + intercept],
                 'r-', label=f'Fit: y={slope:.4f}x + {intercept:.4f}')
        plt.text(min_val + 0.05 * (max_val - min_val), max_val - 0.25 * (max_val - min_val),
                 f'R² = {final_r2:.4f}\nMAE = {final_mae:.4f}\nRMSE = {final_rmse:.4f}',
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.xlabel('Observed values', fontsize=12)
        plt.ylabel('Predicted values', fontsize=12)
        plt.legend(loc='upper left')
        plt.savefig(os.path.join(output_dir, 'best_model_scatter.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("\n (R² Gap < 0.2)")



if __name__ == "__main__":

    pearson_dir = os.path.join(output_base_dir, y_column, "Pearson")
    recursive_dir = os.path.join(output_base_dir, y_column, "Selection")
    bayes_dir = os.path.join(output_base_dir, y_column, "Bayes")


    step1_pearson_correlation(df, pearson_dir)

    selected_features = step2_recursive_feature_elimination(X, y, x_columns, recursive_dir)
    print(f"\n {selected_features}")

    step3_bayesian_optimization(X, y, selected_features, bayes_dir)

    print("\n" + "=" * 60)
    print("=" * 60)
