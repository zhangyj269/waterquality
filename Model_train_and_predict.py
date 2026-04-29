import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from joblib import Parallel, delayed


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False


excel_file_path = r"8_16x.xlsx"          
sheet_name = 'AN'                              
target_name = "AN"                              

x_columns = [
    "Forest", "NDVI", "Napp", "Cropland", "Pop",
    "Soil_TN", "Soil_pH", "Csoil", "Soil_TP", "tp"
]

selected_features_for_predict = [
    "Soil_pH", "Csoil", "Soil_TP", "tp", "Grassland",
    "t2m", "Forest", "Soil_TN", "Napp", "Pop"
]

param_grid = {
    'n_estimators': 292,
    'max_features': 'log2',
    'max_depth': 30,
    'min_samples_split': 3,
    'min_samples_leaf': 3,
    'bootstrap': True,
    'oob_score': True
}

models_dir = r"output/models"                  
output_dir = r"output/evaluation"               

predict_input_folder = r"16X"                   
predict_output_folder = r"output/result"        

n_models = 100                                  
n_jobs = 10                                    
copy_threshold = 2                              

def filter_y_by_quantile(X, y, lower=0.025, upper=0.975):
    y_lower = np.quantile(y, lower)
    y_upper = np.quantile(y, upper)
    mask = (y >= y_lower) & (y <= y_upper)
    return X.loc[mask], y.loc[mask]


def custom_split(X, y, random_state):
    copy_mask = y > copy_threshold
    X_copy, y_copy = X[copy_mask], y[copy_mask]
    X_aug = pd.concat([X, X_copy])
    y_aug = pd.concat([y, y_copy])

    X_train, X_test, y_train, y_test = train_test_split(
        X_aug, y_aug, test_size=0.3, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def step4_train_and_save_models():
    print("\n" + "=" * 60)
    print("=" * 60)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    dataset = pd.read_excel(excel_file_path, sheet_name=sheet_name)
    X = dataset[x_columns]
    y = dataset[target_name]

    X, y = filter_y_by_quantile(X, y)
    print(f"{len(X)}")

    def train_and_predict(i):
        X_train, X_test, y_train, y_test = custom_split(X, y, random_state=i)

        rf_model = RandomForestRegressor(**param_grid, random_state=42)
        rf_model.fit(X_train, y_train)

        model_filename = f"rf_{target_name}_{i}.pkl"
        with open(os.path.join(models_dir, model_filename), 'wb') as f:
            pickle.dump(rf_model, f)

        y_pred = rf_model.predict(X_test)
        return y_test.index, y_pred, rf_model

    print(f"training{n_models}")
    results = Parallel(n_jobs=n_jobs)(
        delayed(train_and_predict)(i) for i in range(n_models)
    )

    predictions = {i: [] for i in X.index}
    feature_importance = {feature: [] for feature in x_columns}

    for indices, preds, model in results:
        importances = model.feature_importances_
        for feature, importance in zip(x_columns, importances):
            feature_importance[feature].append(importance)
        for idx, pred in zip(indices, preds):
            predictions[idx].append(pred)

    average_predictions = np.array([np.mean(predictions[idx]) for idx in X.index])

    final_r2 = r2_score(y, average_predictions)
    final_mse = mean_squared_error(y, average_predictions)
    final_rmse = np.sqrt(final_mse)
    final_mae = metrics.mean_absolute_error(y, average_predictions)
    print(f"R²: {final_r2:.4f}, MAE: {final_mae:.4f}, MSE: {final_mse:.4f}, RMSE: {final_rmse:.4f}")

    avg_feature_importance = {feat: np.mean(scores) for feat, scores in feature_importance.items()}
    print("\nAverage Feature Importance:")
    for feat, score in sorted(avg_feature_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {score:.4f}")

    dataset_full = pd.read_excel(excel_file_path, sheet_name=sheet_name)
    results_df = pd.DataFrame({
        'COMID': dataset_full.loc[X.index, 'COMID'] if 'COMID' in dataset_full.columns else X.index,
        'ObservedValues': y,
        'PredictedValues': average_predictions
    })

    excel_output = os.path.join(output_dir, f"{target_name}_evaluation.xlsx")
    with pd.ExcelWriter(excel_output) as writer:
        results_df.to_excel(writer, sheet_name='Predictions', index=False)
        eval_df = pd.DataFrame({
            'Metric': ['R²', 'MAE', 'MSE', 'RMSE'],
            'Value': [final_r2, final_mae, final_mse, final_rmse]
        })
        eval_df.to_excel(writer, sheet_name='Evaluation', index=False)
        fi_df = pd.DataFrame(list(avg_feature_importance.items()), columns=['Feature', 'Importance'])
        fi_df.to_excel(writer, sheet_name='Feature Importance', index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(y, average_predictions, alpha=0.6)

    regression_model = LinearRegression().fit(y.values.reshape(-1, 1), average_predictions)
    slope = regression_model.coef_[0]
    intercept = regression_model.intercept_

    plt.plot(y, slope * y + intercept, 'r--', label=f'Fit: y={slope:.2f}x+{intercept:.2f}')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='1:1 Line')

    plt.legend(frameon=False)
    plt.text(y.min() + 0.05 * (y.max() - y.min()), y.max() - 0.2 * (y.max() - y.min()),
             f'n={len(X)}\nR² = {final_r2:.4f}\nRMSE = {final_rmse:.4f}\nMAE = {final_mae:.4f}',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    plt.xlabel('Observed values')
    plt.ylabel('Predicted values')
    plt.title(f'{target_name}')
    plt.tight_layout()

    scatter_path = os.path.join(output_dir, f"{target_name}_scatter.png")
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()

    sorted_features = sorted(avg_feature_importance.items(), key=lambda x: x[1], reverse=True)
    features, importances = zip(*sorted_features)

    plt.figure(figsize=(10, 6))
    bars = plt.barh(features, importances, color='skyblue')
    plt.xlabel('Feature Importance Score')
    plt.ylabel('Features')
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f'{width:.3f}', va='center')

    fi_path = os.path.join(output_dir, f"{target_name}_feature_importance.png")
    plt.savefig(fi_path, dpi=300, bbox_inches='tight')
    plt.close()


def step5_predict_nationwide():
    print("\n" + "=" * 60)
    print("=" * 60)

    os.makedirs(predict_output_folder, exist_ok=True)

    models = []
    for filename in sorted(os.listdir(models_dir)):
        if filename.endswith(".pkl"):
            with open(os.path.join(models_dir, filename), 'rb') as f:
                models.append(pickle.load(f))

    xlsx_files = [f for f in os.listdir(predict_input_folder) if f.endswith(".xlsx")]
    xlsx_files.sort()

    for xlsx_file in xlsx_files:
        file_path = os.path.join(predict_input_folder, xlsx_file)
        data = pd.read_excel(file_path)

        X = data[selected_features_for_predict]
        index_comid = data['COMID']
        index_year = data['Year']
        index_month = data['Month']

        predictions = {i: [] for i in range(len(X))}
        for model in models:
            y_pred = model.predict(X)
            for idx, pred in enumerate(y_pred):
                predictions[idx].append(pred)

        average_predictions = np.array([np.mean(predictions[idx]) for idx in range(len(X))])
        std_predictions = np.array([np.std(predictions[idx]) for idx in range(len(X))])

        output_data = pd.DataFrame({
            'COMID': index_comid,
            'Year': index_year,
            'Month': index_month,
            'Pred': average_predictions,
            'Pred_std': std_predictions
        })

        output_filename = os.path.join(predict_output_folder, f"{target_name}_{xlsx_file.replace('.xlsx', '.csv')}")
        output_data.to_csv(output_filename, index=False, sep='\t')



if __name__ == "__main__":

    step4_train_and_save_models()

    step5_predict_nationwide()

    print("\n" + "=" * 60)
    print("=" * 60)
