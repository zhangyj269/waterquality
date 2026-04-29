import os
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from joblib import Parallel, delayed

output_nc_dir = r"Upstream_cat_shp\LengthWeight_nc"

mean_values_dir = r"X_mean_values_organized"

X_IDW_data = r"X_IDW_data"                 
os.makedirs(X_IDW_data, exist_ok=True)
COLUMN_INDICES = np.arange(1, 8)

def compute_x_variables(nc_file_path, mean_values_df, column_indices, comid_to_index):
    try:
        ds = xr.open_dataset(nc_file_path)
    except Exception as e:
        return None, None

    weights = ds['LengthWeight'].values
    upstream_comids = ds['upstream_comid'].values
    ds.close()

    comid_str = os.path.basename(nc_file_path).split('_')[1].split('.')[0]

    total_values = np.zeros(len(column_indices))

    for i, up_comid in enumerate(upstream_comids):
        if up_comid in comid_to_index:
            idx = comid_to_index[up_comid]
            mean_vals = mean_values_df.iloc[idx, column_indices].values.astype(float)
            mean_vals = np.nan_to_num(mean_vals)  
            total_values += mean_vals * weights[i]

    return comid_str, total_values

if __name__ == "__main__":

    nc_files = [os.path.join(output_nc_dir, f) for f in os.listdir(output_nc_dir) if f.endswith('.nc')]
    print(f"共找到 {len(nc_files)} 个权重 NC 文件。")

    csv_files = [os.path.join(mean_values_dir, f) for f in os.listdir(mean_values_dir) if f.endswith('.csv')]
    csv_files.sort()
    print(f"共找到 {len(csv_files)} 个月度均值 CSV 文件。")

    for csv_file in csv_files:
        csv_basename = os.path.basename(csv_file)
        output_csv_path = os.path.join(X_IDW_data, csv_basename)

        if os.path.exists(output_csv_path):
            print(f"已存在，跳过: {csv_basename}")
            continue

        mean_values_df = pd.read_csv(csv_file)

        column_indices = COLUMN_INDICES
        max_col = mean_values_df.shape[1]
        column_indices = column_indices[column_indices < max_col]
        column_names = mean_values_df.columns[column_indices]

        comid_to_index = {comid: idx for idx, comid in enumerate(mean_values_df['COMID'])}

        batch_results = Parallel(n_jobs=8)(
            delayed(compute_x_variables)(nc_file, mean_values_df, column_indices, comid_to_index)
            for nc_file in tqdm(nc_files, desc=f"IDW weighting {csv_basename}")
        )
        all_results = {'COMID': []}
        for col in column_names:
            all_results[col] = []

        for comid_str, total_values in batch_results:
            if comid_str is not None:
                all_results['COMID'].append(comid_str)
                for idx, col in enumerate(column_names):
                    all_results[col].append(total_values[idx])

        final_df = pd.DataFrame(all_results)
        final_df.to_csv(output_csv_path, index=False)
        print(f" {output_csv_path} complete")

    print("complete")
