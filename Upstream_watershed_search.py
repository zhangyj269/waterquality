
import os
import geopandas as gpd
import numpy as np
import xarray as xr
from tqdm import tqdm

# =====================================================================

# =====================================================================
MERIT_cat_shpfile = r"MERIT_Hydro"          
Upstream_cat_shp = r"Upstream_cat_shp"     
os.makedirs(Upstream_cat_shp, exist_ok=True)

REGIONS = [
    {
        "riv_shp": os.path.join(MERIT_cat_shpfile, "pfaf_04_riv_3sMERIT_clip.shp"),   
        "cat_shp": os.path.join(MERIT_cat_shpfile, "pfaf_04_cat_3sMERIT_clip.shp"),   
        "out_shp": os.path.join(MERIT_cat_shpfile, "pfaf_04_cat_clip.shp"),           
    },
    {
        "riv_shp": os.path.join(MERIT_cat_shpfile, "pfaf_03_riv_3sMERIT_clip.shp"),   
        "cat_shp": os.path.join(MERIT_cat_shpfile, "pfaf_03_cat_3sMERIT_clip.shp"),   
        "out_shp": os.path.join(MERIT_cat_shpfile, "pfaf_03_cat_clip.shp"),           
    },
]


columns_to_link = ['COMID', 'DSLINKNO', 'USLINKNO1', 'USLINKNO2', 'Slope', 'Length', 'strmOrder']

def merge_river_attributes(riv_shp_path, cat_shp_path, output_shp_path):

    if os.path.exists(output_shp_path):
        return

    print(f"正在合并河段属性: {os.path.basename(riv_shp_path)} -> {os.path.basename(cat_shp_path)}")
    shp_riv = gpd.read_file(riv_shp_path)
    shp_cat = gpd.read_file(cat_shp_path)

    if 'COMID' not in shp_riv.columns or 'COMID' not in shp_cat.columns:
        raise ValueError("COMID noexist")

    shp_riv_selected = shp_riv[columns_to_link]
    merged_gdf = shp_cat.merge(shp_riv_selected, on='COMID', how='left')
    merged_gdf.to_file(output_shp_path)
    print(f" {output_shp_path} complete")



def process_basin(basins_gdf, hybas_id, output_nc_dir):

    current_row = basins_gdf[basins_gdf['LINKNO'] == hybas_id]
    if current_row.empty:
        return
    current_comid = current_row.iloc[0]['COMID']
    current_length = current_row.iloc[0]['Length']

    searched = set()
    to_search = [(hybas_id, 0)]  
    length_sum_dict = {}

    while to_search:
        next_down_id, current_path_length = to_search.pop(0)
        upstream_rows = basins_gdf[basins_gdf['DSLINKNO'] == next_down_id]

        for _, row in upstream_rows.iterrows():
            upstream_comid = row['COMID']
            accumulated = row['Length'] + current_path_length
            if upstream_comid not in length_sum_dict:
                length_sum_dict[upstream_comid] = 0
            length_sum_dict[upstream_comid] += accumulated

            if row['LINKNO'] not in searched:
                to_search.append((row['LINKNO'], accumulated))

        searched.add(next_down_id)


    for upstream_comid in length_sum_dict:
        length_sum_dict[upstream_comid] += current_length / 2
        upstream_length = basins_gdf[basins_gdf['COMID'] == upstream_comid]['Length'].values
        if len(upstream_length) > 0:
            length_sum_dict[upstream_comid] -= upstream_length[0] / 2

    length_sum_dict[current_comid] = current_length / 2

    if not length_sum_dict:
        return

    reciprocal_sum = sum(1.0 / d for d in length_sum_dict.values() if d > 0)
    if reciprocal_sum == 0:
        return

    comid_list = list(length_sum_dict.keys())
    weights = [(1.0 / d) / reciprocal_sum if d > 0 else 0 for d in length_sum_dict.values()]

    ds = xr.Dataset(
        {"LengthWeight": (["upstream_comid"], weights)},
        coords={"upstream_comid": comid_list}
    )

    output_nc_path = os.path.join(output_nc_dir, f"weight_{current_comid}.nc")

    try:
        if os.path.exists(output_nc_path):
            existing_ds = xr.open_dataset(output_nc_path)
            if ds.sizes['upstream_comid'] > existing_ds.sizes['upstream_comid']:
                existing_ds.close()
                os.remove(output_nc_path)
                ds.to_netcdf(output_nc_path)
            else:
                existing_ds.close()
        else:
            ds.to_netcdf(output_nc_path)
    except Exception as e:
        print(f"Error saving NC for COMID {current_comid}: {e}")


def compute_upstream_weights(merged_shp_path, output_nc_dir):

    os.makedirs(output_nc_dir, exist_ok=True)

    basins_gdf = gpd.read_file(merged_shp_path)

    for hybas_id in tqdm(basins_gdf['LINKNO'].unique(), desc="BFS upstream search"):
        process_basin(basins_gdf, hybas_id, output_nc_dir)


if __name__ == "__main__":

    output_nc_dir = os.path.join(Upstream_cat_shp, "LengthWeight_nc")

    for region in REGIONS:
        merge_river_attributes(
            riv_shp_path   = region["riv_shp"],
            cat_shp_path   = region["cat_shp"],
            output_shp_path= region["out_shp"]
        )

        compute_upstream_weights(
            merged_shp_path = region["out_shp"],
            output_nc_dir   = output_nc_dir
        )

    print("complete")
