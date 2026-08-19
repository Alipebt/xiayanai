"""从 clin_data.xlsx 提取 patient_id、病理号、病灶CT号，与 CT 文件夹及 WSI 匹配，生成 mapping 表格."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

CLINICAL_EXCEL = PROJECT_ROOT.parent / "data" / "clin_data.xlsx"
CT_IMAGES_DIR = Path("/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images")
WSI_DATA_DIR = Path("/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data")
WSI_MATCH_EXCEL = PROJECT_ROOT.parent / "data" / "wsi_match.xlsx"
OUTPUT_PATH = DATA_DIR / "data_map.csv"
FOLLOWUP_CUTOFF_DATE = pd.Timestamp("2024-11-15")


def main():
    # 1. 读取 CT 文件夹下的子目录名作为已存在的 ct_id 集合
    ct_ids_on_disk = {d.name for d in CT_IMAGES_DIR.iterdir() if d.is_dir()}

    # 2. 读取 WSI 目录下的子目录名（即 slide 名称），与 wsi_match.xlsx 匹配得到 extracted_id
    wsi_names_on_disk = {d.name for d in WSI_DATA_DIR.iterdir() if d.is_dir()}
    wsi_match = pd.read_excel(WSI_MATCH_EXCEL)
    # slide_name → extracted_id 映射（只保留有 extracted_id 的行）
    wsi_name_to_extracted = (
        wsi_match[["slide_name", "extracted_id"]]
        .dropna(subset=["extracted_id"])
        .set_index("slide_name")["extracted_id"]
        .astype(str)
        .to_dict()
    )
    # 磁盘上存在且在 wsi_match 中有 extracted_id 的 slide 集合
    wsi_ids_on_disk = {
        wsi_name_to_extracted[name]
        for name in wsi_names_on_disk
        if name in wsi_name_to_extracted
    }

    # 3. 读取临床数据，构建 mapping
    df = pd.read_excel(CLINICAL_EXCEL)
    patient_col = df.columns[1]
    mapping = df[[patient_col, "病理号", "病灶CT号"]].copy()
    mapping.columns = ["patient_id", "wsi_id", "ct_id"]
    mapping = mapping.dropna(subset=["patient_id"]).drop_duplicates().reset_index(drop=True)

    # 3a. 计算 time / event / group（参考 00_build_cohort.py）
    diag_date = pd.to_datetime(df["确诊时间"], errors="coerce")
    death_date = pd.to_datetime(df["死亡时间"], errors="coerce")
    cutoff = FOLLOWUP_CUTOFF_DATE

    time_days = (death_date.fillna(cutoff) - diag_date).dt.days
    valid_time = time_days.notna() & (time_days > 0)

    df_sub = df[valid_time].copy()
    df_sub["time"] = time_days[valid_time].astype(float)
    df_sub["event"] = death_date[valid_time].notna().astype(int)
    df_sub["group"] = "cohort"
    df_sub["patient_id"] = df_sub[patient_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    time_event = df_sub[["patient_id", "time", "event", "group"]].drop_duplicates(subset=["patient_id"])

    # 3b. 合并 time / event / group 到 mapping
    mapping["patient_id"] = mapping["patient_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    mapping = mapping.merge(time_event, on="patient_id", how="left")

    # 4. ct_exists
    mapping["ct_id_str"] = (
        mapping["ct_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    mapping["ct_exists"] = mapping["ct_id_str"].isin(ct_ids_on_disk)
    mapping.drop(columns=["ct_id_str"], inplace=True)

    # 5. wsi_exists（以 extracted_id 匹配 wsi_id）
    mapping["wsi_exists"] = mapping["wsi_id"].astype(str).isin(wsi_ids_on_disk)

    mapping.to_csv(OUTPUT_PATH, index=False, columns=[
        "patient_id", "group", "event", "time",
        "wsi_id", "wsi_exists",
        "ct_id", "ct_exists",
    ])
    n_ct = mapping["ct_exists"].sum()
    n_wsi = mapping["wsi_exists"].sum()
    n_has_time = mapping["time"].notna().sum()
    print(f"Mapping table saved to {OUTPUT_PATH} ({len(mapping)} records, {n_ct} with CT, {n_wsi} with WSI, {n_has_time} with time/event)")


if __name__ == "__main__":
    main()
