"""根据 00_build_cohort.py 构建的临床数据，生成 SurvPGC 格式的临床 prompt CSV 模板文件.

输出格式完全兼容 generate_clinic_embedding.py（SurvPGC-main），包含以下字段：
  - patient_id
  - subtype_template  : 癌症类型（下咽癌 → Hypopharyngeal carcinoma）
  - age_template       : 年龄 "The age is {age} years old."
  - sex_template       : 性别 "This is a {male/female}."
  - stageedition_template : N/M/整合分期 (AJCC TNM)
  - multi_tumor_template : 多源性肿瘤
  - smoke_index_template  : 吸烟指数（支/日×年数）
  - drink_index_template  : 饮酒指数（每天克数×年数）
  - differentiation_template : 分化程度
  - scca_template      : SCCA 肿瘤标志物
  - cea_template       : CEA 肿瘤标志物
  - cyfra_template     : CYFRA 肿瘤标志物
  - albumin_template   : 白蛋白（g/L）

工作流：
  1. 读取 data/interim/master.csv（主表，含 patient_id/time/event）
  2. 读取原始临床 Excel（包含 TNM 分期、分化程度、肿瘤标志物等）
  3. 按 SurvPGC 模板格式拼接每条记录的临床字段
  4. 输出 CSV 到 data/interim/clinic_prompt_template.csv

Usage:
  python scripts/generate_clinic_template.py
  python scripts/generate_clinic_template.py --output data/interim/clinic_prompt_template.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"
CLINICAL_EXCEL = PROJECT_ROOT.parent / "data/clin_data.xlsx"

CLINICAL_FIELDS = [
    "subtype_template",
    "age_template",
    "sex_template",
    "stageedition_template",
    "multi_tumor_template",
    "smoke_index_template",
    "drink_index_template",
    "differentiation_template",
    "scca_template",
    "cea_template",
    "cyfra_template",
    "albumin_template",
]

CANCER_NAME = "Hypopharyngeal carcinoma"


def _parse_t_stage(value) -> str:
    if pd.isna(value):
        return "N/A"
    text = str(value).upper().strip().replace(" ", "")
    if "T4A" in text:
        return "T4a"
    for t in ["T4", "T3", "T2", "T1"]:
        if t in text:
            return t
    return "N/A"


def _parse_n_stage(value) -> str:
    if pd.isna(value):
        return "N/A"
    text = str(value).upper().strip().replace(" ", "")
    for n in ["N3", "N2", "N1", "N0"]:
        if n in text:
            return n
    return "N/A"


def _parse_m_stage(value) -> str:
    if pd.isna(value):
        return "N/A"
    text = str(value).upper().strip().replace(" ", "")
    if "M1" in text:
        return "M1"
    if "M0" in text:
        return "M0"
    return "N/A"


def _compute_ajcc_stage(t: str, n: str, m: str) -> str:
    if any(x == "N/A" for x in (t, n, m)):
        return "N/A"
    t_val = t[-1] if t != "N/A" else None
    n_val = n[-1] if n != "N/A" else None
    m_val = m[-1] if m != "N/A" else None
    if m_val == "1":
        return "Stage IV"
    if t_val == "1" and n_val == "0" and m_val == "0":
        return "Stage I"
    if t_val == "2" and n_val == "0" and m_val == "0":
        return "Stage II"
    if (t_val == "3" and n_val == "0" and m_val == "0") or n_val in ("1",):
        return "Stage III"
    return "Stage IV"


def _standardize_sex(value) -> str:
    if pd.isna(value):
        return "Unknown"
    try:
        v = int(value)
    except Exception:
        v = str(value).strip()
        if v in {"男", "male", "Male"}:
            return "male"
        if v in {"女", "female", "Female"}:
            return "female"
        return "Unknown"
    return "male" if v == 1 else "female" if v == 2 else "Unknown"


def _safe_template(template: str, **kwargs) -> str:
    """安全地格式化模板，缺失值用 N/A 代替。"""
    for k, v in kwargs.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            kwargs[k] = "N/A"
    try:
        return template.format(**kwargs)
    except Exception:
        return template


def _load_master(use_mice: bool = False) -> pd.DataFrame:
    """加载主表 master.csv。"""
    master_path = INTERIM_DIR / "master.csv"
    if not master_path.exists():
        raise FileNotFoundError(
            f"主表不存在：{master_path}\n"
            f"请先运行 scripts/00_build_cohort.py 构建数据集。"
        )
    df = pd.read_csv(master_path, dtype={"patient_id": str})
    df["patient_id"] = df["patient_id"].str.replace(r"\.0$", "", regex=True).str.strip()
    return df


def _load_clinical_excel(master_pids: set) -> pd.DataFrame:
    """加载并预处理原始临床 Excel。"""
    if not CLINICAL_EXCEL.exists():
        raise FileNotFoundError(
            f"临床数据 Excel 不存在：{CLINICAL_EXCEL}\n"
            f"请确认数据文件路径是否正确。"
        )
    PATIENT_ID_COL = "Unnamed: 1"
    df = pd.read_excel(CLINICAL_EXCEL, header=0, dtype={PATIENT_ID_COL: str})
    df = df.rename(columns={PATIENT_ID_COL: "patient_id"})
    df["patient_id"] = (
        df["patient_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )
    df = df[df["patient_id"].isin(master_pids)]
    df = df.drop_duplicates(subset="patient_id", keep="first")
    return df


def _standardize_binary_text(value) -> str:
    """将二值原始值转为可读文本。"""
    if pd.isna(value):
        return "Unknown"
    if isinstance(value, (int, float)):
        if value == 1.0:
            return "Yes"
        if value == 0.0:
            return "No"
    value_str = str(value).strip()
    if value_str in {"有", "是", "1", "阳性", "阳"}:
        return "Yes"
    if value_str in {"无", "否", "0", "阴性", "阴"}:
        return "No"
    return "Unknown"


def _parse_differentiation_text(value) -> str:
    """将分化程度转为可读文本。"""
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    mapping = {
        "高分化": "Well differentiated",
        "中高分化": "Moderate to Well differentiated",
        "中分化": "Moderately differentiated",
        "中低分化": "Moderate to Poorly differentiated",
        "低分化": "Poorly differentiated",
        "无": "Unknown",
    }
    return mapping.get(text, "Unknown")


def _parse_marker_text(value) -> str:
    """将肿瘤标志物值转为可读文本，处理 '未查'、'未做' 等情况。"""
    if pd.isna(value):
        return "Unknown"
    if isinstance(value, (int, float)):
        return f"{float(value)} ng/ml"
    text = str(value).strip()
    if text in {"未查", "未做", "未查 ", "未做 ", ""}:
        return "Unknown"
    try:
        return f"{float(text)} ng/ml"
    except ValueError:
        return "Unknown"


def build_template_dataframe(
    master: pd.DataFrame,
    clin_df: pd.DataFrame,
) -> pd.DataFrame:
    """根据 master 和临床 Excel 构建 SurvPGC 格式的 prompt DataFrame。"""
    clin_df = clin_df.set_index("patient_id")
    master_indexed = master.set_index("patient_id")

    t_col = "T（肿瘤大小"
    n_col = "N（淋巴结转移）"
    m_col = "M（远处转移）"

    records = []
    for pid in master["patient_id"]:
        row = {"patient_id": pid}

        age = master_indexed.loc[pid, "age"] if pid in master_indexed.index else np.nan
        age_val = int(age) if not pd.isna(age) else "N/A"

        sex_raw = master_indexed.loc[pid, "sex"] if pid in master_indexed.index else np.nan
        sex_str = _standardize_sex(sex_raw)

        row["subtype_template"] = _safe_template(
            "The sample belongs to subtype {subtype}.",
            subtype=CANCER_NAME,
        )
        row["age_template"] = _safe_template(
            "The age is {age} years old.",
            age=age_val,
        )
        row["sex_template"] = _safe_template(
            "This is a {sex}.",
            sex=sex_str,
        )

        if pid in clin_df.index:
            t_raw = clin_df.loc[pid].get(t_col, np.nan)
            n_raw = clin_df.loc[pid].get(n_col, np.nan)
            m_raw = clin_df.loc[pid].get(m_col, np.nan)
        else:
            t_raw = n_raw = m_raw = np.nan

        t_str = _parse_t_stage(t_raw)
        n_str = _parse_n_stage(n_raw)
        m_str = _parse_m_stage(m_raw)

        if t_str == "N/A" or n_str == "N/A" or m_str == "N/A":
            stage_str = "N/A"
        else:
            stage_str = _compute_ajcc_stage(t_str, n_str, m_str)

        row["stageedition_template"] = _safe_template(
            "The TNM stage is T={t}, N={n}, M={m}, AJCC stage: {ajcc}.",
            t=t_str,
            n=n_str,
            m=m_str,
            ajcc=stage_str,
        )

        # ── 新增临床字段 ──────────────────────────────────────────────
        multi_raw = clin_df.loc[pid, "多源性肿瘤"] if pid in clin_df.index else np.nan
        smoke_idx_raw = clin_df.loc[pid, "吸烟指数(支/日×吸烟年数)"] if pid in clin_df.index else np.nan
        drink_idx_raw = clin_df.loc[pid, "饮酒指数（每天饮酒克数×饮酒年数）白酒"] if pid in clin_df.index else np.nan
        diff_raw = clin_df.loc[pid, "分化程度（高、中、低、中高）"] if pid in clin_df.index else np.nan
        scca_raw = clin_df.loc[pid, "SCCA(ng/ml)"] if pid in clin_df.index else np.nan
        cea_raw = clin_df.loc[pid, "CEA(ng/ml)"] if pid in clin_df.index else np.nan
        cyfra_raw = clin_df.loc[pid, "CYFRA(ng/ml)"] if pid in clin_df.index else np.nan
        alb_raw = clin_df.loc[pid, "白蛋白（g/l）"] if pid in clin_df.index else np.nan

        row["multi_tumor_template"] = _safe_template(
            "The patient has a history of multiple primary tumors: {multi}.",
            multi=_standardize_binary_text(multi_raw),
        )

        if pd.notna(smoke_idx_raw):
            try:
                si_val = float(smoke_idx_raw)
                row["smoke_index_template"] = _safe_template(
                    "The patient's smoking index is {idx} cigarettes per day times years smoked.",
                    idx=si_val,
                )
            except (ValueError, TypeError):
                row["smoke_index_template"] = "N/A"
        else:
            row["smoke_index_template"] = "N/A"

        if pd.notna(drink_idx_raw):
            try:
                di_val = float(drink_idx_raw)
                row["drink_index_template"] = _safe_template(
                    "The patient's drinking index is {idx} grams per day times years drunk.",
                    idx=di_val,
                )
            except (ValueError, TypeError):
                row["drink_index_template"] = "N/A"
        else:
            row["drink_index_template"] = "N/A"

        row["differentiation_template"] = _safe_template(
            "The tumor differentiation grade is: {diff}.",
            diff=_parse_differentiation_text(diff_raw),
        )

        row["scca_template"] = _safe_template(
            "The serum SCCA level is: {scca}.",
            scca=_parse_marker_text(scca_raw),
        )
        row["cea_template"] = _safe_template(
            "The serum CEA level is: {cea}.",
            cea=_parse_marker_text(cea_raw),
        )
        row["cyfra_template"] = _safe_template(
            "The serum CYFRA21-1 level is: {cyfra}.",
            cyfra=_parse_marker_text(cyfra_raw),
        )

        if pd.notna(alb_raw):
            try:
                alb_val = float(alb_raw)
                row["albumin_template"] = _safe_template(
                    "The serum albumin level is {alb} g/L.",
                    alb=alb_val,
                )
            except (ValueError, TypeError):
                row["albumin_template"] = "N/A"
        else:
            row["albumin_template"] = "N/A"

        records.append(row)

    return pd.DataFrame(records, columns=["patient_id"] + CLINICAL_FIELDS)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="根据 00_build_cohort.py 构建的临床数据生成 SurvPGC 格式的 prompt CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(INTERIM_DIR / "clinic_prompt_template.csv"),
        help="输出 CSV 路径（默认: data/interim/clinic_prompt_template.csv）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("生成 SurvPGC 临床 Prompt 模板文件")
    print("=" * 60)

    master = _load_master()
    print(f"[OK] 主表加载完成：{len(master)} 条记录")

    clin_df = _load_clinical_excel(set(master["patient_id"]))
    print(f"[OK] 临床 Excel 加载完成：{len(clin_df)} 条记录")

    template_df = build_template_dataframe(master, clin_df)
    print(f"[OK] Prompt 模板生成完成：{len(template_df)} 条记录")
    print(f"[OK] 字段列表：{list(template_df.columns)}")

    output_path = Path(args.output)
    save_csv(template_df, output_path)
    print(f"[OK] 已保存至：{output_path}")

    print("\n前 3 条示例：")
    print(template_df.head(3).to_string(index=False))

    print("\n" + "=" * 60)
    print("提示：生成的 CSV 可直接用于 generate_clinic_embedding.py")
    print(f"  python {PROJECT_ROOT.parent / 'SurvPGC-main' / 'generate_clinic_embedding.py'} "
          f"--input_csv {output_path} --output_dir ./features_clinical")
    print("=" * 60)


if __name__ == "__main__":
    main()
