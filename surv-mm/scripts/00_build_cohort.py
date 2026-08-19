"""构建下咽癌多模态生存分析最小样例数据集."""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"
FEATURE_DIR = DATA_DIR / "features"
FOLLOWUP_CUTOFF_DATE = pd.Timestamp("2024-11-15")


CLINICAL_CSV = PROJECT_ROOT.parent / "test/data_merged/下咽癌数据_合并.csv"
PATIENT_ID_COL = "住院号"  # CSV 第二列（sub 表头为空，category 表头为"住院号"）
CT_INDEX_CSV = INTERIM_DIR / "ct_index.csv"

# CSV 列名映射：新 CSV 中带参考范围的列名 → 旧脚本中使用的列名
_COLUMN_RENAME = {
    "SCCA(ng/ml)（正常0-1.5）": "SCCA(ng/ml)",
    "CEA(ng/ml)（正常0-5）": "CEA(ng/ml)",
    "CYFRA(ng/ml)（正常0.1-3.3）": "CYFRA(ng/ml)",
    "白蛋白（g/l）（正常40-55）": "白蛋白（g/l）",
}


def _read_clinical_csv(csv_path: Path) -> pd.DataFrame:
    """读取合并后的临床 CSV 并展平 MultiIndex 表头为单层列名。

    CSV 有两行表头：第 1 行是大类名（category），第 2 行是子字段名（sub）。
    展平规则：
      - 子字段名非空时，使用子字段名作为列名
      - 子字段名为空或为 pandas 自动生成的 "Unnamed: N_level_1" 时，使用大类名作为列名
      - 重复列名自动添加后缀区分
      - 然后将带参考范围的列名映射回脚本内部使用的短列名
    """
    df = pd.read_csv(csv_path, header=[0, 1], dtype=str)

    # 展平 MultiIndex：优先用 sub 名（非空非 unnamed），否则用 category 名
    flat_cols = []
    for col in df.columns:
        cat = str(col[0]).strip()
        sub = str(col[1]).strip()
        # pandas 会为空的 sub header 自动生成 "Unnamed: N_level_1"
        if sub and not sub.startswith("Unnamed:"):
            flat_cols.append(sub)
        elif cat and not cat.startswith("Unnamed:"):
            flat_cols.append(cat)
        else:
            flat_cols.append(f"col_{len(flat_cols)}")

    # 处理重复列名：为重复列添加后缀 _dup1, _dup2...
    from collections import Counter
    seen: dict[str, int] = {}
    deduped = []
    for name in flat_cols:
        if name not in seen:
            seen[name] = 1
            deduped.append(name)
        else:
            seen[name] += 1
            deduped.append(f"{name}_dup{seen[name] - 1}")
            print(f"[CSV读取] 重复列名 \"{name}\" 已重命名为 \"{name}_dup{seen[name] - 1}\"")

    df.columns = deduped
    df = df.rename(columns=_COLUMN_RENAME)
    return df


def _warn_missing_file(file_path: Path, description: str) -> bool:
    """检查文件是否存在，不存在则发出警告。返回是否存在。"""
    if not file_path.exists():
        print(f"[警告] 缺少{description}：{file_path}")
        return False
    return True


def _check_input_files() -> None:
    """检查所有输入文件是否存在，发出警告。"""
    print("=" * 60)
    print("检查输入文件...")
    print("=" * 60)
    
    missing_count = 0
    
    if not _warn_missing_file(CLINICAL_CSV, "临床数据CSV"):
        missing_count += 1
    
    if not _warn_missing_file(CT_INDEX_CSV, "CT索引CSV"):
        missing_count += 1
    
    if missing_count > 0:
        print(f"[警告] 共有 {missing_count} 个输入文件缺失，某些模态将无法处理")
    else:
        print("[OK] 所有输入文件均已找到")
    print("=" * 60)


def _standardize_sex(value) -> int:
    if pd.isna(value):
        return -1
    try:
        value = int(value)
    except Exception:
        value = str(value)
        if value.strip() in {"男", "male", "Male"}:
            return 1
        if value.strip() in {"女", "female", "Female"}:
            return 2
        return -1
    return value


def _standardize_binary(value) -> float:
    """将二值原始值（有/无、1/0、阳/阴等）标准化为 1.0/0.0，缺失返回 np.nan。"""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    value_str = str(value).strip()
    if value_str in {"有", "是", "1", "阳性", "阳"}:
        return 1.0
    if value_str in {"无", "否", "0", "阴性", "阴"}:
        return 0.0
    return np.nan


def _get_wsi_patient_ids() -> set[str]:
    """从 WSI bag meta parquet 获取有 WSI 的患者 ID 集合."""
    wsi_meta_paths = [
        FEATURE_DIR / "wsi_bags_lv2_conch_new" / "wsi_bags_conch_v1_meta.parquet",
        FEATURE_DIR / "wsi_bags_conch_titan_meta.parquet",
        FEATURE_DIR / "wsi_bags_conch_lv2_roi_meta.parquet",
    ]
    for wsi_meta_path in wsi_meta_paths:
        if wsi_meta_path.exists():
            try:
                df = pd.read_parquet(wsi_meta_path)
                if "patient_id" not in df.columns:
                    return set()
                df["patient_id"] = df["patient_id"].astype(str).str.strip()
                df["patient_id"] = df["patient_id"].str.replace(r"\.0$", "", regex=True)
                valid_ids = df["patient_id"].dropna()
                valid_ids = valid_ids[valid_ids.str.lower() != "nan"]
                return set(valid_ids)
            except Exception:
                return set()
    print(f"[警告] 所有 WSI bag meta parquet 均不存在，has_wsi 将全部设为 False")
    return set()


def _get_ct_patient_ids() -> set[str]:
    """从ct_index.csv获取有CT的患者ID集合."""
    ct_index_path = CT_INDEX_CSV
    if not ct_index_path.exists():
        print(f"[警告] CT索引文件不存在：{ct_index_path}，has_ct将全部设为False")
        return set()
    try:
        df = pd.read_csv(ct_index_path)
        if "patient_id" not in df.columns:
            return set()
        df["patient_id"] = df["patient_id"].astype(str).str.strip()
        df["patient_id"] = df["patient_id"].str.replace(r"\.0$", "", regex=True)
        valid_ids = df["patient_id"].dropna()
        valid_ids = valid_ids[valid_ids.str.lower() != "nan"]
        return set(valid_ids)
    except Exception:
        return set()


def build_master(seed: int = 42) -> pd.DataFrame:
    if not CLINICAL_CSV.exists():
        raise FileNotFoundError(f"未找到临床CSV: {CLINICAL_CSV}")

    df = _read_clinical_csv(CLINICAL_CSV)
    df = df.rename(columns={PATIENT_ID_COL: "patient_id"})

    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["patient_id"] = df["patient_id"].str.replace(r"\.0$", "", regex=True)
    df = df.dropna(subset=["patient_id", "确诊时间"])
    df = df[df["patient_id"].str.lower() != "nan"]

    diag_date = pd.to_datetime(df["确诊时间"], errors="coerce")
    death_date = pd.to_datetime(df["死亡时间"], errors="coerce")

    # ── 生存时长：优先使用 CSV 中已有的列，缺失时回退到日期差值 ──
    #   - "生存时间（月）"：F1 原始列，按月计，已明确标注单位
    #   - "生存时间"：F2 原始列，数字=月数，"生存"=存活/删失
    #   - 以上均无时：用 死亡时间−确诊时间 或 cutoff−确诊时间
    cutoff = FOLLOWUP_CUTOFF_DATE

    def _parse_survival_months(raw):
        """从原始值中解析月数，非数值或为0时返回 NaN。"""
        if pd.isna(raw):
            return np.nan
        val = str(raw).strip()
        if val in {"生存", "不详", "nan", "", "0"}:
            return np.nan
        try:
            v = float(val)
            return v if v > 0 else np.nan
        except ValueError:
            return np.nan

    surv_f1 = df.get("生存时间（月）", pd.Series(np.nan, index=df.index))
    surv_f2 = df.get("生存时间", pd.Series(np.nan, index=df.index))

    months_f1 = surv_f1.apply(_parse_survival_months)
    months_f2 = surv_f2.apply(_parse_survival_months)

    # 优先 F1(月)，其次 F2，最后日期差值
    csv_months = months_f1.fillna(months_f2)

    # 日期差值（天），作为回退
    end_date = death_date.fillna(cutoff)
    calc_days = (end_date - diag_date).dt.days.astype(float)

    # 合并：CSV 列值优先，转换为天；日期差值直接使用整数天
    csv_available = csv_months.notna()
    df["time"] = csv_months.where(csv_available, np.nan) * 30.44
    df["time"] = df["time"].fillna(calc_days).round().astype(int)
    df["event"] = death_date.notna().astype(int)

    valid = ~diag_date.isna()
    df = df[valid].copy()
    death_date = death_date[valid]
    diag_date = diag_date[valid]

    valid_time = df["time"].notna() & (df["time"] > 0)
    df = df[valid_time].copy()
    death_date = death_date[valid_time]
    diag_date = diag_date[valid_time]

    df["time"] = df["time"].astype(int)
    df["event"] = death_date.notna().astype(int)

    # 打印生存时长来源统计
    csv_used = csv_months.loc[valid_time].notna().sum()
    calc_used = csv_months.loc[valid_time].isna().sum()
    print(f"[生存时长] CSV列提供: {csv_used}, 日期差值回退: {calc_used}")

    df["sex"] = df["性别（男1，女2）"].apply(_standardize_sex)
    df["age"] = pd.to_numeric(df["确诊年龄（year）"], errors="coerce")

    df["strat_group"] = diag_date.dt.year.astype(int).astype(str)

    columns = [
        "patient_id",
        "strat_group",
        "time",
        "event",
        "sex",
        "age",
    ]
    master = df[columns].drop_duplicates(subset=["patient_id"]).reset_index(drop=True)

    master["patient_id"] = master["patient_id"].astype(str).str.replace(r"\.0$", "", regex=True)

    rng = np.random.default_rng(seed)
    master["strat_group"] = master["strat_group"].replace({"nan": "global"})
    mask_global = master["strat_group"] == "global"
    master.loc[mask_global, "strat_group"] = rng.choice(
        ["global", "hospital_a", "hospital_b"], size=mask_global.sum()
    )

    wsi_ids = _get_wsi_patient_ids()
    ct_ids = _get_ct_patient_ids()
    master["has_wsi"] = master["patient_id"].isin(wsi_ids)
    master["has_ct"] = master["patient_id"].isin(ct_ids)

    return master


def _parse_t_stage(value: object) -> float:
    """解析 T 分期值，返回数值型分期（1-4，4a=4.5）。"""
    if pd.isna(value):
        return np.nan
    text = str(value).upper().strip().replace(" ", "")
    if "T4A" in text:
        return 4.5
    if "T4" in text:
        return 4.0
    for i in [3, 2, 1]:
        if f"T{i}" in text:
            return float(i)
    return np.nan


def _parse_n_stage(value: object) -> float:
    """解析 N 分期值，处理 N0/N1/N2/N2b/N2c/N3/Nx。"""
    if pd.isna(value):
        return np.nan
    text = str(value).upper().strip().replace(" ", "")
    # N2b/N2c 视为 N2（保留等距假设，临床分期精确性有限）
    if "N2" in text or "N3" in text or "N1" in text or "N0" in text:
        for i in [3, 2, 1, 0]:
            if f"N{i}" in text:
                return float(i)
    if "NX" in text:
        return np.nan
    return np.nan


def _parse_m_stage(value: object) -> float:
    """解析 M 分期值。"""
    if pd.isna(value):
        return np.nan
    text = str(value).upper().strip().replace(" ", "")
    if "M1" in text:
        return 1.0
    if "M0" in text:
        return 0.0
    return np.nan


def _parse_pTNM(value: object, marker: str) -> float:
    """从 pTNM 混合文本中提取指定分期。"""
    if not isinstance(value, str):
        return np.nan
    text = value.upper().replace("：", ":")
    match = re.search(rf"{marker}(\d+\.?\d*)", text)
    if match:
        return float(match.group(1))
    if re.search(rf"{marker}X", text):
        return np.nan
    return np.nan


def _standardize_binary(value) -> float:
    """将二值原始值（有/无、1/0、阳/阴等）标准化为 1.0/0.0，缺失返回 np.nan。"""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    value_str = str(value).strip()
    if value_str in {"有", "是", "1", "阳性", "阳"}:
        return 1.0
    if value_str in {"无", "否", "0", "阴性", "阴"}:
        return 0.0
    return np.nan


def _compute_ajcc_stage(t: float, n: float, m: float) -> float:
    """根据 T/N/M 计算 AJCC 临床分期（第8版）。

    分期规则（下咽癌）：
      I   : T1, N0, M0
      II  : T2, N0, M0
      III : T3, N0, M0 或 T1-3, N1, M0
      IVA : T4a, N0-1, M0 或 T1-4a, N2, M0
      IVB : T4b, 任何 N, M0 或 任何 T, N3, M0
      IVC : 任何 T, 任何 N, M1

    数值编码：I=1, II=2, III=3, IVA=4, IVB=4.5, IVC=5
    """
    if pd.isna(t) or pd.isna(n) or pd.isna(m):
        return np.nan

    # IVC: 远处转移
    if m == 1:
        return 5.0

    # IVB: T4b 或 N3
    if t >= 4.5 or n >= 3:
        return 4.5

    # IVA: T4a 或 N2
    if t >= 4.0 or n >= 2:
        return 4.0

    # III: T3 或 N1
    if t >= 3 or n >= 1:
        return 3.0

    # II: T2
    if t >= 2:
        return 2.0

    # I: T1, N0, M0
    if t >= 1:
        return 1.0

    return np.nan


def _parse_differentiation(value: object) -> float:
    """将分化程度映射为有序数值：高=1，低=5。"""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    mapping = {
        "高分化": 1.0,
        "中高分化": 2.0,
        "中分化": 3.0,
        "中低分化": 4.0,
        "低分化": 5.0,
        "无": 3.0,
    }
    return mapping.get(text, np.nan)


def build_clin_features(master: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """构建临床特征矩阵（无数据泄露版本）。

    特征设计原则：
      1. Ordinal TNM：T/N/M 各用单个有序数值编码，符合临床直觉
         T: 1→2→3→4(4.5)，缺失=X
         N: 0→1→2(2.5)→3，缺失=X
         M: 0/1
         AJCC 分期: I=1, II=2, III=3, IVA=4, IVB=4.5, IVC=5
         （T/N/M 任一存在即可计算，缺失值默认填充为 0）
      2. 分化程度：ordinal 数值编码（高分化=1 → 低分化=5）
      3. 新增肿瘤标志物：CYFRA、SCCA、CEA（对生存有预测价值）
      4. 新增白蛋白低值二值特征（Alb<35g/L，癌症恶病质指标）
      5. 临床交互特征：age × AJCC_stage、smoke × drink
      6. 每个新特征都附带 _missing 指示变量

    缺失值处理规则（避免数据泄露）：
      - 所有特征缺失值保留为 NaN，不做填充
      - 不进行 StandardScaler 标准化（避免用全量数据计算均值/标准差）
      - 下游模型负责原生处理 NaN（如 PyTorch 的 NaN handling，或数据集层面做 train/val split 后的填充）
    """
    df = _read_clinical_csv(CLINICAL_CSV)
    df = df.rename(columns={PATIENT_ID_COL: "patient_id"})
    df["patient_id"] = df["patient_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df = df[df["patient_id"].isin(set(master["patient_id"]))]
    # Guard against duplicate patient_ids in the clinical Excel (keep first occurrence)
    n_original = len(df)
    df = df.drop_duplicates(subset="patient_id", keep="first")
    if n_original > len(df):
        print(f"[警告] 临床数据中存在 {n_original - len(df)} 条重复 patient_id，已自动去重（保留首条）")
    df = df.set_index("patient_id")

    feat = pd.DataFrame(index=master["patient_id"])
    feat.index.name = "patient_id"

    # ─────────────────────────────────────────────────────────────────────────
    # 辅助函数
    # ─────────────────────────────────────────────────────────────────────────

    def _fill_with_indicator(
        raw_values: pd.Series,
        feat_index: pd.Index,
        feat_name: str,
    ) -> tuple[pd.Series, pd.Series]:
        """对有序数值型特征：缺失保留 NaN + 缺失指示变量（1=已知, 0=缺失）。

        不做中位数填充，避免数据泄露。下游模型负责原生处理 NaN。
        """
        reindexed = raw_values.reindex(feat_index)
        numeric = pd.to_numeric(reindexed, errors="coerce")
        missing_mask = numeric.isna()
        filled = numeric.copy()
        indicator = (~missing_mask).astype(float)
        filled.name = feat_name
        indicator.name = f"{feat_name}_missing"
        return filled, indicator

    def _binary_feat_and_indicator(
        raw_values: pd.Series,
        feat_index: pd.Index,
        feat_name: str,
    ) -> tuple[pd.Series, pd.Series]:
        """对二值特征：缺失填 0 + 缺失指示变量。"""
        reindexed = raw_values.reindex(feat_index)
        numeric = pd.to_numeric(reindexed, errors="coerce")
        missing_mask = numeric.isna()
        filled = numeric.fillna(0.0)
        indicator = (~missing_mask).astype(float)
        filled.name = feat_name
        indicator.name = f"{feat_name}_missing"
        return filled, indicator

    # ─────────────────────────────────────────────────────────────────────────
    # 1. 年龄：连续变量，StandardScaler 标准化
    # ─────────────────────────────────────────────────────────────────────────
    age_series = master.set_index("patient_id")["age"]
    age_filled, age_missing = _fill_with_indicator(
        age_series, feat.index, "feat_clin_age"
    )
    feat["feat_clin_age"] = age_filled
    feat["feat_clin_age_missing"] = age_missing

    # ─────────────────────────────────────────────────────────────────────────
    # 2. 性别：二值特征，缺失填 0（未知）
    # ─────────────────────────────────────────────────────────────────────────
    sex_series = master.set_index("patient_id")["sex"]
    sex_reindexed = sex_series.reindex(feat.index)
    sex_missing_mask = sex_reindexed.isna()
    sex_filled = sex_reindexed.fillna(0.0)
    feat["feat_clin_sex_male"] = (sex_filled == 1.0).astype(float)
    feat["feat_clin_sex_missing"] = (~sex_missing_mask).astype(float)

    # ─────────────────────────────────────────────────────────────────────────
    # 3. 二值特征（吸烟/饮酒/多源性肿瘤）
    # ─────────────────────────────────────────────────────────────────────────
    smoke_raw = df["吸烟史"].apply(_standardize_binary)
    drink_raw = df["饮酒史"].apply(_standardize_binary)
    multi_raw = df["多源性肿瘤"].apply(_standardize_binary)

    smoke_filled, smoke_missing = _binary_feat_and_indicator(
        pd.Series(smoke_raw.values, index=smoke_raw.index), feat.index, "feat_clin_smoke"
    )
    drink_filled, drink_missing = _binary_feat_and_indicator(
        pd.Series(drink_raw.values, index=drink_raw.index), feat.index, "feat_clin_drink"
    )
    multi_filled, multi_missing = _binary_feat_and_indicator(
        pd.Series(multi_raw.values, index=multi_raw.index), feat.index, "feat_clin_multi_tumor"
    )

    feat["feat_clin_smoke"] = smoke_filled
    feat["feat_clin_smoke_missing"] = smoke_missing
    feat["feat_clin_drink"] = drink_filled
    feat["feat_clin_drink_missing"] = drink_missing
    feat["feat_clin_multi_tumor"] = multi_filled
    feat["feat_clin_multi_tumor_missing"] = multi_missing

    # ─────────────────────────────────────────────────────────────────────────
    # 4. 吸烟指数 / 饮酒指数（连续变量，中位数填充）
    # ─────────────────────────────────────────────────────────────────────────
    def _numeric_feat(series: pd.Series, feat_index: pd.Index, feat_name: str):
        numeric = pd.to_numeric(series, errors="coerce")
        return _fill_with_indicator(
            pd.Series(numeric.values, index=series.index), feat_index, feat_name
        )

    smoke_idx_raw = df.get("吸烟指数(支/日×吸烟年数)")
    drink_idx_raw = df.get("饮酒指数（每天饮酒克数×饮酒年数）白酒")

    if smoke_idx_raw is not None:
        si_filled, si_missing = _numeric_feat(smoke_idx_raw, feat.index, "feat_clin_smoke_index")
    else:
        si_filled, si_missing = _fill_with_indicator(pd.Series(dtype=float), feat.index, "feat_clin_smoke_index")

    if drink_idx_raw is not None:
        di_filled, di_missing = _numeric_feat(drink_idx_raw, feat.index, "feat_clin_drink_index")
    else:
        di_filled, di_missing = _fill_with_indicator(pd.Series(dtype=float), feat.index, "feat_clin_drink_index")

    feat["feat_clin_smoke_index"] = si_filled
    feat["feat_clin_smoke_index_missing"] = si_missing
    feat["feat_clin_drink_index"] = di_filled
    feat["feat_clin_drink_index_missing"] = di_missing

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Ordinal TNM 分期（核心优化！）
    #    临床直觉：T↑ → 预后差；N↑ → 预后差；M=1 → 预后差
    #    用单个有序数值替代 One-Hot，符合等距假设，更适合线性模型
    # ─────────────────────────────────────────────────────────────────────────

    # 5a. T 分期
    t_col = "T（肿瘤大小"
    tnm_col = "病理分期pTNM"
    if t_col in df.columns:
        t_raw = df[t_col].apply(_parse_t_stage)
    else:
        t_raw = df[tnm_col].apply(lambda v: _parse_pTNM(v, "T"))
    feat["feat_clin_t_stage"], feat["feat_clin_t_stage_missing"] = \
        _fill_with_indicator(
            pd.Series(t_raw.values, index=t_raw.index), feat.index, "feat_clin_t_stage"
        )

    # 5b. N 分期
    n_col = "N（淋巴结转移）"
    if n_col in df.columns:
        n_raw = df[n_col].apply(_parse_n_stage)
    else:
        n_raw = df[tnm_col].apply(lambda v: _parse_pTNM(v, "N"))
    feat["feat_clin_n_stage"], feat["feat_clin_n_stage_missing"] = \
        _fill_with_indicator(
            pd.Series(n_raw.values, index=n_raw.index), feat.index, "feat_clin_n_stage"
        )

    # 5c. M 分期
    m_col = "M（远处转移）"
    if m_col in df.columns:
        m_raw = df[m_col].apply(_parse_m_stage)
    else:
        m_raw = df[tnm_col].apply(lambda v: _parse_pTNM(v, "M"))
    feat["feat_clin_m_stage"], feat["feat_clin_m_stage_missing"] = \
        _fill_with_indicator(
            pd.Series(m_raw.values, index=m_raw.index), feat.index, "feat_clin_m_stage"
        )

    # 5d. AJCC 临床分期（替代原来的 TNM_score）
    #    I=1, II=2, III=3, IVA=4, IVB=4.5, IVC=5
    #    只要 T/N/M 任一存在即可计算，缺失值默认填充为 0
    t_vals = feat["feat_clin_t_stage"]
    n_vals = feat["feat_clin_n_stage"]
    m_vals = feat["feat_clin_m_stage"]
    t_known = feat["feat_clin_t_stage_missing"] == 1
    n_known = feat["feat_clin_n_stage_missing"] == 1
    m_known = feat["feat_clin_m_stage_missing"] == 1
    can_compute_ajcc = t_known | n_known | m_known

    def _compute_ajcc_with_defaults(t, n, m):
        t = t if pd.notna(t) else 0.0
        n = n if pd.notna(n) else 0.0
        m = m if pd.notna(m) else 0.0
        return _compute_ajcc_stage(t, n, m)

    ajcc_list = [
        _compute_ajcc_with_defaults(t, n, m)
        for t, n, m in zip(t_vals, n_vals, m_vals)
    ]
    ajcc_series = pd.Series(ajcc_list, index=feat.index)
    feat["feat_clin_ajcc_stage"] = ajcc_series
    feat["feat_clin_ajcc_stage_missing"] = (~can_compute_ajcc).astype(float)

    # ─────────────────────────────────────────────────────────────────────────
    # 6. 分化程度（ordinal：高=1 → 低=5）
    #    合并 CSV 有两列分化：
    #      - "分化（校准）"：F2 重判读版本（337 非空），优先使用
    #      - "分化程度（高、中、低、中高）"：F1 原始版本（57 非空），回退使用
    # ─────────────────────────────────────────────────────────────────────────
    diff_calibrated = df.get("分化（校准）", pd.Series(dtype=float))
    diff_original = df.get("分化程度（高、中、低、中高）", pd.Series(dtype=float))

    diff_cal_parsed = diff_calibrated.apply(_parse_differentiation) if diff_calibrated is not None else pd.Series(np.nan, index=df.index)
    diff_orig_parsed = diff_original.apply(_parse_differentiation) if diff_original is not None else pd.Series(np.nan, index=df.index)

    # 优先取重判读版本，空值回退到原始版本
    diff_combined = diff_cal_parsed.fillna(diff_orig_parsed)
    feat["feat_clin_differentiation"], feat["feat_clin_differentiation_missing"] = \
        _fill_with_indicator(
            pd.Series(diff_combined.values, index=diff_combined.index),
            feat.index, "feat_clin_differentiation"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 7. 新增：肿瘤标志物（SCCA / CEA / CYFRA）
    #    这些标志物在癌症预后中有明确预测价值（文献支持）
    # ─────────────────────────────────────────────────────────────────────────

    def _parse_marker(series: pd.Series) -> pd.Series:
        """将 '未查' 等字符串转为 NaN，返回数值型 Series。"""
        return pd.to_numeric(series, errors="coerce")

    scca_raw = df["SCCA(ng/ml)"]
    cea_raw = df["CEA(ng/ml)"]
    cyfra_raw = df["CYFRA(ng/ml)"]

    if scca_raw is not None:
        scca_filled, scca_missing = _fill_with_indicator(
            _parse_marker(scca_raw), feat.index, "feat_clin_scca"
        )
    else:
        scca_filled, scca_missing = _fill_with_indicator(
            pd.Series(dtype=float), feat.index, "feat_clin_scca"
        )

    if cea_raw is not None:
        cea_filled, cea_missing = _fill_with_indicator(
            _parse_marker(cea_raw), feat.index, "feat_clin_cea"
        )
    else:
        cea_filled, cea_missing = _fill_with_indicator(
            pd.Series(dtype=float), feat.index, "feat_clin_cea"
        )

    if cyfra_raw is not None:
        cyfra_filled, cyfra_missing = _fill_with_indicator(
            _parse_marker(cyfra_raw), feat.index, "feat_clin_cyfra"
        )
    else:
        cyfra_filled, cyfra_missing = _fill_with_indicator(
            pd.Series(dtype=float), feat.index, "feat_clin_cyfra"
        )

    feat["feat_clin_scca"] = scca_filled
    feat["feat_clin_scca_missing"] = scca_missing
    feat["feat_clin_cea"] = cea_filled
    feat["feat_clin_cea_missing"] = cea_missing
    feat["feat_clin_cyfra"] = cyfra_filled
    feat["feat_clin_cyfra_missing"] = cyfra_missing

    # ─────────────────────────────────────────────────────────────────────────
    # 8. 新增：白蛋白低值二值特征（Alb < 35 g/L，癌症恶病质/营养不良指标）
    #    白蛋白低于35与预后不良相关（临床公认）
    # ─────────────────────────────────────────────────────────────────────────
    alb_raw = df.get("白蛋白（g/l）")
    if alb_raw is not None:
        alb_numeric = pd.to_numeric(alb_raw, errors="coerce")
        alb_reindexed = alb_numeric.reindex(feat.index)
        alb_missing_mask = alb_reindexed.isna()

        alb_low_raw = alb_reindexed.lt(35.0).astype("float")
        alb_low_raw = alb_low_raw.where(~alb_missing_mask, other=np.nan)
        alb_low_filled = alb_low_raw.copy()
        alb_low_indicator = (~alb_missing_mask).astype(float)
        feat["feat_clin_alb_low"] = alb_low_filled
        feat["feat_clin_alb_low_missing"] = alb_low_indicator
        feat["feat_clin_albumin"], feat["feat_clin_albumin_missing"] = \
            _fill_with_indicator(
                pd.Series(alb_reindexed.values, index=alb_reindexed.index),
                feat.index, "feat_clin_albumin"
            )
    else:
        dummy = pd.Series(np.nan, index=feat.index)
        feat["feat_clin_alb_low"] = dummy.copy()
        feat["feat_clin_alb_low_missing"] = pd.Series(0.0, index=feat.index)
        feat["feat_clin_albumin"], feat["feat_clin_albumin_missing"] = \
            _fill_with_indicator(dummy, feat.index, "feat_clin_albumin")

    # ─────────────────────────────────────────────────────────────────────────
    # 9. 临床交互特征
    #    age × TNM_score：年龄越大 + 分期越晚 → 预后越差
    #    smoke × drink：烟酒双暴露 vs 单暴露
    # ─────────────────────────────────────────────────────────────────────────
    # age × AJCC_stage：年龄越大 + 分期越晚 → 预后越差
    age_vals = feat["feat_clin_age"]
    ajcc_vals = feat["feat_clin_ajcc_stage"]
    ajcc_missing = feat["feat_clin_ajcc_stage_missing"] == 0
    age_ajcc_inter = age_vals * ajcc_vals
    age_ajcc_inter = age_ajcc_inter.where(~ajcc_missing, other=np.nan)
    age_ajcc_inter.name = "feat_clin_age_ajcc_interaction"
    feat["feat_clin_age_ajcc_interaction"] = age_ajcc_inter
    inter_age_missing = feat["feat_clin_age_missing"] == 0
    feat["feat_clin_age_ajcc_interaction_missing"] = (inter_age_missing | ajcc_missing).astype(float)

    # smoke × drink（双暴露标记）
    smoke_vals = feat["feat_clin_smoke"]
    drink_vals = feat["feat_clin_drink"]
    feat["feat_clin_smoke_drink_both"] = smoke_vals * drink_vals
    both_known = (feat["feat_clin_smoke_missing"] == 1) & (feat["feat_clin_drink_missing"] == 1)
    feat["feat_clin_smoke_drink_both_missing"] = (~both_known).astype(float)

    # ─────────────────────────────────────────────────────────────────────────
    # 10. 统计各特征缺失数量（调试用）
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[临床特征] 各特征列数据完整性统计:")
    for col in feat.columns:
        if col.endswith("_missing"):
            known = int(feat[col].sum())
            total = len(feat)
            missing = total - known
            src_col = col.replace("_missing", "")
            print(f"    {src_col}: 已知 {known}/{total}, 缺失 {missing}/{total}")
    print(f"[临床特征] 特征总数: {len(feat.columns)} 列（含 {sum(1 for c in feat.columns if c.endswith('_missing'))} 个缺失指示变量）")
    print(f"[临床特征] 样本数: {len(feat)} 行")

    feat = feat.reset_index()

    return feat


def build_ct_features(master: pd.DataFrame, dim: int = 32) -> pd.DataFrame:
    data = {
        "patient_id": master["patient_id"],
    }
    for i in range(dim):
        data[f"feat_ct_{i:03d}"] = np.zeros(len(master), dtype=float)
    return pd.DataFrame(data)


def build_wsi_placeholder(
    master: pd.DataFrame, dim: int = 64, seed: int = 42
) -> pd.DataFrame:
    """基于 bag meta 的 patient_id 生成 WSI placeholder 零向量。

    优先从 WSI bag meta parquet 读取患者 ID，确保与实际训练数据完全对齐。
    """
    wsi_meta_paths = [
        FEATURE_DIR / "wsi_bags_lv2_conch_new" / "wsi_bags_conch_v1_meta.parquet",
        FEATURE_DIR / "wsi_bags_conch_titan_meta.parquet",
        FEATURE_DIR / "wsi_bags_conch_lv2_roi_meta.parquet",
    ]
    wsi_meta_path = None
    for p in wsi_meta_paths:
        if p.exists():
            wsi_meta_path = p
            break

    if wsi_meta_path is None:
        print(f"[警告] WSI bag meta parquet 不存在，跳过 WSI 特征构建")
        return pd.DataFrame(columns=["patient_id"])

    wsi_meta = pd.read_parquet(wsi_meta_path)
    patients = wsi_meta["patient_id"].unique()
    feats = {"patient_id": patients}
    for i in range(dim):
        feats[f"feat_wsi_{i:03d}"] = np.zeros(len(patients), dtype=float)
    return pd.DataFrame(feats)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if "patient_id" in df.columns:
        df["patient_id"] = df["patient_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df.to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建最小样例数据集")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true", help="输出每个病人的原始数据与转换后值（前10例）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _check_input_files()
    master = build_master(seed=args.seed)
    save_csv(master, INTERIM_DIR / "master.csv")

    clin_feat = build_clin_features(master, verbose=args.verbose)
    save_parquet(clin_feat, FEATURE_DIR / "clin" / "clin_feats.parquet")

    ct_feat = build_ct_features(master)
    save_parquet(ct_feat, FEATURE_DIR / "ct" / "ct_feats.parquet")

    wsi_feat = build_wsi_placeholder(master)
    if not wsi_feat.empty:
        save_parquet(wsi_feat, FEATURE_DIR / "wsi" / "wsi_feats.parquet")

    print("master 与特征构建完成")


if __name__ == "__main__":
    main()
