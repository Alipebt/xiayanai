# 40_train_cox.sh 模型架构图

## 图例

| 符号 | 含义 |
|------|------|
| ⊕ | 逐元素加法 (element-wise addition) — 残差连接、特征融合、损失求和 |
| ⊙ | 逐元素乘法 (element-wise multiplication) — 特征加权、masking |
| Ⓜ | 平均池化 (mean pooling) |
| Ⓢ | Softmax 操作 |

---

## 一、整体数据流与架构

```mermaid
flowchart TB
    subgraph RAW["输入数据 (3 模态)"]
        direction LR
        ct_raw["CT: 3D 切片序列<br/>slice_feats .npz"]
        wsi_raw["WSI: 病理切片 patches<br/>patch_feats .npz"]
        clin_raw["CLIN: 临床表格<br/>clin_feats .parquet"]
    end

    subgraph PREPROC["预处理 (仅用训练集统计量)"]
        impute["缺失值填充<br/>median"]
        scale["标准化<br/>standard"]
    end

    subgraph ENCODERS["Bag 聚合 (Hypergraph MIL)"]
        ct_hg["CT 超图编码器<br/>sequential mode<br/>窗口 ±2, 2层卷积 → 128"]
        wsi_hg["WSI 超图编码器<br/>knn mode<br/>k=8, cosine, 2层卷积 → 128"]
    end

    subgraph FUSION["融合模块 (MRePathLikeFusion, fusion_dim=128)"]
        proj["线性投影<br/>D_ct/D_wsi/D_clin → 128"]
        dyn_weight["动态模态加权<br/>mono-confidence + holo-confidence"]
        iaf["InteractiveAlignmentFusion<br/>Self-Attn (1层, 4头)"]
    end

    subgraph HEAD["预测头 (DeepSurvModule)"]
        linear128["Linear<br/>128 → 128"]
        relu128["ReLU"]
        drop128["Dropout(0.4)"]
        linear64["Linear<br/>128 → 64"]
        relu64["ReLU"]
        drop64["Dropout(0.4)"]
        linear1["Linear<br/>64 → 1"]
    end

    z_fused["z_fused [B, 128]"]
    risk["risk [B]"]
    time["time [B]"]
    event["event [B]"]

    subgraph LOSSES["损失计算"]
        direction TB
        cox_loss["Cox PH Loss<br/>Breslow 近似"]
        tv_loss["TV Loss<br/>CT 切片注意力平滑"]
        ct_loss["Contrastive Loss<br/>CT↔WSI InfoNCE"]
        al_loss["Alignment Loss<br/>z_joint ↔ z_ct/z_wsi MSE"]
        lambda1["⊙<br/>× λ₁=0.1"]
        lambda2["⊙<br/>× λ₂=0.1"]
        lambda3["⊙<br/>× λ₃=0.01"]
        total_plus["⊕"]
    end

    subgraph METRICS["指标评估 (每个 epoch 结束时)"]
        cindex["C-index<br/>Concordance Index"]
        ibs["IBS<br/>Integrated Brier Score"]
        auct["AUCT<br/>Time-dependent AUC"]
    end

    subgraph BACKWARD["反向传播"]
        grad_accum["梯度累积<br/>accumulate=8"]
        opt["AdamW<br/>lr=3e-4, wd=1e-3"]
        sched["Cosine Annealing LR<br/>+ Linear Warmup (250步)"]
    end

    %% ===== 数据流 =====
    ct_raw --> ct_hg
    wsi_raw --> wsi_hg
    ct_raw --> impute
    wsi_raw --> impute
    clin_raw --> impute
    impute --> scale

    ct_hg -->|"CT_agg [B,128]"| proj
    wsi_hg -->|"WSI_agg [B,128]"| proj
    scale -->|"CLIN_x [B,D_clin]"| proj

    proj --> dyn_weight
    dyn_weight --> iaf
    iaf --> z_fused

    z_fused --> linear128
    linear128 --> relu128
    relu128 --> drop128
    drop128 --> linear64
    linear64 --> relu64
    relu64 --> drop64
    drop64 --> linear1
    linear1 --> risk

    %% ===== 损失数据流 =====
    risk --> cox_loss
    time --> cox_loss
    event --> cox_loss

    ct_hg -->|"attn_weights"| tv_loss

    iaf -->|"z_ct, z_wsi"| ct_loss

    iaf -->|"z_joint, z_ct, z_wsi"| al_loss

    cox_loss --> total_plus
    tv_loss --> lambda1
    lambda1 --> total_plus
    ct_loss --> lambda2
    lambda2 --> total_plus
    al_loss --> lambda3
    lambda3 --> total_plus

    %% ===== 指标数据流 =====
    risk --> cindex
    time --> cindex
    event --> cindex
    risk --> ibs
    time --> ibs
    event --> ibs
    risk --> auct
    time --> auct
    event --> auct

    %% ===== 反向传播 =====
    total_plus --> grad_accum
    grad_accum --> opt
    opt --> sched

    style RAW fill:#e3f2fd,stroke:#1565c0
    style PREPROC fill:#fff3e0,stroke:#e65100
    style ENCODERS fill:#e8f5e9,stroke:#2e7d32
    style FUSION fill:#fff8e1,stroke:#f9a825
    style HEAD fill:#fce4ec,stroke:#c62828
    style LOSSES fill:#e0f2f1,stroke:#00695c
    style METRICS fill:#ede7f6,stroke:#4527a0
    style BACKWARD fill:#eceff1,stroke:#37474f
    style total_plus fill:#ffcdd2,stroke:#b71c1c,stroke-width:3px
    style lambda1 fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style lambda2 fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style lambda3 fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style risk fill:#ffcc80,stroke:#e65100,stroke-width:2px
    style z_fused fill:#ffcc80,stroke:#e65100,stroke-width:2px
```

---

## 二、CT 超图编码器（Sequential 模式）

```mermaid
flowchart TB
    in_bag["CT Bag [B,N,D_ct_bag]"]
    in_mask["mask [B,N]<br/>True=有效切片"]

    subgraph INCIDENCE["构建关联矩阵 H (Sequential)"]
        diff["计算绝对差值矩阵<br/>|i - j| [N,N]"]
        band["带状过滤<br/>|i - j| ≤ window(2)"]
        row_norm["行归一化<br/>÷ row_sum"]
        expand["expand 到 [B,N,N]"]
        mask_mat["mask ⊙ mask<br/>→ 有效节点对"]
        apply_mask["H = H ⊙ mask_mat"]
        isolate["孤立节点检测<br/>无邻居 → 自环"]
    end

    subgraph LAYER1["超图卷积 第1层 (D_ct_bag → 128)"]
        l1_linear["Linear<br/>D_ct_bag → 128"]
        l1_dv_sqrt["Dv⁻¹ᐟ²"]
        l1_de_inv["De⁻¹"]
        l1_norm_x["⊙<br/>x × Dv⁻¹ᐟ²"]
        l1_edge_feat["bmm<br/>H × norm_x"]
        l1_edge_weight["⊙<br/>edge_feat × De⁻¹"]
        l1_node_msg["bmm<br/>Hᵀ × edge_weight"]
        l1_norm_node["⊙<br/>node_msg × Dv⁻¹ᐟ²"]
        l1_bias["⊕<br/>+ bias"]
        l1_gelu["GELU"]
        l1_dropout["Dropout(0.2)"]
        l1_out["x₁ [B,N,128]"]
    end

    subgraph LAYER2["超图卷积 第2层 (128 → 128)"]
        l2_linear["Linear<br/>128 → 128"]
        l2_dv_sqrt["Dv⁻¹ᐟ²"]
        l2_de_inv["De⁻¹"]
        l2_norm_x["⊙<br/>x₁ × Dv⁻¹ᐟ²"]
        l2_edge_feat["bmm<br/>H × norm_x₁"]
        l2_edge_weight["⊙<br/>edge_feat × De⁻¹"]
        l2_node_msg["bmm<br/>Hᵀ × edge_weight"]
        l2_norm_node["⊙<br/>node_msg × Dv⁻¹ᐟ²"]
        l2_bias["⊕<br/>+ bias"]
        l2_gelu["GELU"]
        l2_dropout["Dropout(0.2)"]
        l2_out["x₂ [B,N,128]"]
    end

    subgraph POOL["Attention Pooling"]
        attn_net["Linear(128→128)<br/>Tanh<br/>Linear(128→1)"]
        attn_score["attn_scores [B,N]"]
        mask_neg["masked fill<br/>无效位 = -∞"]
        softmax["Ⓢ<br/>Softmax(dim=1)"]
        weight_sum["⊙<br/>加权求和<br/>Σ(attn × x₂)"]
    end

    out_dict["输出 Dict<br/>bag_repr [B,128]<br/>node_feats [B,N,128]<br/>attn_weights [B,N]"]

    %% --- H 矩阵构建 ---
    in_bag --> diff
    diff --> band
    band --> row_norm
    row_norm --> expand
    in_mask --> mask_mat
    expand --> apply_mask
    mask_mat --> apply_mask
    apply_mask --> isolate

    %% H 构建结果 —— 只构建一次，同时喂给两层卷积
    isolate -->|"H [B,N,N]"| l1_dv_sqrt
    isolate -->|"H"| l1_edge_feat
    isolate -->|"H"| l1_de_inv
    isolate -->|"H"| l2_dv_sqrt
    isolate -->|"H"| l2_edge_feat
    isolate -->|"H"| l2_de_inv

    %% --- 第1层超图卷积 (输入: bag_tensor) ---
    in_bag -->|"x [B,N,D_in]"| l1_linear
    l1_linear --> l1_norm_x
    l1_dv_sqrt --> l1_norm_x
    l1_norm_x --> l1_edge_feat
    l1_edge_feat --> l1_edge_weight
    l1_de_inv --> l1_edge_weight
    l1_edge_weight --> l1_node_msg
    l1_node_msg --> l1_norm_node
    l1_dv_sqrt --> l1_norm_node
    l1_norm_node --> l1_bias
    l1_bias --> l1_gelu
    l1_gelu --> l1_dropout
    l1_dropout --> l1_out

    %% --- 第2层超图卷积 (输入: x₁, 复用同一个 H) ---
    l1_out -->|"x₁ [B,N,128]"| l2_linear
    l2_linear --> l2_norm_x
    l2_dv_sqrt --> l2_norm_x
    l2_norm_x --> l2_edge_feat
    l2_edge_feat --> l2_edge_weight
    l2_de_inv --> l2_edge_weight
    l2_edge_weight --> l2_node_msg
    l2_node_msg --> l2_norm_node
    l2_dv_sqrt --> l2_norm_node
    l2_norm_node --> l2_bias
    l2_bias --> l2_gelu
    l2_gelu --> l2_dropout
    l2_dropout --> l2_out
    l2_edge_weight --> l2_node_msg
    l2_node_msg --> l2_norm_node
    l2_dv_sqrt --> l2_norm_node
    l2_norm_node --> l2_bias
    l2_bias --> l2_gelu
    l2_gelu --> l2_dropout
    l2_dropout --> l2_out

    %% --- Attention Pooling ---
    l2_out --> attn_net
    attn_net --> attn_score
    in_mask --> mask_neg
    attn_score --> mask_neg
    mask_neg --> softmax
    l2_out --> weight_sum
    softmax --> weight_sum
    weight_sum --> out_dict

    style in_bag fill:#c8e6c9,stroke:#2e7d32
    style in_mask fill:#c8e6c9,stroke:#2e7d32
    style INCIDENCE fill:#e8f5e9,stroke:#388e3c
    style LAYER1 fill:#dcedc8,stroke:#558b2f
    style LAYER2 fill:#c5e1a5,stroke:#558b2f
    style POOL fill:#aed581,stroke:#33691e
    style out_dict fill:#7cb342,stroke:#33691e
    style l1_out fill:#afb42b,stroke:#827717
    style l2_out fill:#afb42b,stroke:#827717
    style softmax fill:#fff9c4,stroke:#f9a825
    style l1_bias fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_norm_x fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_edge_weight fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_norm_node fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_bias fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_norm_x fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_edge_weight fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_norm_node fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
```

---

## 三、WSI 超图编码器（KNN 模式）

```mermaid
flowchart TB
    in_bag["WSI Bag [B,N,D_wsi_bag]"]
    in_mask["mask [B,N]"]

    subgraph INCIDENCE["构建关联矩阵 H (KNN)"]
        norm_l2["L2 Normalize<br/>X = X / |X|₂"]
        sim_mat["余弦相似度<br/>X × Xᵀ [B,N,N]"]
        mask_pair["有效节点对<br/>mask ⊙ maskᵀ"]
        remove_eye["去自环<br/>diag = False"]
        mask_sim["无效位 → -∞"]
        topk["TopK(k=8)<br/>topk + indices"]
        softmax_k["Ⓢ<br/>Softmax(dim=-1)"]
        scatter["scatter_add<br/>→ H [B,N,N]"]
        apply_final["H = H ⊙ mask_pair"]
    end

    subgraph LAYER1["超图卷积 第1层 (D_wsi_bag → 128)"]
        l1_linear["Linear<br/>D_wsi_bag → 128"]
        l1_dv_sqrt["Dv⁻¹ᐟ²"]
        l1_de_inv["De⁻¹"]
        l1_norm_x["⊙<br/>x × Dv⁻¹ᐟ²"]
        l1_edge_feat["bmm<br/>H × norm_x"]
        l1_edge_weight["⊙<br/>edge_feat × De⁻¹"]
        l1_node_msg["bmm<br/>Hᵀ × edge_weight"]
        l1_norm_node["⊙<br/>node_msg × Dv⁻¹ᐟ²"]
        l1_bias["⊕<br/>+ bias"]
        l1_gelu["GELU"]
        l1_dropout["Dropout(0.2)"]
        l1_out["x₁ [B,N,128]"]
    end

    subgraph LAYER2["超图卷积 第2层 (128 → 128)"]
        l2_linear["Linear<br/>128 → 128"]
        l2_dv_sqrt["Dv⁻¹ᐟ²"]
        l2_de_inv["De⁻¹"]
        l2_norm_x["⊙<br/>x₁ × Dv⁻¹ᐟ²"]
        l2_edge_feat["bmm<br/>H × norm_x₁"]
        l2_edge_weight["⊙<br/>edge_feat × De⁻¹"]
        l2_node_msg["bmm<br/>Hᵀ × edge_weight"]
        l2_norm_node["⊙<br/>node_msg × Dv⁻¹ᐟ²"]
        l2_bias["⊕<br/>+ bias"]
        l2_gelu["GELU"]
        l2_dropout["Dropout(0.2)"]
        l2_out["x₂ [B,N,128]"]
    end

    subgraph POOL["Attention Pooling"]
        attn_net["Linear(128→128)<br/>Tanh<br/>Linear(128→1)"]
        attn_score["attn_scores [B,N]"]
        mask_neg["masked fill<br/>无效位 = -∞"]
        softmax["Ⓢ<br/>Softmax(dim=1)"]
        weight_sum["⊙<br/>加权求和<br/>Σ(attn × x₂)"]
    end

    out_dict["输出<br/>bag_repr [B,128]<br/>node_feats [B,N,128]<br/>attn_weights [B,N]"]

    %% --- H 矩阵构建 ---
    in_bag --> norm_l2
    norm_l2 --> sim_mat
    in_mask --> mask_pair
    mask_pair --> remove_eye
    sim_mat --> mask_sim
    remove_eye --> mask_sim
    mask_sim --> topk
    topk --> softmax_k
    softmax_k --> scatter
    mask_pair --> apply_final
    scatter --> apply_final

    %% --- 第1层超图卷积 ---
    apply_final --> l1_linear
    in_bag --> l1_linear
    l1_linear --> l1_norm_x
    apply_final --> l1_dv_sqrt
    l1_dv_sqrt --> l1_norm_x
    l1_norm_x --> l1_edge_feat
    apply_final --> l1_edge_feat
    l1_edge_feat --> l1_edge_weight
    apply_final --> l1_de_inv
    l1_de_inv --> l1_edge_weight
    l1_edge_weight --> l1_node_msg
    l1_node_msg --> l1_norm_node
    l1_dv_sqrt --> l1_norm_node
    l1_norm_node --> l1_bias
    l1_bias --> l1_gelu
    l1_gelu --> l1_dropout
    l1_dropout --> l1_out

    %% --- 第2层超图卷积 ---
    l1_out --> l2_linear
    l2_linear --> l2_norm_x
    apply_final --> l2_dv_sqrt
    l2_dv_sqrt --> l2_norm_x
    l2_norm_x --> l2_edge_feat
    apply_final --> l2_edge_feat
    l2_edge_feat --> l2_edge_weight
    apply_final --> l2_de_inv
    l2_de_inv --> l2_edge_weight
    l2_edge_weight --> l2_node_msg
    l2_node_msg --> l2_norm_node
    l2_dv_sqrt --> l2_norm_node
    l2_norm_node --> l2_bias
    l2_bias --> l2_gelu
    l2_gelu --> l2_dropout
    l2_dropout --> l2_out

    %% --- Attention Pooling ---
    l2_out --> attn_net
    attn_net --> attn_score
    in_mask --> mask_neg
    attn_score --> mask_neg
    mask_neg --> softmax
    l2_out --> weight_sum
    softmax --> weight_sum
    weight_sum --> out_dict

    style in_bag fill:#c8e6c9,stroke:#2e7d32
    style INCIDENCE fill:#e8f5e9,stroke:#388e3c
    style LAYER1 fill:#dcedc8,stroke:#558b2f
    style LAYER2 fill:#c5e1a5,stroke:#558b2f
    style POOL fill:#aed581,stroke:#33691e
    style out_dict fill:#7cb342,stroke:#33691e
    style l1_out fill:#afb42b,stroke:#827717
    style l2_out fill:#afb42b,stroke:#827717
    style softmax_k fill:#fff9c4,stroke:#f9a825
    style softmax fill:#fff9c4,stroke:#f9a825
    style l1_bias fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_norm_x fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_edge_weight fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l1_norm_node fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_bias fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_norm_x fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_edge_weight fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style l2_norm_node fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
```

---

## 四、MRePath 融合模块

### 4.1 投影层

```mermaid
flowchart LR
    z_ct["z_ct<br/>[B, D_ct]"]
    z_wsi["z_wsi<br/>[B, D_wsi]"]
    z_clin["z_clin<br/>[B, D_clin]"]

    proj_ct["Linear<br/>D_ct → 128"]
    proj_wsi["Linear<br/>D_wsi → 128"]
    proj_clin["Linear<br/>D_clin → 128"]

    p_ct["[B, 128]"]
    p_wsi["[B, 128]"]
    p_clin["[B, 128]"]

    z_ct --> proj_ct --> p_ct
    z_wsi --> proj_wsi --> p_wsi
    z_clin --> proj_clin --> p_clin

    style proj_ct fill:#ffecb3,stroke:#ff8f00
    style proj_wsi fill:#ffecb3,stroke:#ff8f00
    style proj_clin fill:#ffecb3,stroke:#ff8f00
```

### 4.2 动态模态加权 (DynamicModalityWeighting)

```mermaid
flowchart TB
    subgraph MONO["Mono-Confidence (单模态置信度)"]
        subgraph CT_M["CT"]
            mlp_ct1["Linear<br/>128 → 64"]
            relu_ct["ReLU"]
            mlp_ct2["Linear<br/>64 → 1"]
            sp_ct["Softplus"]
        end
        subgraph WSI_M["WSI"]
            mlp_wsi1["Linear<br/>128 → 64"]
            relu_wsi["ReLU"]
            mlp_wsi2["Linear<br/>64 → 1"]
            sp_wsi["Softplus"]
        end
        subgraph CLIN_M["CLIN"]
            mlp_clin1["Linear<br/>128 → 64"]
            relu_clin["ReLU"]
            mlp_clin2["Linear<br/>64 → 1"]
            sp_clin["Softplus"]
        end
    end

    s_ct["s_ct [B,1]"]
    s_wsi["s_wsi [B,1]"]
    s_clin["s_clin [B,1]"]

    subgraph HOLO["Holo-Confidence (全局置信度)"]
        log_s["log(s + ε)"]
        sum_log["Σlog(s) [B,1]"]
        div["h = log(s) / Σlog(s)"]
    end

    h_ct["h_ct [B,1]"]
    h_wsi["h_wsi [B,1]"]
    h_clin["h_clin [B,1]"]

    merge_ct["⊕<br/>s_ct + h_ct"]
    merge_wsi["⊕<br/>s_wsi + h_wsi"]
    merge_clin["⊕<br/>s_clin + h_clin"]

    cat["Concat<br/>[B, 3]"]
    weight_softmax["Ⓢ<br/>Softmax(dim=-1)"]
    w_ct["w_ct [B,1]"]
    w_wsi["w_wsi [B,1]"]
    w_clin["w_clin [B,1]"]

    apply_ct["⊙<br/>z_ct × w_ct"]
    apply_wsi["⊙<br/>z_wsi × w_wsi"]
    apply_clin["⊙<br/>z_clin × w_clin"]

    p_ct --> mlp_ct1 --> relu_ct --> mlp_ct2 --> sp_ct --> s_ct
    p_wsi --> mlp_wsi1 --> relu_wsi --> mlp_wsi2 --> sp_wsi --> s_wsi
    p_clin --> mlp_clin1 --> relu_clin --> mlp_clin2 --> sp_clin --> s_clin

    s_ct --> log_s
    s_wsi --> log_s
    s_clin --> log_s
    log_s --> sum_log
    log_s --> div
    sum_log --> div
    div --> h_ct
    div --> h_wsi
    div --> h_clin

    s_ct --> merge_ct
    h_ct --> merge_ct
    s_wsi --> merge_wsi
    h_wsi --> merge_wsi
    s_clin --> merge_clin
    h_clin --> merge_clin

    merge_ct --> cat
    merge_wsi --> cat
    merge_clin --> cat
    cat --> weight_softmax
    weight_softmax --> w_ct
    weight_softmax --> w_wsi
    weight_softmax --> w_clin

    p_ct --> apply_ct
    w_ct --> apply_ct
    p_wsi --> apply_wsi
    w_wsi --> apply_wsi
    p_clin --> apply_clin
    w_clin --> apply_clin

    style MONO fill:#fff9c4,stroke:#f9a825
    style HOLO fill:#ffe082,stroke:#ff8f00
    style CT_M fill:#fff3e0,stroke:#e65100
    style WSI_M fill:#f3e5f5,stroke:#7b1fa2
    style CLIN_M fill:#e3f2fd,stroke:#1565c0
    style merge_ct fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style merge_wsi fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style merge_clin fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style apply_ct fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style apply_wsi fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style apply_clin fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style weight_softmax fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style cat fill:#c8e6c9,stroke:#2e7d32
```

### 4.3 跨模态交互融合 (InteractiveAlignmentFusion)

> **实现方式**: 使用 `nn.TransformerEncoder`（标准 **Self-Attention**），**没有**独立的 Cross-Attention 模块。
> 但因 3 个 token 分别代表 CT / WSI / CLIN 三个模态、共用同一个序列，Self-Attention **功能上实现了跨模态交互**：
> CT token 可以 attend WSI 和 CLIN，WSI 可以 attend CT 和 CLIN，CLIN 可以 attend CT 和 WSI。

```mermaid
flowchart TB
    weighted_ct["加权 x_ct [B,128]"]
    weighted_wsi["加权 x_wsi [B,128]"]
    weighted_clin["加权 x_clin [B,128]"]

    pool_ct["Ⓜ<br/>Mean Pool<br/>(如有 T 维)"]
    pool_wsi["Ⓜ<br/>Mean Pool<br/>(如有 T 维)"]
    pool_clin["Ⓜ<br/>Mean Pool<br/>(如有 T 维)"]

    stack["Stack → 3 个 Modality Token<br/>[CT | WSI | CLIN]<br/>shape: [B, 3, 128]"]

    subgraph SA_BLOCK["Self-Attention Block"]
        direction TB
        sa_input["输入: [B, 3, 128]"]
        qkv["Linear 投影<br/>→ Q, K, V<br/>各 [B, 4, 3, 32]<br/>(4 heads × 32 dim)"]
        qk["Q × Kᵀ / √32<br/>[B, 4, 3, 3]"]
        sa_mask["无 causal mask<br/>CT↔WSI↔CLIN 互相可见"]
        sa_softmax["Ⓢ<br/>Softmax(dim=-1)"]
        sa_weighted["⊙<br/>attn × V"]
        sa_concat["Concat heads<br/>[B, 3, 128]"]
        sa_proj["Linear<br/>128 → 128"]
        sa_dropout["Dropout(0.1)"]
        add1["⊕<br/>残差连接<br/>x + SA(x)"]
        ln1["LayerNorm"]
    end

    subgraph FFN_BLOCK["Feed-Forward Block"]
        direction TB
        ffn_input["输入: [B, 3, 128]"]
        ff1["Linear<br/>128 → 512"]
        relu["ReLU"]
        ff2["Linear<br/>512 → 128"]
        dropout_ff["Dropout(0.1)"]
        add2["⊕<br/>残差连接<br/>x + FFN(x)"]
        ln2["LayerNorm"]
    end

    tokens_out["[B, 3, 128]<br/>CT', WSI', CLIN'"]
    unstack["拆分回各模态<br/>z_ct' [B,128]<br/>z_wsi' [B,128]<br/>z_clin' [B,128]"]

    mean_pool["Ⓜ<br/>Mean(CT', WSI', CLIN')<br/>[B, 128]"]

    z_fused["z_fused [B, 128]<br/>→ 送入预测头"]
    extra_out["per_modality tokens<br/>→ 用于 Contrast/Align Loss"]

    weighted_ct --> pool_ct
    weighted_wsi --> pool_wsi
    weighted_clin --> pool_clin

    pool_ct --> stack
    pool_wsi --> stack
    pool_clin --> stack

    stack --> sa_input
    sa_input --> qkv
    qkv --> qk
    qk --> sa_softmax
    sa_mask -...->|"控制可见性"| sa_softmax
    qkv --> sa_weighted
    sa_softmax --> sa_weighted
    sa_weighted --> sa_concat
    sa_concat --> sa_proj
    sa_proj --> sa_dropout
    sa_input --> add1
    sa_dropout --> add1
    add1 --> ln1

    ln1 --> ffn_input
    ffn_input --> ff1
    ff1 --> relu
    relu --> ff2
    ff2 --> dropout_ff
    ffn_input --> add2
    dropout_ff --> add2
    add2 --> ln2
    ln2 --> tokens_out

    tokens_out --> mean_pool
    tokens_out --> unstack
    unstack --> extra_out
    mean_pool --> z_fused

    style SA_BLOCK fill:#c5cae9,stroke:#283593
    style FFN_BLOCK fill:#b3e5fc,stroke:#0277bd
    style sa_softmax fill:#fff9c4,stroke:#f9a825
    style sa_weighted fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style add1 fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style add2 fill:#ffcdd2,stroke:#b71c1c,stroke-width:2px
    style z_fused fill:#ffcc80,stroke:#e65100
    style extra_out fill:#b0bec5,stroke:#455a64
    style sa_mask fill:#ffecb3,stroke:#f57f17,stroke-dasharray: 5 5
```

#### Self-Attention 如何实现跨模态交互？

```
           CT token     WSI token    CLIN token
              │            │            │
        ┌─────┼────────────┼────────────┼─────┐
        │     ▼            ▼            ▼     │
        │  ┌──────┐   ┌──────┐   ┌──────┐   │
        │  │ Q_ct │   │Q_wsi │   │Q_clin│   │
        │  └──┬───┘   └──┬───┘   └──┬───┘   │
        │     ▼            ▼            ▼     │
        │  Q_ct · K_all   Q_wsi · K_all   Q_clin · K_all
        │     │            │            │     │
        │     ▼            ▼            ▼     │
        │  CT attends:   WSI attends:  CLIN attends:
        │  → CT (self)   → WSI (self)  → CLIN (self)
        │  → WSI (cross) → CT (cross)  → CT (cross)
        │  → CLIN(cross) → CLIN(cross) → WSI (cross)
        └─────────────────┬───────────────────┘
                          │
                    加权聚合后的 z_ct', z_wsi', z_clin'
                    每个 token 都融合了其他模态的信息
```

核心点：**没有显式 Cross-Attention 层，但 Self-Attention 在跨模态 token 序列上的效果等价于 all-pair 跨模态交互。** 最终 `z_fused = Mean(3 tokens)` 聚合了所有模态的交互信息。

---

## 五、预测头 (MLPSurv / DeepSurvModule)

```mermaid
flowchart LR
    z_fused["z_fused [B,128]"]

    linear1["Linear<br/>128 → 128"]
    relu1["ReLU"]
    drop1["Dropout(0.4)"]
    linear2["Linear<br/>128 → 64"]
    relu2["ReLU"]
    drop2["Dropout(0.4)"]
    linear3["Linear<br/>64 → 1"]

    risk["risk [B]<br/>值越大 → 预后越差"]

    z_fused --> linear1 --> relu1 --> drop1 --> linear2 --> relu2 --> drop2 --> linear3 --> risk

    style z_fused fill:#ffcc80,stroke:#e65100
    style risk fill:#ef9a9a,stroke:#c62828
```

---

## 六、损失函数组合

```mermaid
flowchart TB
    risk["risk [B]"]
    time["time [B]"]
    event["event [B]"]

    subgraph COX["Cox Partial Likelihood (主损失)"]
        sort["按 time 降序排列"]
        exp_risk["exp(risk) [B]"]
        cumsum["cumsum(exp_risk)"]
        log_cum["log(cumsum + ε)"]
        partial["partial = (risk - log_cum) × event"]
        neg_mean["-mean(partial) /<br/>clamp(Σevent, 1)"]
    end

    cox_loss["Cox Loss"]

    subgraph TV["TV Loss (CT 切片平滑)"]
        tv_diff["|attn[n+1] - attn[n]|"]
        tv_mask["valid × mask"]
        tv_mean["mean over transitions"]
    end

    tv_loss["TV Loss"]

    subgraph CONT["Contrastive Loss (CT↔WSI)"]
        z_ct_norm["L2 Norm(z_ct)"]
        z_wsi_norm["L2 Norm(z_wsi)"]
        logits["z_ct · z_wsiᵀ / τ"]
        ce1["CE(logits, labels)"]
        ce2["CE(logitsᵀ, labels)"]
    end

    ct_loss["0.5 × (CE1 + CE2)"]

    subgraph ALIGN["Alignment Loss"]
        mse1["MSE(z_joint, z_ct)"]
        mse2["MSE(z_joint, z_wsi)"]
    end

    align_loss["Align Loss"]

    total["⊕<br/>Total = Cox<br/>+ 0.1 × TV<br/>+ 0.1 × Contrast<br/>+ 0.01 × Align"]

    risk --> sort
    time --> sort
    event --> sort
    sort --> exp_risk
    exp_risk --> cumsum
    cumsum --> log_cum
    sort --> partial
    log_cum --> partial
    event --> partial
    partial --> neg_mean --> cox_loss

    tv_diff --> tv_mask --> tv_mean --> tv_loss

    z_ct_norm --> logits
    z_wsi_norm --> logits
    logits --> ce1
    logits --> ce2
    ce1 --> ct_loss
    ce2 --> ct_loss

    mse1 --> align_loss
    mse2 --> align_loss

    cox_loss --> total
    tv_loss --> total
    ct_loss --> total
    align_loss --> total

    style COX fill:#e8f5e9,stroke:#2e7d32
    style TV fill:#fff3e0,stroke:#e65100
    style CONT fill:#e3f2fd,stroke:#1565c0
    style ALIGN fill:#f3e5f5,stroke:#7b1fa2
    style total fill:#ffcdd2,stroke:#b71c1c,stroke-width:3px
```

---

## 七、训练循环

```mermaid
flowchart TB
    epoch["For each Epoch (max 200)"]
    batch["For each Batch (size=6)"]

    forward["前向传播<br/>modal_x + bag → Agg → Fusion → Head → risk"]
    loss_calc["计算 Total Loss<br/>= Cox + λ₁TV + λ₂Contrast + λ₃Align"]
    backward["反向传播<br/>(每 8 个 batch 累积后更新)"]
    grad_check["梯度监控<br/>范数 / 排序变化检测"]

    epoch_end["Epoch End"]
    train_metrics["计算 Train C-index, IBS"]
    val_metrics["计算 Val C-index, IBS"]
    patience["检查 EarlyStopping<br/>monitor: val_cindex<br/>patience: 30, min_delta: 0.005"]
    lr_step["LR 调度<br/>Cosine Annealing<br/>+ Linear Warmup"]

    epoch --> batch
    batch --> forward
    forward --> loss_calc
    loss_calc --> backward
    backward --> grad_check
    grad_check --> batch
    batch -->|"所有 batch 结束"| epoch_end
    epoch_end --> train_metrics
    epoch_end --> val_metrics
    train_metrics --> lr_step
    val_metrics --> patience
    val_metrics --> lr_step
    patience -->|"不再改善"| stop["🛑 停止训练"]
    patience -->|"继续"| epoch
    lr_step --> epoch

    style epoch fill:#e3f2fd,stroke:#1565c0
    style forward fill:#e8f5e9,stroke:#2e7d32
    style loss_calc fill:#e0f2f1,stroke:#00695c
    style backward fill:#fce4ec,stroke:#c62828
    style stop fill:#ef9a9a,stroke:#c62828
```

---

## 附录 A: 关键维度对照表

| 模块 | 输入 | 输出 | 近似参数量 |
|------|------|------|-----------|
| CT HypergraphConv (2层) | [B,N_slice,D_ct_bag] → [B,N_slice,128] | bag_repr [B,128] | D_ct_bag×128×2 + bias |
| WSI HypergraphConv (2层) | [B,N_patch,D_wsi_bag] → [B,N_patch,128] | bag_repr [B,128] | D_wsi_bag×128×2 + bias |
| Linear 投影 (×3 模态) | D_mod → 128 | [B,128] | (D_ct+D_wsi+D_clin)×128 |
| Mono-MLP (×3) | 128 → 64 → 1 | [B,1] | 3×(128×64+64×1) |
| Transformer Encoder (×1) | [B,3,128] | [B,3,128] | 4×128²×4 (MHA) + 128×512×2 (FFN) |
| MLPSurv Head | [B,128] | [B,1] | 128×128 + 128×64 + 64×1 |

## 附录 B: 损失函数公式

| 损失 | 数学表达式 | 权重 | 作用 |
|------|-----------|------|------|
| **Cox PH** | $-\frac{1}{\sum \delta_i}\sum_{i:\delta_i=1}\left(r_i - \log\sum_{j:t_j \ge t_i} e^{r_j}\right)$ | 1.0 | 主损失：生存排序 |
| **TV** | $\frac{1}{B}\sum_b \frac{1}{N_v}\sum_{n=1}^{N-1} \vert a_{n+1}-a_n \vert \cdot \mathbb{1}[valid_{n,n+1}]$ | 0.1 | CT 切片注意力平滑约束 |
| **Contrast** | $\frac{1}{2}\left[\text{CE}\left(\frac{Z_{ct}Z_{wsi}^T}{\tau}, I\right) + \text{CE}\left(\frac{Z_{wsi}Z_{ct}^T}{\tau}, I\right)\right]$ | 0.1 | 多模态对比对齐 |
| **Align** | $\text{MSE}(z_{joint}, z_{ct}) + \text{MSE}(z_{joint}, z_{wsi})$ | 0.01 | 联合表示一致性约束 |
