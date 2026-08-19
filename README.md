## README

```shell
python create_patches_fp.py --source ../../data/xiayanaiWSI/WSI_data/ --save_dir  ../../data/[WSI]/  --seg --patch --stitch --roi_dir /home/ipmi2025/hyt/xiayanai/xiayanai_surival/surv-mm/data/roi_annotations/
--patch_level 1

```

```shell
export HF_ENDPOINT=https://hf-mirror.com

```
```shell
CUDA_VISIBLE_DEVICES=2 python extract_features_fp.py --data_h5_dir /home/ipmi2025/hyt/xiayanai/data/[WSI]/ --data_slide_dir /home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data/ --csv_path /home/ipmi2025/hyt/xiayanai/data/[WSI]/process_list_autogen.csv --feat_dir /home/ipmi2025/hyt/xiayanai/data/[WSI]/features --batch_size 512  --slide_ext .mrxs
--model_name conch_v1
```
## conch:titan

- git clone https://github.com/mahmoodlab/TITAN.git

- cd TITAN

- pip install -e .

```shell
export HF_ENDPOINT=https://hf-mirror.com
```

download_titan

export CONCH_CKPT_PATH=/path/to/your/conch_checkpoint.pth
export CONCH_CKPT_PATH=/home/ipmi2025/hyt/xiayanai/xiayanai_surival/CLAM-master/conch_model/pytorch_model.bin



---
```shell

python create_patches_fp.py --source ../../data/xiayanaiWSI/WSI_data/ --save_dir  ../../data/[WSI]/  --seg --patch --stitch --roi_dir /home/ipmi2025/hyt/xiayanai/xiayanai_surival/surv-mm/data/roi_annotations/ --patch_level 1

CUDA_VISIBLE_DEVICES=2 python extract_features_fp.py --data_h5_dir /home/ipmi2025/hyt/xiayanai/data/WSI_lv2/ --data_slide_dir /home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data/ --csv_path /home/ipmi2025/hyt/xiayanai/data/WSI_lv2/process_list_autogen.csv --feat_dir /home/ipmi2025/hyt/xiayanai/xiayanai_surival/surv-mm/data/features/wsi_bags_lv2_conch_new/  --batch_size 512  --slide_ext .mrxs --model_name conch_v1




   python extract_wsi_thumbnails.py \
       --wsi_dir /home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data/ \
       --output_dir /home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/images/
```


```shell
conda activate nnunet

# nnUNet
export nnUNet_raw="/home/ipmi2025/hyt/xiayanai/data/CT-seg/dataset"
export nnUNet_preprocessed="/home/ipmi2025/hyt/xiayanai/data/CT-seg/preprocessed"
export nnUNet_results="/home/ipmi2025/hyt/xiayanai/xiayanai_surival/nnUNet-master/results/"

# 设置可见GPU
c
# 预处理数据
nnUNetv2_plan_and_preprocess -d 1 # 1: CT-seg,数据集
# 训练模型 2选1
nnUNetv2_train 1 3d_fullres 0 -device cuda
nnUNetv2_train 1 3d_lowres 0 -device cuda # 1 - 数据集 ID（Dataset001）
```

python generate_clinic_embedding.py     --input_csv datasets_csv/prompt_generate/1_template/hypopharynx_clinical_prompt_1.csv    --model MedAI-HS/med-gte-hybrid     --batch_size 64
