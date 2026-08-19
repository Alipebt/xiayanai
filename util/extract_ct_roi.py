import os
import SimpleITK as sitk
import numpy as np
from pathlib import Path
import zipfile
import shutil


def extract_roi_from_dcm_with_labels(data_dir, output_dir):
    """
    使用SimpleITK从DICOM系列中提取ROI区域，并整合多个标注
    
    参数:
        data_dir: 数据根目录，包含 biaozhu 和 shuju 子目录
        output_dir: 输出目录，用于保存提取的ROI
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    biaozhu_dir = data_path / "CT标注"
    shuju_dir = data_path / "CT"
    
    # 遍历每个病例ID
    for case_id in os.listdir(biaozhu_dir):
        case_biaozhu_path = biaozhu_dir / case_id
        case_shuju_path = shuju_dir / case_id
        
        if not case_biaozhu_path.is_dir() or not case_shuju_path.is_dir():
            continue
        
        print(f"\n处理病例: {case_id}")
        
        # 遍历每个系列UID
        for series_uid in os.listdir(case_biaozhu_path):
            series_biaozhu_path = case_biaozhu_path / series_uid
            series_shuju_path = case_shuju_path / series_uid
            
            if not series_biaozhu_path.is_dir():
                continue
            
            # 遍历每个实例UID
            for instance_uid in os.listdir(series_biaozhu_path):
                instance_biaozhu_path = series_biaozhu_path / instance_uid
                instance_shuju_path = series_shuju_path / instance_uid
                
                if not instance_biaozhu_path.is_dir() or not instance_shuju_path.is_dir():
                    continue
                
                print(f"  处理系列: {series_uid}, 实例: {instance_uid}")
                
                # 创建临时目录用于提取zip文件
                temp_dir = output_path / "temp_extract"
                temp_dir.mkdir(exist_ok=True)
                
                # 读取DICOM系列
                dcm_files = list(instance_shuju_path.glob("*.dcm"))

                # 过滤掉包含括号的DICOM文件
                dcm_files = [f for f in dcm_files if '(' not in f.name and ')' not in f.name]

                if not dcm_files:
                    print(f"    未找到DICOM文件（过滤括号后），跳过")
                    continue

                print(f"    找到 {len(dcm_files)} 个DICOM文件（已过滤包含括号的文件）")

                # 读取DICOM系列
                try:
                    reader = sitk.ImageSeriesReader()
                    # 增强读取选项，处理非均匀采样
                    reader.MetaDataDictionaryArrayUpdateOn()
                    reader.LoadPrivateTagsOn()
                    
                    # 手动设置文件名列表（只包含没有括号的文件）
                    dicom_names = [str(f) for f in dcm_files]
                    # 按文件名排序，确保正确的切片顺序
                    dicom_names.sort()
                    reader.SetFileNames(dicom_names)
                    
                    # 执行读取，忽略非均匀采样警告
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        dcm_image = reader.Execute()
                    print(f"    DICOM图像尺寸: {dcm_image.GetSize()}")
                except Exception as e:
                    print(f"    读取DICOM失败: {e}")
                    continue
                
                # 收集所有nrrd标注文件（包括从zip文件中提取）
                nrrd_files = []
                zip_files_to_extract = []
                
                for annotator_folder in os.listdir(instance_biaozhu_path):
                    annotator_path = instance_biaozhu_path / annotator_folder
                    if annotator_path.is_dir():
                        for annotation_id in os.listdir(annotator_path):
                            annotation_path = annotator_path / annotation_id
                            if annotation_path.is_dir():
                                # 查找nrrd文件
                                nrrd_in_dir = list(annotation_path.glob("*.nrrd"))
                                nrrd_files.extend(nrrd_in_dir)
                                
                                # 查找zip文件
                                zip_files = list(annotation_path.glob("*.nrrd.zip"))
                                for zip_file in zip_files:
                                    zip_files_to_extract.append(zip_file)
                
                # 从zip文件中提取nrrd文件
                for zip_file in zip_files_to_extract:
                    try:
                        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                            # 提取所有nrrd文件到临时目录
                            extracted_files = []
                            for file_info in zip_ref.filelist:
                                if file_info.filename.endswith('.nrrd'):
                                    extract_path = temp_dir / file_info.filename
                                    extract_path.parent.mkdir(parents=True, exist_ok=True)
                                    with open(extract_path, 'wb') as f:
                                        f.write(zip_ref.read(file_info.filename))
                                    extracted_files.append(extract_path)
                                    nrrd_files.append(extract_path)
                            print(f"      从zip文件提取了 {len(extracted_files)} 个nrrd文件: {zip_file.name}")
                    except Exception as e:
                        print(f"      提取zip文件失败 {zip_file.name}: {e}")
                        continue
                
                if not nrrd_files:
                    print(f"    未找到nrrd标注文件，跳过")
                    continue
                
                print(f"    找到 {len(nrrd_files)} 个标注文件")
                
                # 整合所有标注
                combined_mask = None
                for nrrd_file in nrrd_files:
                    try:
                        # 读取nrrd标注
                        label_image = sitk.ReadImage(str(nrrd_file))
                        
                        # 如果标注图像与DICOM图像尺寸不匹配，跳过该标注
                        if label_image.GetSize() != dcm_image.GetSize():
                            dcm_slices = dcm_image.GetSize()[2]
                            label_slices = label_image.GetSize()[2]
                            print(f"      尺寸不匹配: {nrrd_file.name}, DICOM片数: {dcm_slices}, 标注片数: {label_slices}")
                            continue

                        # 转换为numpy数组进行点乘
                        label_array = sitk.GetArrayFromImage(label_image)
                        dcm_array = sitk.GetArrayFromImage(dcm_image)
                        
                        # 点乘：提取ROI区域（标注区域保留原始值，其他区域设为0）
                        roi_array = label_array * dcm_array
                        
                        # 转换回SimpleITK图像
                        roi_image = sitk.GetImageFromArray(roi_array)
                        roi_image.CopyInformation(dcm_image)
                        
                        # 如果是第一个标注，直接使用；否则累加
                        if combined_mask is None:
                            combined_mask = roi_image
                        else:
                            combined_array = sitk.GetArrayFromImage(combined_mask)
                            combined_array += roi_array
                            combined_mask = sitk.GetImageFromArray(combined_array)
                            combined_mask.CopyInformation(dcm_image)
                        
                        print(f"      处理标注: {nrrd_file.name}")
                        
                    except Exception as e:
                        print(f"      处理标注失败 {nrrd_file.name}: {e}")
                        continue
                
                if combined_mask is not None:
                    # 提取实例UID的后缀数字（例如: 1.2.840.113704.1.111.1792.1613626673.7 -> 7）
                    instance_suffix = instance_uid.split('.')[-1]
                    
                    # 创建病例ID子目录
                    case_output_dir = output_path / case_id
                    case_output_dir.mkdir(parents=True, exist_ok=True)
                    
                    # 保存整合后的ROI为.nii文件，命名为 病例ID+实例后缀
                    output_filename = f"{case_id}_{instance_suffix}.nii.gz"
                    output_file = case_output_dir / output_filename
                    sitk.WriteImage(combined_mask, str(output_file))
                    print(f"    保存整合ROI: {output_filename}")
                    
                    # 清理临时文件
                    if temp_dir.exists():
                        try:
                            shutil.rmtree(temp_dir)
                        except:
                            pass


def main():
    # 配置路径
    data_dir = r"/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/"
    output_dir = r"/home/ipmi2025/hyt/xiayanai/data/CT"
    
    print("开始提取ROI...")
    extract_roi_from_dcm_with_labels(data_dir, output_dir)
    print("\n完成！")


if __name__ == "__main__":
    main()