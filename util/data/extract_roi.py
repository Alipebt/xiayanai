import os
import sys
import numpy as np
import nibabel as nib
import csv
import SimpleITK as sitk
from tqdm import tqdm


def find_image_for_label(label_name, image_dir):
    # label_name example: C1317951_25_L-AN_label.nii.gz -> find *_25_*_image.nii.gz
    base = os.path.basename(label_name)
    parts = base.split('_')
    # If no second field, treat label as having only patient id and match by patient prefix
    if len(parts) < 2:
        patient = parts[0]
        for root, dirs, files in os.walk(image_dir):
            for f in files:
                if (f.endswith('_image.nii') or f.endswith('_image.nii.gz')):
                    fparts = f.split('_')
                    if len(fparts) >= 1 and fparts[0] == patient:
                        return os.path.join(root, f)
        return None

    # If second field exists but is not numeric, ignore it and match by patient
    if not parts[1].isdigit():
        patient = parts[0]
        for root, dirs, files in os.walk(image_dir):
            for f in files:
                if (f.endswith('_image.nii') or f.endswith('_image.nii.gz')):
                    fparts = f.split('_')
                    if len(fparts) >= 1 and fparts[0] == patient:
                        return os.path.join(root, f)
        return None

    patient = parts[0]
    idx = parts[1]
    # First try to find exact match with patient and index
    for root, dirs, files in os.walk(image_dir):
        for f in files:
            if (f.endswith('_image.nii') or f.endswith('_image.nii.gz')):
                if ('_' + idx + '_') in f and patient in f:
                    return os.path.join(root, f)
                fparts = f.split('_')
                if len(fparts) >= 2 and fparts[0] == patient and fparts[1] == idx:
                    return os.path.join(root, f)
    # If exact match not found, try to find any image for the patient
    for root, dirs, files in os.walk(image_dir):
        for f in files:
            if (f.endswith('_image.nii') or f.endswith('_image.nii.gz')):
                fparts = f.split('_')
                if len(fparts) >= 1 and fparts[0] == patient:
                    return os.path.join(root, f)
    return None


def group_labels_by_index(label_dir):
    groups = {}
    for root, dirs, files in os.walk(label_dir):
        for f in files:
            if not (f.endswith('.nii') or f.endswith('.nii.gz')):
                continue
            parts = f.split('_')
            # If label filename has only one field, use patient-only key
            if len(parts) < 2:
                key = parts[0]
            else:
                # if second field is non-numeric, group by patient only
                if not parts[1].isdigit():
                    key = parts[0]
                else:
                    key = parts[0] + '_' + parts[1]
            groups.setdefault(key, []).append(os.path.join(root, f))
    return groups


def bbox_from_mask(mask):
    coords = np.array(np.nonzero(mask))
    if coords.size == 0:
        return None
    mins = coords.min(axis=1)
    maxs = coords.max(axis=1)
    return mins, maxs


def crop_array(arr, mins, maxs, pad=5):
    shape = arr.shape
    slices = []
    for d in range(arr.ndim):
        start = max(0, mins[d] - pad)
        end = min(shape[d] - 1, maxs[d] + pad) + 1
        slices.append(slice(start, end))
    return arr[tuple(slices)], slices


def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)


def process(label_path, image_dir, out_dir, pad=5):
    img_path = find_image_for_label(label_path, image_dir)
    if img_path is None:
        print(f"No matching image found for label {label_path}")
        return

    lab_nii = nib.load(label_path)
    lab = lab_nii.get_fdata().astype(np.uint8)

    if lab.max() == 0:
        print(f"Label {label_path} is empty, skipping.")
        return

    img_nii = nib.load(img_path)
    img = img_nii.get_fdata()

    # Build output names
    base_label = os.path.splitext(os.path.basename(label_path))[0]
    if base_label.endswith('.nii'):
        base_label = os.path.splitext(base_label)[0]

    ensure_dir(out_dir)

    # Only mask mode: element-wise multiply to keep original volume size
    masked = img * (lab > 0)
    out_img_name = base_label + '_masked.nii.gz'
    out_lab_name = base_label + '_roi_label.nii.gz'

    out_img_path = os.path.join(out_dir, out_img_name)

    out_img_nii = nib.Nifti1Image(masked, img_nii.affine, header=img_nii.header)

    nib.save(out_img_nii, out_img_path)

    print(f"Saved masked image: {out_img_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Extract ROI from CT using label masks.')
    parser.add_argument('--image-dir', default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images/', help='Directory containing CT image files')
    parser.add_argument('--label-dir', default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/labels/', help='Directory containing label files')
    parser.add_argument('--out-dir', default='/home/ipmi2025/hyt/xiayanai/data/CT-roi/', help='Output directory')
    parser.add_argument('--pad', type=int, default=5, help='Padding (voxels) around bbox')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing files')
    parser.add_argument('--resample', action='store_true', help='Enable resampling for shape mismatch')

    args = parser.parse_args()

    image_dir = args.image_dir
    label_dir = args.label_dir
    out_dir = args.out_dir
    overwrite = args.overwrite

    if not os.path.isdir(image_dir) or not os.path.isdir(label_dir):
        print('image-dir or label-dir not found or not a directory')
        sys.exit(1)

    groups = group_labels_by_index(label_dir)
    if not groups:
        print('No label files found in label-dir')
        sys.exit(1)

    print(f'Processing {len(groups)} groups...')
    results = []
    for key, lab_list in tqdm(groups.items(), total=len(groups)):
        try:
            # create combined mask path list and call a new combined process
            result = process_combined(key, lab_list, image_dir, out_dir, overwrite, args.resample)
            if result:
                key_result, label_paths_result, img_path_result, out_img_path_result, resampled_labels_result = result
                results.append({
                    'key': key_result,
                    'label_paths': ';'.join(label_paths_result),
                    'resampled_labels': ';'.join(resampled_labels_result),
                    'image_path': img_path_result,
                    'output_path': out_img_path_result
                })
        except Exception as e:
            print(f'Error processing group {key}: {e}')
    
    # Generate CSV file
    csv_path = os.path.join(out_dir, 'matching_relationships.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['key', 'patient_id', 'label_paths', 'resampled_labels', 'image_path', 'output_path']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            # Extract patient ID from key
            patient_id = result['key'].split('_')[0]
            # Add patient_id to the result
            result['patient_id'] = patient_id
            writer.writerow(result)
    
    print(f'Generated matching relationships CSV: {csv_path}')
    print('Processing completed!')


def process_combined(key, label_paths, image_dir, out_dir, overwrite=False, resample=False):
    # key example: C1317951_25
    # find image by using first label filename
    img_path = find_image_for_label(label_paths[0], image_dir)
    if img_path is None:
        print(f"No matching image found for labels {label_paths}")
        return

    # Extract patient ID from key
    patient_id = key.split('_')[0]
    
    # Create patient-specific output directory
    patient_out_dir = os.path.join(out_dir, patient_id)
    
    # Check if output file exists FIRST, before any processing
    out_img_name = key + '_masked.nii.gz'
    out_img_path = os.path.join(patient_out_dir, out_img_name)
    
    if os.path.exists(out_img_path):
        if overwrite:
            pass
        else:
            print(f"Output file {out_img_path} already exists, skipping (use --overwrite to force)")
            return

    img_nii = nib.load(img_path)
    img = img_nii.get_fdata()

    # build combined mask
    combined = np.zeros(img.shape, dtype=np.uint8)
    valid_labels = 0
    resampled_labels = []
    for lp in label_paths:
        lab_nii = nib.load(lp)
        lab = lab_nii.get_fdata()
        
        # Check if shapes match
        if lab.shape != combined.shape:
            if resample:
                print(f"Label {lp} shape {lab.shape} doesn't match image shape {combined.shape}, resampling...")
                try:
                    # Convert nibabel images to SimpleITK images
                    img_sitk = sitk.GetImageFromArray(np.transpose(img, (2, 1, 0)))
                    img_sitk.SetOrigin(img_nii.affine[:3, 3])
                    img_sitk.SetDirection(img_nii.affine[:3, :3].flatten())
                    img_sitk.SetSpacing((img_nii.affine[0, 0], img_nii.affine[1, 1], img_nii.affine[2, 2]))
                    
                    lab_sitk = sitk.GetImageFromArray(np.transpose(lab, (2, 1, 0)))
                    lab_sitk.SetOrigin(lab_nii.affine[:3, 3])
                    lab_sitk.SetDirection(lab_nii.affine[:3, :3].flatten())
                    lab_sitk.SetSpacing((lab_nii.affine[0, 0], lab_nii.affine[1, 1], lab_nii.affine[2, 2]))
                    
                    # Resample label to match image
                    resampler = sitk.ResampleImageFilter()
                    resampler.SetReferenceImage(img_sitk)
                    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # For binary labels
                    resampler.SetTransform(sitk.Transform())
                    resampler.SetDefaultPixelValue(0)
                    
                    lab_resampled_sitk = resampler.Execute(lab_sitk)
                    lab_resampled = sitk.GetArrayFromImage(lab_resampled_sitk)
                    lab = np.transpose(lab_resampled, (2, 1, 0)).astype(bool)
                    
                    resampled_labels.append(lp)
                    print(f"Resampled label shape: {lab.shape}")
                except Exception as e:
                    print(f"Resampling failed: {e}, skipping this label")
                    continue
            else:
                # try to resample is out of scope; skip mismatched
                print(f"Label {lp} shape {lab.shape} doesn't match image shape {combined.shape}, skipping")
                continue
        else:
            lab = lab.astype(bool)
        
        combined = np.logical_or(combined, lab)
        valid_labels += 1

    # After processing all labels, check if we should skip based on options
    if os.path.exists(out_img_path):
        if overwrite:
            pass
        else:
            print(f"Output file {out_img_path} already exists, skipping (use --overwrite to force)")
            return

    # Check if no valid labels were found
    if valid_labels == 0:
        print(f"No valid labels found for {key}, skipping file generation")
        return

    # Check if combined mask is empty
    if combined.max() == 0:
        print(f"Combined mask is empty for {key}, skipping file generation")
        return

    masked = img * (combined > 0)

    ensure_dir(patient_out_dir)

    out_img_nii = nib.Nifti1Image(masked, img_nii.affine, header=img_nii.header)
    nib.save(out_img_nii, out_img_path)

    print(f"Saved masked image: {out_img_path}")
    return key, label_paths, img_path, out_img_path, resampled_labels


if __name__ == '__main__':
    main()
