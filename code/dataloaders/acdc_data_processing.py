import argparse
import glob
import os

import h5py
import numpy as np
import SimpleITK as sitk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default=os.path.join("..", "data", "ACDC"))
    parser.add_argument("--output_dir", type=str, default=os.path.join("..", "data", "ACDC", "data"))
    args = parser.parse_args()

    image_glob = os.path.join(args.input_dir, "image", "*.nii.gz")
    image_paths = sorted(glob.glob(image_glob))
    os.makedirs(args.output_dir, exist_ok=True)

    slice_num = 0
    for image_path in image_paths:
        img_itk = sitk.ReadImage(image_path)
        image = sitk.GetArrayFromImage(img_itk)
        label_path = image_path.replace(os.sep + "image" + os.sep, os.sep + "label" + os.sep).replace(
            ".nii.gz", "_gt.nii.gz"
        )

        if not os.path.exists(label_path):
            continue

        mask_itk = sitk.ReadImage(label_path)
        mask = sitk.GetArrayFromImage(mask_itk)

        if image.shape != mask.shape:
            continue

        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = image.astype(np.float32)

        item = os.path.basename(image_path).split(".")[0]
        for slice_ind in range(image.shape[0]):
            out_path = os.path.join(args.output_dir, f"{item}_slice_{slice_ind}.h5")
            with h5py.File(out_path, "w") as f:
                f.create_dataset("image", data=image[slice_ind], compression="gzip")
                f.create_dataset("label", data=mask[slice_ind], compression="gzip")
            slice_num += 1

    print(f"Converted all ACDC volumes to 2D slices. Total {slice_num} slices.")


if __name__ == "__main__":
    main()
