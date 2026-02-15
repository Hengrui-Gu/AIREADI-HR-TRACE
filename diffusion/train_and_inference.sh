set -e 

echo "===== Step 1: Merging MIMIC data ====="

python data_processing/merge_mimic.py \
  --dataset_dir ../dataset \
  --task_name ihm  # [ihm, los, phe]


echo "===== Step 2: Training ====="

python train_mm_diffusion.py \
  --data ../dataset/full_ihm.pkl \
  --gpu 0 \
  --epochs 50 \
  --num_experts 5 \
  --metrics_root ./run \
  --folder_name experts_5
echo "===== Training finished ====="


echo "===== Step 3: Inference ====="

python inference_impute_dataset.py \
  --data_path ../dataset/full_ihm.pkl \
  --model_path ./run/experts_5/ckpt/best.pt \
  --gpu 0 \
  --n_samples 20 \
  --output_path ../dataset/generated_mimiciv/full_ihm_imputed_e5.pkl
echo "===== Inference finished ====="


echo "===== Step 4: Data splitting ====="

python data_processing/split_mimic.py \
  --task_name ihm \
  --dataset_dir ../dataset \
  --input_path ../dataset/generated_mimiciv/full_ihm_imputed_e5.pkl \
  --output_folder_name generated_mimiciv

echo "===== All done ====="
