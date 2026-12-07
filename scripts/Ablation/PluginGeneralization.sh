#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."

# Plugin generalization experiment.
# It tests whether PCTQ-Attn and Cycle Prior can be transferred to different
# forecasting backbones:
#   original: original backbone
#   pctq    : backbone + PCTQ-Attn
#   prior   : backbone + Cycle Prior
#   both    : backbone + PCTQ-Attn + Cycle Prior
#
# Storage-saving behavior follows the ablation setting: no checkpoints,
# and no result arrays. Metrics are appended to result.txt.

root_path_name=./dataset/
seq_len=96
train_epochs=30
patience=5
random_seeds="2024"

backbones=${BACKBONES:-"DLinear PatchTST iTransformer"}
datasets=${DATASETS:-"Electricity PEMS03 PEMS04"}

variants="
original:0:0:0:0:0
pctq:1:1:1:1:0
prior:0:0:0:0:1
both:1:1:1:1:1
"

plugin_model_name() {
  backbone=$1
  case "$backbone" in
    DLinear)
      echo "PCTQDLinear"
      ;;
    PatchTST)
      echo "PCTQPatchTST"
      ;;
    iTransformer)
      echo "PCTQiTransformer"
      ;;
    *)
      echo ""
      ;;
  esac
}

run_dataset() {
  backbone=$1
  data_path_name=$2
  model_id_name=$3
  data_name=$4
  enc_in=$5
  cycle=$6
  batch_size=$7
  learning_rate=$8
  use_revin=$9
  pred_lens=${10}
  extra_args=${11}

  plugin_model=$(plugin_model_name "$backbone")
  if [ -z "$plugin_model" ]; then
    echo "Unknown backbone: $backbone"
    exit 1
  fi

  for pred_len in $pred_lens
  do
  for variant in $variants
  do
    IFS=: read -r variant_name use_tq channel_aggre use_phase_calibration use_phase_features use_cycle_prior <<< "$variant"
    if [ "$variant_name" = "original" ]; then
      model_name=$backbone
    else
      model_name=$plugin_model
    fi

  for random_seed in $random_seeds
  do
      python -u run.py \
        --is_training 1 \
        --root_path $root_path_name \
        --data_path $data_path_name \
        --model_id 'plugin_'$model_id_name'_'$seq_len'_'$pred_len'_'$backbone'_'$variant_name \
        --model $model_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in $enc_in \
        --cycle $cycle \
        --train_epochs $train_epochs \
        --patience $patience \
        --use_revin $use_revin \
        --use_tq $use_tq \
        --channel_aggre $channel_aggre \
        --use_phase_calibration $use_phase_calibration \
        --use_phase_features $use_phase_features \
        --use_cycle_prior $use_cycle_prior \
        --save_checkpoints 0 \
        --save_result_files 0 \
        --itr 1 \
        --batch_size $batch_size \
        --learning_rate $learning_rate \
        --random_seed $random_seed \
        $extra_args
  done
  done
  done
}

run_backbone_dataset() {
  backbone=$1
  dataset=$2

  case "$backbone:$dataset" in
    DLinear:Electricity)
      run_dataset "$backbone" electricity.csv Electricity custom 321 168 32 0.003 1 "96 192 336 720" ""
      ;;
    DLinear:PEMS03)
      run_dataset "$backbone" PEMS03.npz PEMS03 PEMS 358 288 32 0.005 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    DLinear:PEMS04)
      run_dataset "$backbone" PEMS04.npz PEMS04 PEMS 307 288 32 0.001 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;

    PatchTST:Electricity)
      run_dataset "$backbone" electricity.csv Electricity custom 321 168 16 0.0003 1 "96 192 336 720" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    PatchTST:PEMS03)
      run_dataset "$backbone" PEMS03.npz PEMS03 PEMS 358 288 32 0.0003 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    PatchTST:PEMS04)
      run_dataset "$backbone" PEMS04.npz PEMS04 PEMS 307 288 32 0.0003 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;

    iTransformer:Electricity)
      run_dataset "$backbone" electricity.csv Electricity custom 321 168 16 0.0005 1 "96 192 336 720" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    iTransformer:PEMS03)
      run_dataset "$backbone" PEMS03.npz PEMS03 PEMS 358 288 32 0.001 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    iTransformer:PEMS04)
      run_dataset "$backbone" PEMS04.npz PEMS04 PEMS 307 288 32 0.001 0 "12 24 48 96" "--e_layers 3 --d_model 512 --d_ff 512"
      ;;
    *)
      echo "Unknown backbone/dataset pair: $backbone / $dataset"
      exit 1
      ;;
  esac
}

for backbone in $backbones
do
for dataset in $datasets
do
  run_backbone_dataset "$backbone" "$dataset"
done
done
