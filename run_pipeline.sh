# PII NER Assignment Pipeline
# Usage: chmod +x run_pipeline.sh ./run_pipeline.sh

$LogFile = "final_run_log.txt"

# 1. Clear previous log
echo "Starting Pipeline..." > $LogFile

# 2. Generate Data
echo "`n========================================" | Tee-Object -FilePath $LogFile -Append
echo "STEP 1: GENERATING SYNTHETIC DATA" | Tee-Object -FilePath $LogFile -Append
echo "========================================" | Tee-Object -FilePath $LogFile -Append
python generate_data.py | Tee-Object -FilePath $LogFile -Append

# 3. Train Model
echo "`n========================================" | Tee-Object -FilePath $LogFile -Append
echo "STEP 2: TRAINING MODEL (TinyBERT)" | Tee-Object -FilePath $LogFile -Append
echo "========================================" | Tee-Object -FilePath $LogFile -Append
python src/train.py --model_name huawei-noah/TinyBERT_General_4L_312D --train data/train.jsonl --dev data/dev.jsonl --out_dir out --epochs 5 --batch_size 16 --max_length 128 --lr 5e-5 | Tee-Object -FilePath $LogFile -Append

# 4. Predict
echo "`n========================================" | Tee-Object -FilePath $LogFile -Append
echo "STEP 3: RUNNING INFERENCE (Threshold 0.4)" | Tee-Object -FilePath $LogFile -Append
echo "========================================" | Tee-Object -FilePath $LogFile -Append
python src/predict.py --model_dir out --input data/dev.jsonl --output out/dev_pred.json --threshold 0.4 | Tee-Object -FilePath $LogFile -Append

# 5. Evaluate Metrics
echo "`n========================================" | Tee-Object -FilePath $LogFile -Append
echo "STEP 4: EVALUATING METRICS" | Tee-Object -FilePath $LogFile -Append
echo "========================================" | Tee-Object -FilePath $LogFile -Append
python src/eval_span_f1.py --gold data/dev.jsonl --pred out/dev_pred.json | Tee-Object -FilePath $LogFile -Append

# 6. Measure Latency
echo "`n========================================" | Tee-Object -FilePath $LogFile -Append
echo "STEP 5: MEASURING LATENCY (50 Runs)" | Tee-Object -FilePath $LogFile -Append
echo "========================================" | Tee-Object -FilePath $LogFile -Append
python src/measure_latency.py --model_dir out --input data/dev.jsonl --runs 50 | Tee-Object -FilePath $LogFile -Append

echo "`nPipeline Complete! Results saved to $LogFile"