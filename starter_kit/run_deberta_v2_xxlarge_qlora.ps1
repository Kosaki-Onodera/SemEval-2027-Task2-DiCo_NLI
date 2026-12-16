param(
    [string]$Python = "python",
    [int]$MaxLength = 128,
    [int]$MicroBatchSize = 1,
    [int]$GradientAccumulationSteps = 16,
    [int]$Epochs = 3
)

$ErrorActionPreference = "Stop"

$starterRoot = $PSScriptRoot
$repoRoot = Split-Path -Parent $starterRoot
$modelPath = "microsoft/deberta-v2-xxlarge"
$trainPath = Join-Path $repoRoot "final_data/train/dico_nli_train_track1_participant_labeled.csv"
$devPath = Join-Path $repoRoot "final_data/dev/dico_nli_dev_track1_participant_labeled.csv"
$referencePath = Join-Path $repoRoot "final_data/dev/dico_nli_dev_track1_reference.csv"
$outputDir = Join-Path $starterRoot "results/deberta_v2_xxlarge_qlora_track1"

foreach ($path in @($trainPath, $devPath, $referencePath)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required data file not found: $path"
    }
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$mainPath = Join-Path $starterRoot "main.py"
$arguments = @(
    "-u",
    $mainPath,
    "--model_path", $modelPath,
    "--tokenizer_path", $modelPath,
    "--do_train",
    "--train_path", $trainPath,
    "--do_dev",
    "--dev_path", $devPath,
    "--no-do_test",
    "--seed", "42",
    "--dropout", "0.1",
    "--warmup_pcrt", "0.03",
    "--lr", "1e-4",
    "--batch_size", "$MicroBatchSize",
    "--gradient_accumulation_steps", "$GradientAccumulationSteps",
    "--wd", "1e-5",
    "--num_epochs", "$Epochs",
    "--no-is_optuna_trial",
    "--max_length", "$MaxLength",
    "--use_lora",
    "--load_in_4bit",
    "--gradient_checkpointing",
    "--compute_dtype", "bfloat16",
    "--lora_r", "16",
    "--lora_alpha", "32",
    "--lora_dropout", "0.05",
    "--lora_target_modules", "query_proj,value_proj",
    "--no-deterministic",
    "--results_dir", $outputDir,
    "--reference_path", $referencePath,
    "--save_path", $outputDir
)

& $Python @arguments
exit $LASTEXITCODE
