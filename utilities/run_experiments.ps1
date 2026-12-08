<#
.SYNOPSIS
Prepares pair datasets, runs cross-validation or full-data training, or evaluates a checkpoint.

.EXAMPLE
.\run_experiments.ps1 -Action prepare-pairs

.EXAMPLE
.\run_experiments.ps1 -Action prepare-pairs -Folds 0 -Channel delta -TargetClass rso -Seed 43

.EXAMPLE
.\run_experiments.ps1 -Action train-evaluate -Variant nano -Channel delta -Size 256 -BatchSize 4 -Fp16

.EXAMPLE
.\run_experiments.ps1 -Action train -Folds 0 -Variant nano -Channel delta -TargetClass rso -Size 256 -BatchSize 4 -Fp16

.EXAMPLE
.\run_experiments.ps1 -Action benchmark-inference -Variant nano -Checkpoint YOLOX_outputs\nano_delta_256_bs4_20261201_210000_fold0\dust_nano\best_ckpt.pth -Dataset dataset_2frame\set1_delta_fold0 -Size 256

.EXAMPLE
.\run_experiments.ps1 -Action evaluate -Variant nano -Checkpoint path\to\best_ckpt.pth -Dataset dataset_2frame\set1_delta_fold0 -Split test -Size 256

.EXAMPLE
.\run_experiments.ps1 -Action evaluate -Variant nano -Checkpoint path\to\best_ckpt.pth -Dataset dataset_2frame\set1_delta_fold0 -Split val -Size 256
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("prepare-pairs", "train", "train-evaluate", "benchmark-inference", "evaluate")]
    [string]$Action,

    [ValidateSet("s", "nano")]
    [string]$Variant = "nano",

    [ValidateSet("delta", "dupl")]
    [string]$Channel = "delta",

    [ValidateSet("1", "2", "4", "8")]
    [int]$Gain = 1,

    [ValidateSet("all", "star", "rso")]
    [string]$TargetClass = "all",

    [int]$Size = 256,
    [int]$BatchSize = 4,
    [int]$Epochs = 300,
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [int]$Seed = 43,
    [int]$Warmup = 10,
    [double]$Confidence = 0.001,
    [double]$OperatingConfidence = -1,

    [string]$DatasetRoot = "dataset_2frame",
    [string]$SourceFoldRoot = "prepared",
    [string]$DustRoot = "..\DUST",
    [string]$Dataset,
    [string]$Checkpoint,
    [string]$RunTag,

    [ValidateSet("val", "test")]
    [string]$Split = "val",

    [ValidateSet("cuda", "cpu")]
    [string]$Device = "cuda",

    [switch]$Fp16
)

$ErrorActionPreference = "Stop"
$script:PythonPath = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $script:PythonPath)) {
    throw "Project Python environment not found: $script:PythonPath"
}
if ($Size -le 0 -or ($Size % 32) -ne 0) {
    throw "-Size must be a positive multiple of 32."
}
if ($BatchSize -notin @(4, 8, 32)) {
    throw "-BatchSize must be 4, 8, or 32."
}
if ($Epochs -le 0 -or $Warmup -lt 0) {
    throw "-Epochs must be positive and -Warmup cannot be negative."
}
if ($Confidence -lt 0 -or $Confidence -gt 1) {
    throw "-Confidence must be between 0 and 1."
}
if ($OperatingConfidence -ne -1 -and
    ($OperatingConfidence -lt 0 -or $OperatingConfidence -gt 1)) {
    throw "-OperatingConfidence must be between 0 and 1 when provided."
}
foreach ($fold in $Folds) {
    if ($fold -lt 0 -or $fold -gt 4) {
        throw "Fold numbers must be from 0 through 4."
    }
}
$fullDataMode = $Folds.Count -eq 1 -and $Folds[0] -eq 0
if ($fullDataMode -and $Action -notin @("prepare-pairs", "train")) {
    throw "-Folds 0 is only valid with -Action prepare-pairs or -Action train."
}
if ($Action -eq "train" -and -not $fullDataMode) {
    throw "-Action train requires -Folds 0."
}
if ($RunTag -and $RunTag -notmatch "^[A-Za-z0-9_-]+$") {
    throw "-RunTag may contain only letters, digits, underscores, and hyphens."
}
if (-not $RunTag) {
    $RunTag = Get-Date -Format "yyyyMMdd_HHmmss"
}

function Invoke-CheckedPython {
    param([string[]]$Arguments)

    & $script:PythonPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code ${LASTEXITCODE}: $($Arguments -join ' ')"
    }
}

function Assert-ConsistentHoldout {
    $reference = $null
    foreach ($fold in 0..4) {
        $splitFile = Join-Path (Join-Path $SourceFoldRoot "set1_fold$fold") "split.json"
        if (-not (Test-Path $splitFile)) {
            throw "Missing source fold manifest: $splitFile"
        }
        $manifest = Get-Content $splitFile -Raw | ConvertFrom-Json
        if (-not $manifest.external_holdout_sessions) {
            throw "No external_holdout_sessions in $splitFile"
        }
        $holdout = @($manifest.external_holdout_sessions | Sort-Object) -join "`n"
        if ($null -eq $reference) {
            $reference = $holdout
        } elseif ($holdout -ne $reference) {
            throw "External holdout sessions differ in $splitFile"
        }
    }
}

function Assert-FinalTrainingManifest {
    $datasetPath = Join-Path $SourceFoldRoot "set1_full"
    $splitFile = Join-Path $datasetPath "split.json"
    if (-not (Test-Path $splitFile)) {
        throw "Missing full-training manifest: $splitFile. Prepare it with prepare_dataset.py --folds 0 first."
    }

    $manifest = Get-Content $splitFile -Raw | ConvertFrom-Json
    if ([int]$manifest.folds -ne 0) {
        throw "Full-training manifest must have folds=0: $splitFile"
    }
    if (@($manifest.test_sessions).Count -ne 0) {
        throw "Full-training manifest must not have internal test sessions: $splitFile"
    }
    if (@($manifest.external_holdout_sessions).Count -ne 2) {
        throw "Full-training manifest must reserve exactly two external holdout sessions: $splitFile"
    }
    if (@($manifest.train_sessions).Count -eq 0) {
        throw "Full-training manifest contains no training sessions: $splitFile"
    }
}

function Invoke-Evaluation {
    param(
        [string]$SelectedVariant,
        [string]$SelectedCheckpoint,
        [string]$SelectedDataset,
        [string]$SelectedSplit,
        [string]$SelectedDevice,
        [int]$SelectedSize,
        [double]$SelectedConfidence,
        [string]$OutputFile
    )

    $confidenceText = $SelectedConfidence.ToString(
        [System.Globalization.CultureInfo]::InvariantCulture
    )
    $arguments = @(
        "run.py", "evaluate",
        "--variant", $SelectedVariant,
        "--checkpoint", $SelectedCheckpoint,
        "--dataset", $SelectedDataset,
        "--split", $SelectedSplit,
        "--device", $SelectedDevice,
        "--size", "$SelectedSize",
        "--conf", $confidenceText,
        "--warmup", "$Warmup",
        "--output", $OutputFile
    )
    Invoke-CheckedPython -Arguments $arguments
}

Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path "results" | Out-Null

    if (($Action -eq "prepare-pairs" -and -not $fullDataMode) -or
        $Action -eq "train-evaluate") {
        Assert-ConsistentHoldout
    }

    switch ($Action) {
        "prepare-pairs" {
            if ($fullDataMode) {
                $sourceDataset = Join-Path $SourceFoldRoot "set1_full"
                $preparationArguments = @(
                    "prepare_dataset.py",
                    "--dust-root", $DustRoot,
                    "--output", $sourceDataset,
                    "--protocol", "set1_cv",
                    "--fold", "0",
                    "--folds", "0",
                    "--holdout-count", "2",
                    "--seed", "$Seed"
                )
                Invoke-CheckedPython -Arguments $preparationArguments
                Assert-FinalTrainingManifest
                $sourceDatasets = @($sourceDataset)
            } else {
                $sourceDatasets = @(
                    foreach ($fold in $Folds) {
                        Join-Path $SourceFoldRoot "set1_fold$fold"
                    }
                )
            }

            foreach ($sourceDataset in $sourceDatasets) {
                $arguments = @(
                    "prepare_classifier.py",
                    "--dust-root", $DustRoot,
                    "--dataset", $sourceDataset,
                    "--mode", "2frame",
                    "--third-channel", $Channel,
                    "--gain", "$Gain",
                    "--target-class", $TargetClass
                )
                if ($fullDataMode) {
                    $gainTag = if ($Gain -eq 1) { "" } else { "_g$Gain" }
                    $classTag = if ($TargetClass -eq "all") { "" } else { "_$TargetClass" }
                    $pairDatasetName = "set1_${Channel}${gainTag}${classTag}_full"
                    $pairOutput = Join-Path $DatasetRoot $pairDatasetName
                    $arguments += @("--seed", "$Seed", "--output", $pairOutput)
                }
                Invoke-CheckedPython -Arguments $arguments
            }
        }

        "train" {
            Assert-FinalTrainingManifest

            $gainTag = if ($Gain -eq 1) { "" } else { "_g$Gain" }
            $classTag = if ($TargetClass -eq "all") { "" } else { "_$TargetClass" }
            $datasetVariant = "$Channel${gainTag}${classTag}"
            $datasetName = "set1_${datasetVariant}_full"
            $datasetPath = if ($Dataset) { $Dataset } else { Join-Path $DatasetRoot $datasetName }
            $trainAnnotations = Join-Path (Join-Path $datasetPath "annotations") "instances_train.json"
            if (-not (Test-Path $trainAnnotations)) {
                throw "Missing full-training pair dataset: $datasetPath. Run prepare_classifier.py on prepared\set1_full first."
            }
            $pairManifestPath = Join-Path $datasetPath "classifier_manifest.json"
            if (-not (Test-Path $pairManifestPath)) {
                throw "Missing pair dataset manifest: $pairManifestPath. Regenerate the full-training pair dataset."
            }
            $pairManifest = Get-Content $pairManifestPath -Raw | ConvertFrom-Json
            $sourceDataset = [string]$pairManifest.source_dataset
            if (-not [IO.Path]::IsPathRooted($sourceDataset)) {
                $sourceDataset = Join-Path $PSScriptRoot $sourceDataset
            }
            $sourceFoldRootPath = $SourceFoldRoot
            if (-not [IO.Path]::IsPathRooted($sourceFoldRootPath)) {
                $sourceFoldRootPath = Join-Path $PSScriptRoot $sourceFoldRootPath
            }
            $expectedSource = [IO.Path]::GetFullPath(
                (Join-Path $sourceFoldRootPath "set1_full")
            )
            if ([IO.Path]::GetFullPath($sourceDataset) -ine $expectedSource) {
                throw "Pair dataset was not prepared from $expectedSource."
            }
            if ($pairManifest.mode -ne "2frame" -or
                $pairManifest.target_class -ne $TargetClass -or
                $pairManifest.third_channel -ne $Channel -or
                [int]$pairManifest.third_channel_gain -ne $Gain) {
                throw "Pair dataset encoding or class does not match the requested training configuration."
            }
            if ($null -eq $pairManifest.source_split -or
                $null -eq $pairManifest.source_split.folds) {
                throw "Pair dataset manifest is missing source split provenance. Regenerate the full-training pair dataset."
            }
            if ([int]$pairManifest.source_split.folds -ne 0) {
                throw "Pair dataset was not prepared from a folds=0 source manifest."
            }
            $sourceManifest = Get-Content (Join-Path $SourceFoldRoot "set1_full\split.json") -Raw |
                ConvertFrom-Json
            foreach ($splitName in @("train_sessions", "test_sessions", "external_holdout_sessions")) {
                $expectedSessions = @($sourceManifest.$splitName | Sort-Object) -join "`n"
                $preparedSessions = @($pairManifest.source_split.$splitName | Sort-Object) -join "`n"
                if ($preparedSessions -ne $expectedSessions) {
                    throw "Pair dataset source split no longer matches set1_full ($splitName). Regenerate the pair dataset."
                }
            }

            $experimentName = "${Variant}_${datasetVariant}_${Size}_bs${BatchSize}_${RunTag}_full_e${Epochs}"
            $outputPath = Join-Path "YOLOX_outputs" $experimentName
            if (Test-Path $outputPath) {
                throw "Training output already exists: $outputPath. Choose another -RunTag."
            }
            Write-Host "Training all non-holdout sessions without validation to $outputPath"
            $trainingArguments = @(
                "run.py", "train",
                "--variant", $Variant,
                "--dataset", $datasetPath,
                "--output", $outputPath,
                "--epochs", "$Epochs",
                "--batch-size", "$BatchSize",
                "--size", "$Size",
                "--no-validation"
            )
            if ($Fp16) {
                $trainingArguments += "--fp16"
            }
            Invoke-CheckedPython -Arguments $trainingArguments

            $checkpointPath = Join-Path (Join-Path $outputPath "dust_$Variant") "latest_ckpt.pth"
            if (-not (Test-Path $checkpointPath)) {
                throw "Training completed without the expected resumable checkpoint: $checkpointPath"
            }
            Write-Host "Resumable final checkpoint: $checkpointPath"
        }

        "train-evaluate" {
            $gainTag = if ($Gain -eq 1) { "" } else { "_g$Gain" }
            $classTag = if ($TargetClass -eq "all") { "" } else { "_$TargetClass" }
            $datasetVariant = "$Channel${gainTag}${classTag}"
            $experimentName = "${Variant}_${datasetVariant}_${Size}_bs${BatchSize}_${RunTag}"
            foreach ($fold in $Folds) {
                $datasetName = "set1_${datasetVariant}_fold$fold"
                $datasetPath = Join-Path $DatasetRoot $datasetName
                if (-not (Test-Path $datasetPath)) {
                    throw "Missing prepared pair dataset: $datasetPath. Run -Action prepare-pairs first."
                }

                $runName = "${experimentName}_fold$fold"
                $outputPath = Join-Path "YOLOX_outputs" $runName
                if (Test-Path $outputPath) {
                    throw "Training output already exists: $outputPath. Choose another -RunTag."
                }
                Write-Host "Training fold $fold to $outputPath"
                $trainingArguments = @(
                    "run.py", "train",
                    "--variant", $Variant,
                    "--dataset", $datasetPath,
                    "--output", $outputPath,
                    "--epochs", "$Epochs",
                    "--batch-size", "$BatchSize",
                    "--size", "$Size"
                )
                if ($Fp16) {
                    $trainingArguments += "--fp16"
                }
                Invoke-CheckedPython -Arguments $trainingArguments

                $checkpointPath = Join-Path (Join-Path $outputPath "dust_$Variant") "best_ckpt.pth"
                if (-not (Test-Path $checkpointPath)) {
                    throw "Training completed without the expected checkpoint: $checkpointPath"
                }
                Write-Host "Checkpoint: $checkpointPath"

                $validationOutput = Join-Path "results" "${runName}_val_ap.json"
                Invoke-Evaluation `
                    -SelectedVariant $Variant `
                    -SelectedCheckpoint $checkpointPath `
                    -SelectedDataset $datasetPath `
                    -SelectedSplit "val" `
                    -SelectedDevice "cuda" `
                    -SelectedSize $Size `
                    -SelectedConfidence $Confidence `
                    -OutputFile $validationOutput

                if ($OperatingConfidence -ge 0) {
                    $operatingOutput = Join-Path "results" "${runName}_val_operating_point.json"
                    Invoke-Evaluation `
                        -SelectedVariant $Variant `
                        -SelectedCheckpoint $checkpointPath `
                        -SelectedDataset $datasetPath `
                        -SelectedSplit "val" `
                        -SelectedDevice "cuda" `
                        -SelectedSize $Size `
                        -SelectedConfidence $OperatingConfidence `
                        -OutputFile $operatingOutput
                }
            }
        }

        "benchmark-inference" {
            if (-not $Checkpoint -or -not (Test-Path $Checkpoint)) {
                throw "Provide an existing -Checkpoint."
            }
            if (-not $Dataset -or -not (Test-Path $Dataset)) {
                throw "Provide an existing validation -Dataset."
            }
            $baseName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint)
            foreach ($deviceName in @("cuda", "cpu")) {
                $outputFile = Join-Path "results" "${baseName}_${deviceName}_val_${RunTag}.json"
                Invoke-Evaluation `
                    -SelectedVariant $Variant `
                    -SelectedCheckpoint $Checkpoint `
                    -SelectedDataset $Dataset `
                    -SelectedSplit "val" `
                    -SelectedDevice $deviceName `
                    -SelectedSize $Size `
                    -SelectedConfidence $Confidence `
                    -OutputFile $outputFile

                if ($OperatingConfidence -ge 0) {
                    $operatingOutput = Join-Path "results" "${baseName}_${deviceName}_val_operating_${RunTag}.json"
                    Invoke-Evaluation `
                        -SelectedVariant $Variant `
                        -SelectedCheckpoint $Checkpoint `
                        -SelectedDataset $Dataset `
                        -SelectedSplit "val" `
                        -SelectedDevice $deviceName `
                        -SelectedSize $Size `
                        -SelectedConfidence $OperatingConfidence `
                        -OutputFile $operatingOutput
                }
            }
        }

        "evaluate" {
            if (-not $Checkpoint -or -not (Test-Path $Checkpoint)) {
                throw "Provide an existing -Checkpoint."
            }
            if (-not $Dataset -or -not (Test-Path $Dataset)) {
                throw "Provide an existing -Dataset."
            }
            $baseName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint)
            $outputFile = Join-Path "results" "${baseName}_${Split}_${Device}_${RunTag}.json"
            Invoke-Evaluation `
                -SelectedVariant $Variant `
                -SelectedCheckpoint $Checkpoint `
                -SelectedDataset $Dataset `
                -SelectedSplit $Split `
                -SelectedDevice $Device `
                -SelectedSize $Size `
                -SelectedConfidence $Confidence `
                -OutputFile $outputFile

            if ($OperatingConfidence -ge 0) {
                $operatingOutput = Join-Path "results" "${baseName}_${Split}_${Device}_operating_${RunTag}.json"
                Invoke-Evaluation `
                    -SelectedVariant $Variant `
                    -SelectedCheckpoint $Checkpoint `
                    -SelectedDataset $Dataset `
                    -SelectedSplit $Split `
                    -SelectedDevice $Device `
                    -SelectedSize $Size `
                    -SelectedConfidence $OperatingConfidence `
                    -OutputFile $operatingOutput
            }
        }
    }
} finally {
    Pop-Location
}
