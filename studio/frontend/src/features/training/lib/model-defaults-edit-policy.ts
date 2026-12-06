// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingConfigState } from "../types/config";

export const MODEL_DEFAULT_STATE_KEYS = [
  "epochs",
  "contextLength",
  "learningRate",
  "embeddingLearningRate",
  "optimizerType",
  "lrSchedulerType",
  "loraRank",
  "loraAlpha",
  "loraDropout",
  "loraVariant",
  "batchSize",
  "gradientAccumulation",
  "weightDecay",
  "warmupSteps",
  "maxSteps",
  "saveSteps",
  "saveTotalLimit",
  "evalSteps",
  "packing",
  "trainOnCompletions",
  "gradientCheckpointing",
  "randomSeed",
  "offloadLayers",
  "offloadVramGb",
  "offloadVramGbPerDevice",
  "prefetchDepth",
  "ggufInt8Base",
  "loraBasePrecision",
  "qatScheme",
  "offloadOptimizerState",
  "asyncCheckpoint",
  "visionImageSize",
  "enableWandb",
  "wandbProject",
  "enableTensorboard",
  "tensorboardDir",
  "logFrequency",
  "finetuneVisionLayers",
  "trustRemoteCode",
  "finetuneLanguageLayers",
  "finetuneAttentionModules",
  "finetuneMLPModules",
  "targetModules",
  "whisperLanguage",
] as const satisfies readonly (keyof TrainingConfigState)[];

export type ModelDefaultsPatch = Partial<
  Pick<TrainingConfigState, (typeof MODEL_DEFAULT_STATE_KEYS)[number]>
> &
  Partial<Pick<TrainingConfigState, "checkpointBackup">> &
  // Carried by an imported YAML file, not by a model default: switching models keeps them.
  Partial<
    Pick<
      TrainingConfigState,
      | "preferenceTrainingMethod"
      | "dpoBeta"
      | "cpoAlpha"
      | "dpoLossType"
      | "rpoAlpha"
      | "maxPromptLength"
      | "grpoNumGenerations"
      | "grpoMaxCompletionLength"
      | "grpoBeta"
      | "grpoTemperature"
      | "grpoEpsilon"
      | "grpoNumIterations"
      | "grpoLossType"
      | "grpoRewardFuncs"
      | "grpoUseVllm"
      | "grpoKlEarlyStopThreshold"
      | "grpoKlEarlyStopPatience"
      | "grpoStopStrings"
    >
  >;

export function trainingConfigPatchTouchesModelDefaults(
  patch: Partial<TrainingConfigState>,
): boolean {
  return MODEL_DEFAULT_STATE_KEYS.some((key) => Object.hasOwn(patch, key));
}
