// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import {
  FULL_FINETUNING_PRECISIONS,
  LORA_BASE_PRECISIONS,
  QAT_SCHEMES,
  type FullFinetuningPrecision,
  type LoraBasePrecision,
  type QatScheme,
} from "@/types/training";
import type { BackendModelConfig } from "../api/models-api";
import type { TrainingConfigState } from "../types/config";
import type { ModelDefaultsPatch } from "./model-defaults-edit-policy";
import { parseBackendPreferenceMethod } from "./training-methods";

// The upper bound studio/backend/models/training.py puts on max_prompt_length (_MAX_SEQ_LENGTH).
const MAX_PROMPT_LENGTH = 2_000_000;

function toNumber(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    // Do not coerce blank strings to 0.
    const trimmed = value.trim();
    if (trimmed === "") return undefined;
    const parsed = Number(trimmed);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function toBoolean(value: unknown): boolean | undefined {
  if (typeof value === "boolean") return value;
  return undefined;
}

function toStringValue(value: unknown): string | undefined {
  if (typeof value === "string") return value;
  return undefined;
}

function toStringArray(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const result = [
    ...new Set(
      value.filter((item): item is string => typeof item === "string"),
    ),
  ];
  return result.length > 0 ? result : undefined;
}

// The spellings studio/backend/core/training/trainer.py accepts; a quoted "false" must mean no
// checkpointing.
const GRADIENT_CHECKPOINTING_ALIASES = new Map<
  string,
  TrainingConfigState["gradientCheckpointing"]
>([
  ["true", "true"],
  ["1", "true"],
  ["yes", "true"],
  ["false", "none"],
  ["0", "none"],
  ["no", "none"],
  ["none", "none"],
  ["off", "none"],
  ["unsloth", "unsloth"],
  ["mlx", "mlx"],
]);

function toGradientCheckpointing(
  value: unknown,
): TrainingConfigState["gradientCheckpointing"] | undefined {
  // Shipped YAML may decode this value as a boolean.
  if (typeof value === "boolean") return value ? "true" : "none";
  if (typeof value !== "string") return undefined;
  const resolved = GRADIENT_CHECKPOINTING_ALIASES.get(
    value.trim().toLowerCase(),
  );
  if (resolved === undefined) return undefined;
  // On Mac, map "unsloth" to "mlx" since Unsloth GC is GPU-only.
  if (
    resolved === "unsloth" &&
    usePlatformStore.getState().deviceType === "mac"
  ) {
    return "mlx";
  }
  return resolved;
}

export function mapBackendModelConfigToTrainingPatch(
  config?: BackendModelConfig | null,
): ModelDefaultsPatch {
  if (!config) return {};

  const patch: ModelDefaultsPatch = {};
  const training = config.training;
  const lora = config.lora;
  const logging = config.logging;
  const backup = config.checkpoint_backup;

  const maxSeqLength = toNumber(training?.max_seq_length);
  if (maxSeqLength !== undefined) patch.contextLength = maxSeqLength;

  const numEpochs = toNumber(training?.num_epochs);
  if (numEpochs !== undefined) patch.epochs = numEpochs;

  const learningRate = toNumber(training?.learning_rate);
  if (learningRate !== undefined) patch.learningRate = learningRate;

  // Preserve explicit null ("derive it") versus an absent or invalid value.
  if (Object.hasOwn(training ?? {}, "embedding_learning_rate")) {
    const raw = training?.embedding_learning_rate;
    if (raw === null) {
      patch.embeddingLearningRate = null;
    } else {
      const embeddingLearningRate = toNumber(raw);
      if (embeddingLearningRate !== undefined) {
        patch.embeddingLearningRate = embeddingLearningRate;
      }
    }
  }

  const optim = toStringValue(training?.optim);
  if (optim !== undefined) patch.optimizerType = optim;

  const lrSchedulerType = toStringValue(training?.lr_scheduler_type);
  if (lrSchedulerType !== undefined) patch.lrSchedulerType = lrSchedulerType;

  const whisperLanguage = toStringValue(training?.whisper_language);
  if (whisperLanguage !== undefined) patch.whisperLanguage = whisperLanguage;

  const batchSize = toNumber(training?.batch_size);
  if (batchSize !== undefined) patch.batchSize = batchSize;

  const gradAccum = toNumber(training?.gradient_accumulation_steps);
  if (gradAccum !== undefined) patch.gradientAccumulation = gradAccum;

  const maxSteps = toNumber(training?.max_steps);
  if (maxSteps !== undefined) patch.maxSteps = maxSteps;

  const warmupSteps = toNumber(training?.warmup_steps);
  if (warmupSteps !== undefined) {
    patch.warmupSteps = warmupSteps;
  } else {
    // Shipped defaults (default.yaml among them) set warmup_ratio, not warmup_steps; ceil like
    // TrainingArguments.get_warmup_steps so a small ratio still warms up.
    const warmupRatio = toNumber(training?.warmup_ratio);
    if (warmupRatio !== undefined && maxSteps !== undefined && maxSteps > 0) {
      patch.warmupSteps = Math.ceil(warmupRatio * maxSteps);
    }
  }

  const saveSteps = toNumber(training?.save_steps);
  if (saveSteps !== undefined) patch.saveSteps = saveSteps;
  const saveTotalLimit = toNumber(training?.save_total_limit);
  if (saveTotalLimit !== undefined) patch.saveTotalLimit = saveTotalLimit;

  if (backup) {
    patch.checkpointBackup = {
      enabled: backup.enabled === true,
      provider: "huggingface",
      repoId: typeof backup.repo_id === "string" ? backup.repo_id : null,
      intervalCheckpoints:
        toNumber(backup.interval_checkpoints) ??
        (saveSteps && toNumber(backup.interval_steps)
          ? toNumber(backup.interval_steps)! / saveSteps
          : 1),
      strategy: "latest",
      keepRemote: toNumber(backup.keep_remote) ?? 1,
      uploadOnStop: backup.upload_on_stop !== false,
      uploadOnComplete: backup.upload_on_complete !== false,
    };
  }

  const evalSteps = toNumber(training?.eval_steps);
  if (evalSteps !== undefined) patch.evalSteps = evalSteps;

  const weightDecay = toNumber(training?.weight_decay);
  if (weightDecay !== undefined) patch.weightDecay = weightDecay;

  const randomSeed = toNumber(training?.random_seed);
  if (randomSeed !== undefined) patch.randomSeed = randomSeed;

  if (training?.offload_layers === "auto") patch.offloadLayers = "auto";
  else {
    const offloadLayers = toNumber(training?.offload_layers);
    if (offloadLayers !== undefined) patch.offloadLayers = offloadLayers;
  }
  if (Object.hasOwn(training ?? {}, "offload_vram_gb")) {
    const budget = toNumber(training?.offload_vram_gb);
    patch.offloadVramGb = budget !== undefined && budget > 0 ? budget : null;
  }
  if (Object.hasOwn(training ?? {}, "offload_vram_gb_per_device")) {
    // Exported keyed by GPU index; the request's list form is indexed the same way.
    const raw = training?.offload_vram_gb_per_device;
    const perDevice: Record<string, number | null> = {};
    for (const [index, value] of Object.entries(raw ?? {})) {
      const gb = toNumber(value);
      if (/^\d+$/.test(index) && gb !== undefined && gb > 0 && gb <= 4096) perDevice[index] = gb;
    }
    patch.offloadVramGbPerDevice = perDevice;
  }
  if (training?.prefetch_depth === "auto") patch.prefetchDepth = "auto";
  else {
    const depth = toNumber(training?.prefetch_depth);
    if (depth !== undefined && depth >= 1) patch.prefetchDepth = Math.min(8, Math.floor(depth));
  }

  const ggufInt8Base = String(training?.gguf_int8_base ?? "").trim().toLowerCase();
  if (ggufInt8Base === "auto" || ggufInt8Base === "on" || ggufInt8Base === "off") {
    patch.ggufInt8Base = ggufInt8Base;
  }

  const loraBasePrecision = String(training?.lora_base_precision ?? "").trim().toLowerCase();
  if ((LORA_BASE_PRECISIONS as readonly string[]).includes(loraBasePrecision)) {
    patch.loraBasePrecision = loraBasePrecision as LoraBasePrecision;
  }
  if (Object.hasOwn(training ?? {}, "qat_scheme")) {
    const qatScheme = String(training?.qat_scheme ?? "none").trim().toLowerCase();
    if ((QAT_SCHEMES as readonly string[]).includes(qatScheme)) {
      patch.qatScheme = qatScheme as QatScheme;
    }
  }
  if (Object.hasOwn(training ?? {}, "qat_distill")) {
    const qatDistill = training?.qat_distill == null ? 0 : toNumber(training.qat_distill);
    if (qatDistill !== undefined && qatDistill >= 0 && qatDistill <= 1) {
      patch.qatDistill = qatDistill;
    }
  }
  const fullFinetuningPrecision = String(training?.full_finetuning_precision ?? "")
    .trim()
    .toLowerCase();
  if ((FULL_FINETUNING_PRECISIONS as readonly string[]).includes(fullFinetuningPrecision)) {
    patch.fullFinetuningPrecision = fullFinetuningPrecision as FullFinetuningPrecision;
  }
  if (
    (patch.loraBasePrecision && patch.loraBasePrecision !== "default") ||
    (patch.fullFinetuningPrecision && patch.fullFinetuningPrecision !== "default")
  ) {
    patch.qatScheme = "none";
  } else if (patch.qatScheme && patch.qatScheme !== "none") {
    patch.loraBasePrecision = "default";
    patch.fullFinetuningPrecision = "default";
  }
  const offloadExpertLoraLowerRank = toBoolean(training?.offload_expert_lora_lower_rank);
  if (offloadExpertLoraLowerRank !== undefined) {
    patch.offloadExpertLoraLowerRank = offloadExpertLoraLowerRank;
  }
  const offloadOptimizerState = toBoolean(training?.offload_optimizer_state);
  if (offloadOptimizerState !== undefined) patch.offloadOptimizerState = offloadOptimizerState;
  const asyncCheckpoint = toBoolean(training?.async_checkpoint);
  if (asyncCheckpoint !== undefined) patch.asyncCheckpoint = asyncCheckpoint;

  // Only patch when the config carries the key; model-switch reset lives in setSelectedModel.
  if (Object.hasOwn(training ?? {}, "vision_image_size")) {
    const raw = training?.vision_image_size;
    if (raw == null) {
      patch.visionImageSize = null;
    } else {
      // Mirrors studio/backend/models/training.py:_check_vision_image_size bounds.
      const n = toNumber(raw);
      if (n !== undefined && Number.isInteger(n) && n >= 256 && n <= 2048) {
        patch.visionImageSize = n;
      } else {
        patch.visionImageSize = null;
      }
    }
  }

  const packing = toBoolean(training?.packing);
  if (packing !== undefined) patch.packing = packing;

  const trainOnCompletions = toBoolean(training?.train_on_completions);
  if (trainOnCompletions !== undefined) {
    patch.trainOnCompletions = trainOnCompletions;
  }

  // A saved preference recipe carries its objective and its own hyperparameters. The method
  // is authoritative (an SFT file clears a stale selection); an unknown value is ignored.
  const preferenceTrainingMethod = parseBackendPreferenceMethod(
    training?.training_method,
  );
  if (preferenceTrainingMethod !== null) {
    patch.preferenceTrainingMethod = preferenceTrainingMethod;
  }
  // Clamp to the bounds studio/backend/models/training.py accepts, so a hand-edited file
  // cannot produce a start request the API rejects.
  const dpoBeta = toNumber(training?.dpo_beta);
  if (dpoBeta !== undefined) {
    patch.dpoBeta = Math.min(2, Math.max(0.001, dpoBeta));
  }
  const cpoAlpha = toNumber(training?.cpo_alpha);
  if (cpoAlpha !== undefined) {
    patch.cpoAlpha = Math.min(10, Math.max(0, cpoAlpha));
  }
  const rawDpoLossType =
    typeof training?.dpo_loss_type === "string"
      ? training.dpo_loss_type.trim().toLowerCase()
      : "";
  if (
    rawDpoLossType === "sigmoid" ||
    rawDpoLossType === "ipo" ||
    rawDpoLossType === "hinge" ||
    rawDpoLossType === "apo_zero"
  ) {
    patch.dpoLossType = rawDpoLossType;
  }
  const rpoAlpha = toNumber(training?.rpo_alpha);
  if (rpoAlpha !== undefined) {
    patch.rpoAlpha = Math.min(10, Math.max(0, rpoAlpha));
  }
  const maxPromptLength = toNumber(training?.max_prompt_length);
  if (maxPromptLength !== undefined) {
    patch.maxPromptLength = Math.min(
      MAX_PROMPT_LENGTH,
      Math.max(1, Math.floor(maxPromptLength)),
    );
  }

  const grpoNumGenerations = toNumber(training?.grpo_num_generations);
  if (grpoNumGenerations !== undefined) {
    patch.grpoNumGenerations = Math.min(64, Math.max(2, Math.floor(grpoNumGenerations)));
  }
  const grpoMaxCompletionLength = toNumber(training?.grpo_max_completion_length);
  if (grpoMaxCompletionLength !== undefined) {
    patch.grpoMaxCompletionLength = Math.min(
      MAX_PROMPT_LENGTH,
      Math.max(16, Math.floor(grpoMaxCompletionLength)),
    );
  }
  const grpoBeta = toNumber(training?.grpo_beta);
  if (grpoBeta !== undefined) {
    patch.grpoBeta = Math.min(2, Math.max(0, grpoBeta));
  }
  const grpoTemperature = toNumber(training?.grpo_temperature);
  if (grpoTemperature !== undefined) {
    patch.grpoTemperature = Math.min(2, Math.max(0.01, grpoTemperature));
  }
  const grpoEpsilon = toNumber(training?.grpo_epsilon);
  if (grpoEpsilon !== undefined) {
    patch.grpoEpsilon = Math.min(1, Math.max(0.01, grpoEpsilon));
  }
  const grpoNumIterations = toNumber(training?.grpo_num_iterations);
  if (grpoNumIterations !== undefined) {
    patch.grpoNumIterations = Math.min(16, Math.max(1, Math.floor(grpoNumIterations)));
  }
  const rawGrpoLossType =
    typeof training?.grpo_loss_type === "string"
      ? training.grpo_loss_type.trim().toLowerCase()
      : "";
  if (
    rawGrpoLossType === "grpo" ||
    rawGrpoLossType === "bnpo" ||
    rawGrpoLossType === "dr_grpo" ||
    rawGrpoLossType === "dapo"
  ) {
    patch.grpoLossType = rawGrpoLossType;
  }
  if (Array.isArray(training?.grpo_reward_funcs)) {
    const validRewards = Array.from(
      new Set(
        training.grpo_reward_funcs
          .map((item) => (typeof item === "string" ? item.trim().toLowerCase() : ""))
          .filter(
            (
              item,
            ): item is
              | "answer_match"
              | "answer_format"
              | "reasoning_format"
              | "reasoning_depth"
              | "conciseness" =>
              item === "answer_match" ||
              item === "answer_format" ||
              item === "reasoning_format" ||
              item === "reasoning_depth" ||
              item === "conciseness",
          ),
      ),
    );
    if (validRewards.length > 0) {
      patch.grpoRewardFuncs = validRewards;
    }
  }
  const grpoUseVllm = toBoolean(training?.grpo_use_vllm);
  if (grpoUseVllm !== undefined) {
    patch.grpoUseVllm = grpoUseVllm;
  }
  const grpoKlEarlyStopThreshold = toNumber(
    training?.grpo_kl_early_stop_threshold,
  );
  if (grpoKlEarlyStopThreshold !== undefined) {
    patch.grpoKlEarlyStopThreshold = Math.min(
      100,
      Math.max(0, grpoKlEarlyStopThreshold),
    );
  }
  const grpoKlEarlyStopPatience = toNumber(
    training?.grpo_kl_early_stop_patience,
  );
  if (grpoKlEarlyStopPatience !== undefined) {
    patch.grpoKlEarlyStopPatience = Math.min(
      50,
      Math.max(1, Math.floor(grpoKlEarlyStopPatience)),
    );
  }
  if (Array.isArray(training?.grpo_stop_strings)) {
    patch.grpoStopStrings = training.grpo_stop_strings
      .filter((item): item is string => typeof item === "string")
      .map((item) => item.trim())
      .filter((item) => item.length > 0);
  }
  if (typeof training?.grpo_reasoning_open_tag === "string") {
    patch.grpoReasoningOpenTag = training.grpo_reasoning_open_tag.trim();
  }
  if (typeof training?.grpo_reasoning_close_tag === "string") {
    patch.grpoReasoningCloseTag = training.grpo_reasoning_close_tag.trim();
  }
  const grpoEnableThinking = toBoolean(training?.grpo_enable_thinking);
  if (grpoEnableThinking !== undefined) {
    patch.grpoEnableThinking = grpoEnableThinking;
  }

  const gradientCheckpointing = toGradientCheckpointing(
    training?.gradient_checkpointing,
  );
  if (gradientCheckpointing !== undefined) {
    patch.gradientCheckpointing = gradientCheckpointing;
  }

  const trustRemoteCode = toBoolean(training?.trust_remote_code);
  if (trustRemoteCode !== undefined) patch.trustRemoteCode = trustRemoteCode;

  const loraRank = toNumber(lora?.lora_r);
  if (loraRank !== undefined) patch.loraRank = loraRank;

  const loraAlpha = toNumber(lora?.lora_alpha);
  if (loraAlpha !== undefined) patch.loraAlpha = loraAlpha;

  const loraDropout = toNumber(lora?.lora_dropout);
  if (loraDropout !== undefined) patch.loraDropout = loraDropout;

  const targetModules = toStringArray(lora?.target_modules);
  if (targetModules !== undefined) patch.targetModules = targetModules;

  if (lora?.use_loftq === true) patch.loraVariant = "loftq";
  else if (lora?.use_rslora === true) patch.loraVariant = "rslora";
  else if (lora?.use_dora === true) patch.loraVariant = "dora";
  else if (lora?.use_pissa === true) patch.loraVariant = "pissa";
  else if (lora) patch.loraVariant = "lora";

  // Preserve explicit null (LoRA+ off) versus an absent or invalid value.
  if (Object.hasOwn(lora ?? {}, "loraplus_lr_ratio")) {
    const raw = lora?.loraplus_lr_ratio;
    if (raw === null) {
      patch.loraPlusRatio = null;
    } else {
      const loraPlusRatio = toNumber(raw);
      if (loraPlusRatio !== undefined) patch.loraPlusRatio = loraPlusRatio;
    }
  }

  const finetuneVisionLayers = toBoolean(lora?.finetune_vision_layers);
  if (finetuneVisionLayers !== undefined) {
    patch.finetuneVisionLayers = finetuneVisionLayers;
  }

  const finetuneLanguageLayers = toBoolean(lora?.finetune_language_layers);
  if (finetuneLanguageLayers !== undefined) {
    patch.finetuneLanguageLayers = finetuneLanguageLayers;
  }

  const finetuneAttentionModules = toBoolean(lora?.finetune_attention_modules);
  if (finetuneAttentionModules !== undefined) {
    patch.finetuneAttentionModules = finetuneAttentionModules;
  }

  const finetuneMLPModules = toBoolean(lora?.finetune_mlp_modules);
  if (finetuneMLPModules !== undefined) {
    patch.finetuneMLPModules = finetuneMLPModules;
  }

  const enableWandb = toBoolean(logging?.enable_wandb);
  if (enableWandb !== undefined) patch.enableWandb = enableWandb;

  const wandbProject = toStringValue(logging?.wandb_project);
  if (wandbProject !== undefined) patch.wandbProject = wandbProject;

  const enableTensorboard = toBoolean(logging?.enable_tensorboard);
  if (enableTensorboard !== undefined)
    patch.enableTensorboard = enableTensorboard;

  const tensorboardDir = toStringValue(logging?.tensorboard_dir);
  if (tensorboardDir !== undefined) patch.tensorboardDir = tensorboardDir;

  const logFrequency = toNumber(logging?.log_frequency);
  if (logFrequency !== undefined) patch.logFrequency = logFrequency;

  return patch;
}
