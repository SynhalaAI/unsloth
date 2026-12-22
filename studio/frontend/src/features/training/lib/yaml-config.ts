// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as yaml from "js-yaml";
import type { BackendModelConfig } from "../api/models-api";
import type { TrainingConfigState } from "../types/config";
import { drafterRequestFrom } from "./drafter-config";
import { usesPreferenceObjective } from "./training-methods";
import { grpoRequestFrom } from "./grpo-config";
import { preferenceRequestFrom } from "./preference-config";

const EXPECTED_TOP_KEYS = new Set([
  "training",
  "lora",
  "logging",
  "inference",
  "checkpoint_backup",
]);

export function parseYamlConfig(text: string): BackendModelConfig {
  const parsed = yaml.load(text);
  if (parsed == null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(
      "Invalid config: expected a YAML mapping with training/lora/logging sections",
    );
  }

  const raw = parsed as Record<string, unknown>;
  const unknownKeys = Object.keys(raw).filter((k) => !EXPECTED_TOP_KEYS.has(k));
  if (unknownKeys.length > 0) {
    console.warn("Ignored unknown YAML keys:", unknownKeys.join(", "));
  }

  // Import is authoritative: a missing key forces vision_image_size = null.
  const rawTraining = raw.training;
  const isPlainTrainingObject =
    rawTraining != null &&
    typeof rawTraining === "object" &&
    !Array.isArray(rawTraining);
  let trainingObj: Record<string, unknown>;
  if (!isPlainTrainingObject) {
    trainingObj = { vision_image_size: null };
  } else {
    trainingObj = { ...(rawTraining as Record<string, unknown>) };
    if (!Object.hasOwn(trainingObj, "vision_image_size")) {
      trainingObj.vision_image_size = null;
    }
  }

  const rawBackup = raw.checkpoint_backup;
  if (
    rawBackup != null &&
    (typeof rawBackup !== "object" || Array.isArray(rawBackup))
  ) {
    throw new Error("Invalid checkpoint_backup: expected a YAML mapping");
  }
  if (rawBackup && typeof rawBackup === "object") {
    const backup = rawBackup as Record<string, unknown>;
    // Prototype configs included repository visibility. Visibility belongs to
    // the existing Hub repository, so accept but discard this legacy field.
    delete backup.private;
    const saveSteps = Number(trainingObj.save_steps ?? 0);
    if (!Object.hasOwn(backup, "interval_checkpoints")) {
      const legacySteps = Number(backup.interval_steps);
      if (Number.isFinite(legacySteps) && legacySteps > 0 && saveSteps > 0) {
        // Keep a fractional value when the legacy interval was not an exact
        // multiple. The UI will select Custom and ask the user to correct it.
        backup.interval_checkpoints = legacySteps / saveSteps;
      } else {
        backup.interval_checkpoints = 1;
      }
    }
    delete backup.interval_steps;
  }

  return {
    training: trainingObj as BackendModelConfig["training"],
    lora: (raw.lora ?? undefined) as BackendModelConfig["lora"],
    logging: (raw.logging ?? undefined) as BackendModelConfig["logging"],
    checkpoint_backup: (raw.checkpoint_backup ?? {
      enabled: false,
    }) as BackendModelConfig["checkpoint_backup"],
  };
}

export function serializeConfigToYaml(
  state: TrainingConfigState,
  includeVisionFields: boolean,
  includeVisionImageSize: boolean = includeVisionFields,
): string {
  const lora: Record<string, unknown> = {
    lora_r: state.loraRank,
    lora_alpha: state.loraAlpha,
    lora_dropout: state.loraDropout,
    target_modules: state.targetModules,
    use_rslora: state.loraVariant === "rslora",
    use_loftq: state.loraVariant === "loftq",
    use_dora: state.loraVariant === "dora",
    use_pissa: state.loraVariant === "pissa",
    loraplus_lr_ratio: state.loraPlusRatio,
  };

  if (includeVisionFields) {
    lora.finetune_vision_layers = state.finetuneVisionLayers;
    lora.finetune_language_layers = state.finetuneLanguageLayers;
    lora.finetune_attention_modules = state.finetuneAttentionModules;
    lora.finetune_mlp_modules = state.finetuneMLPModules;
  }

  const training: Record<string, unknown> = {
    max_seq_length: state.contextLength,
    num_epochs: state.epochs,
    learning_rate: state.learningRate,
    embedding_learning_rate: state.embeddingLearningRate,
    batch_size: state.batchSize,
    gradient_accumulation_steps: state.gradientAccumulation,
    warmup_steps: state.warmupSteps,
    max_steps: state.maxSteps,
    save_steps: state.saveSteps,
    save_total_limit: state.saveTotalLimit,
    eval_steps: state.evalSteps,
    early_stopping_patience: state.earlyStoppingPatience,
    weight_decay: state.weightDecay,
    random_seed: state.randomSeed,
    // A preference run ignores both toggles, so leave them out of the saved file instead of
    // exporting values the trainer will drop.
    ...(usesPreferenceObjective(
      state.trainingMethod,
      state.preferenceTrainingMethod,
    )
      ? {}
      : {
          packing: state.packing,
          train_on_completions: state.trainOnCompletions,
        }),
    gradient_checkpointing: state.gradientCheckpointing,
    offload_layers: state.offloadLayers,
    offload_vram_gb: state.offloadVramGb,
    offload_vram_gb_per_device: state.offloadVramGbPerDevice,
    prefetch_depth: state.prefetchDepth,
    offload_expert_lora_lower_rank: state.offloadExpertLoraLowerRank,
    gguf_int8_base: state.ggufInt8Base,
    lora_base_precision: state.loraBasePrecision,
    qat_scheme: state.qatScheme === "none" ? null : state.qatScheme,
    // Always written: imports patch only named keys, so an omitted 0 would keep a loaded-over weight.
    qat_distill: state.qatDistill,
    full_finetuning_precision: state.fullFinetuningPrecision,
    offload_optimizer_state: state.offloadOptimizerState,
    async_checkpoint: state.asyncCheckpoint,
    optim: state.optimizerType,
    lr_scheduler_type: state.lrSchedulerType,
    whisper_language: state.isWhisperModel ? state.whisperLanguage : null,
    // Always written, so importing an SFT file also clears a stale DPO/ORPO/CPO choice.
    // The hyperparameters are left out unless their own objective uses them.
    training_method: state.preferenceTrainingMethod.toUpperCase(),
    ...(state.preferenceTrainingMethod !== "sft"
      ? {
          max_prompt_length: state.maxPromptLength,
        }
      : {}),
    ...(state.preferenceTrainingMethod !== "sft" &&
    state.preferenceTrainingMethod !== "grpo"
      ? {
          dpo_beta: state.dpoBeta,
        }
      : {}),
    ...(state.preferenceTrainingMethod === "cpo"
      ? { cpo_alpha: state.cpoAlpha }
      : {}),
    ...(state.preferenceTrainingMethod === "dpo"
      ? {
          dpo_loss_type: state.dpoLossType,
          rpo_alpha: state.rpoAlpha,
        }
      : {}),
    ...(state.preferenceTrainingMethod === "grpo"
      ? {
          grpo_num_generations: state.grpoNumGenerations,
          grpo_max_completion_length: state.grpoMaxCompletionLength,
          grpo_beta: state.grpoBeta,
          grpo_temperature: state.grpoTemperature,
          grpo_epsilon: state.grpoEpsilon,
          grpo_num_iterations: state.grpoNumIterations,
          grpo_loss_type: state.grpoLossType,
          grpo_reward_funcs: state.grpoRewardFuncs,
          grpo_use_vllm: state.grpoUseVllm,
          grpo_kl_early_stop_threshold: state.grpoKlEarlyStopThreshold,
          grpo_kl_early_stop_patience: state.grpoKlEarlyStopPatience,
          grpo_stop_strings: state.grpoStopStrings,
          ...(state.grpoReasoningOpenTag.trim() &&
          state.grpoReasoningCloseTag.trim()
            ? {
                grpo_reasoning_open_tag: state.grpoReasoningOpenTag.trim(),
                grpo_reasoning_close_tag: state.grpoReasoningCloseTag.trim(),
              }
            : {}),
          ...(state.grpoEnableThinking !== null
            ? { grpo_enable_thinking: state.grpoEnableThinking }
            : {}),
        }
      : {}),
  };
  // Only when on, so a file exported without the feature reads exactly as before.
  if (state.drafterEnabled) {
    training.drafter = drafterRequestFrom(state);
  }
  if (state.trainingMethod === "grpo") {
    training.grpo = grpoRequestFrom(state.grpo);
  }
  if (state.trainingMethod === "preference") {
    training.preference_method = state.preference.method;
    training.preference = preferenceRequestFrom(state.preference);
  }

  if (includeVisionImageSize) {
    training.vision_image_size = state.visionImageSize;
  }

  const checkpointBackup = state.checkpointBackup;
  const config = {
    training,
    lora,
    // Include every non-secret logging field read by parseYamlConfig.
    logging: {
      enable_wandb: state.enableWandb,
      wandb_project: state.wandbProject,
      enable_tensorboard: state.enableTensorboard,
      tensorboard_dir: state.tensorboardDir,
      log_frequency: state.logFrequency,
    },
    checkpoint_backup: {
      enabled: checkpointBackup.enabled,
      provider: checkpointBackup.provider,
      repo_id: checkpointBackup.repoId,
      interval_checkpoints: checkpointBackup.intervalCheckpoints,
      strategy: checkpointBackup.strategy,
      keep_remote: checkpointBackup.keepRemote,
      upload_on_stop: checkpointBackup.uploadOnStop,
      upload_on_complete: checkpointBackup.uploadOnComplete,
    },
  };

  return yaml.dump(config, { lineWidth: -1, noRefs: true });
}
