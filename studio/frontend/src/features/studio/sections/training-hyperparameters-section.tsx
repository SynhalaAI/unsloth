// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedTabsList } from "@/components/segmented-tabs";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent } from "@/components/ui/tabs";
import { usePlatformStore } from "@/config/env";
import {
  DEFAULT_HYPERPARAMS,
  LR_SCHEDULER_OPTIONS,
  MLX_OPTIMIZER_OPTIONS,
  OPTIMIZER_OPTIONS,
} from "@/config/training";
import {
  effectiveMaxPromptLength,
  maxPromptLengthCap,
  maxPromptLengthPresets,
  trainerHooksSupported,
  trainsOnGguf,
  useTrainingConfigStore,
} from "@/features/training";
import { useSystemInfo } from "@/hooks/use-system";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useId, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ParamsRow, ParamsSliderRow } from "./params-section-controls";
import {
  DpoPreferenceParams,
  cpoAlphaTooltip,
  preferenceBetaTooltip,
  preferenceModeTooltip,
} from "./dpo-preference-params";
import { GrpoParams } from "./grpo-params";
import { TrainingMemoryParams } from "./training-memory-params";

type HyperparameterTab = "optimization" | "schedule" | "memory" | "preference";

// Whisper language names accepted by WhisperProcessor.from_pretrained(language=...).
// Keep in sync with transformers.models.whisper.tokenization_whisper.LANGUAGES.
const WHISPER_LANGUAGES = [
  "English",
  "Sinhala",
  "Hindi",
  "Tamil",
  "Telugu",
  "Malayalam",
  "Kannada",
  "Bengali",
  "Marathi",
  "Gujarati",
  "Punjabi",
  "Urdu",
  "Nepali",
  "Arabic",
  "Hebrew",
  "Persian",
  "Turkish",
  "Chinese",
  "Cantonese",
  "Japanese",
  "Korean",
  "Thai",
  "Vietnamese",
  "Indonesian",
  "Malay",
  "French",
  "German",
  "Spanish",
  "Catalan",
  "Italian",
  "Portuguese",
  "Dutch",
  "Russian",
  "Ukrainian",
  "Polish",
  "Czech",
  "Romanian",
  "Greek",
  "Swedish",
  "Norwegian",
  "Danish",
  "Finnish",
  "Hungarian",
  "Bulgarian",
  "Serbian",
  "Croatian",
  "Slovak",
  "Slovenian",
  "Lithuanian",
  "Latvian",
  "Estonian",
  "Icelandic",
  "Welsh",
  "Irish",
  "Scottish Gaelic",
  "Afrikaans",
  "Swahili",
  "Yoruba",
  "Hausa",
  "Zulu",
  "Amharic",
  "Somali",
  "Kazakh",
  "Uzbek",
  "Azerbaijani",
  "Georgian",
  "Armenian",
  "Mongolian",
  "Tibetan",
  "Burmese",
  "Khmer",
  "Lao",
  "Javanese",
  "Sundanese",
  "Tagalog",
  "Maori",
  "Hawaiian",
  "Latin",
  "Esperanto",
];

type StudioT = ReturnType<typeof useT>;

function formatOptimizerLabel(
  value: string,
  fallback: string,
  t: StudioT,
): string {
  switch (value) {
    case "adamw_8bit":
      return t("studio.params.optimizerOptions.adamw8bit");
    case "paged_adamw_8bit":
      return t("studio.params.optimizerOptions.pagedAdamw8bit");
    case "adamw_bnb_8bit":
      return t("studio.params.optimizerOptions.adamwBnb8bit");
    case "paged_adamw_32bit":
      return t("studio.params.optimizerOptions.pagedAdamw32bit");
    case "adamw_torch":
      return t("studio.params.optimizerOptions.adamwTorch");
    case "adamw_torch_fused":
      return t("studio.params.optimizerOptions.adamwTorchFused");
    case "adamw_torch_8bit":
      return t("studio.params.optimizerOptions.adamwTorch8bit");
    case "adamw_4bit_unsloth":
      return t("studio.params.optimizerOptions.adamw4bitUnsloth");
    case "lion_8bit":
      return t("studio.params.optimizerOptions.lion8bit");
    case "paged_lion_8bit":
      return t("studio.params.optimizerOptions.pagedLion8bit");
    case "ademamix_8bit":
      return t("studio.params.optimizerOptions.ademamix8bit");
    case "paged_ademamix_8bit":
      return t("studio.params.optimizerOptions.pagedAdemamix8bit");
    case "muon":
      return t("studio.params.optimizerOptions.muon");
    case "muon_8bit":
      return t("studio.params.optimizerOptions.muon8bit");
    default:
      return fallback;
  }
}

function formatSchedulerLabel(
  value: string,
  fallback: string,
  t: StudioT,
): string {
  switch (value) {
    case "linear":
      return t("studio.params.lrSchedulerOptions.linear");
    case "cosine":
      return t("studio.params.lrSchedulerOptions.cosine");
    case "constant_with_warmup":
      return t("studio.params.lrSchedulerOptions.constantWithWarmup");
    case "constant":
      return t("studio.params.lrSchedulerOptions.constant");
    default:
      return fallback;
  }
}

export function TrainingHyperparametersSection({
  useEpochs,
  epochsSliderMax,
}: {
  useEpochs: boolean;
  epochsSliderMax: number;
}): ReactElement {
  const t = useT();
  const platformDeviceType = usePlatformStore((state) => state.deviceType);
  const cpuTrainingHost = usePlatformStore((state) => state.isCpuTrainingHost());
  const system = useSystemInfo();
  const store = useTrainingConfigStore(
    useShallow((state) => ({
      epochs: state.epochs,
      contextLength: state.contextLength,
      isPreferenceDataset: state.isPreferenceDataset,
      isGrpoDataset: state.isGrpoDataset,
      preferenceTrainingMethod: state.preferenceTrainingMethod,
      dpoBeta: state.dpoBeta,
      cpoAlpha: state.cpoAlpha,
      dpoLossType: state.dpoLossType,
      rpoAlpha: state.rpoAlpha,
      maxPromptLength: state.maxPromptLength,
      grpoNumGenerations: state.grpoNumGenerations,
      grpoMaxCompletionLength: state.grpoMaxCompletionLength,
      grpoBeta: state.grpoBeta,
      grpoTemperature: state.grpoTemperature,
      grpoEpsilon: state.grpoEpsilon,
      grpoNumIterations: state.grpoNumIterations,
      grpoLossType: state.grpoLossType,
      grpoRewardFuncs: state.grpoRewardFuncs,
      grpoUseVllm: state.grpoUseVllm,
      grpoKlEarlyStopThreshold: state.grpoKlEarlyStopThreshold,
      grpoKlEarlyStopPatience: state.grpoKlEarlyStopPatience,
      grpoStopStrings: state.grpoStopStrings,
      grpoReasoningOpenTag: state.grpoReasoningOpenTag,
      grpoReasoningCloseTag: state.grpoReasoningCloseTag,
      grpoEnableThinking: state.grpoEnableThinking,
      isDecision: state.modelType === "decision",
      isCpt: state.trainingMethod === "cpt",
      isEmbedding: state.isEmbeddingModel || state.modelType === "embeddings",
      isWhisperModel: state.isWhisperModel,
      optimizerType: state.optimizerType,
      lrSchedulerType: state.lrSchedulerType,
      batchSize: state.batchSize,
      gradientAccumulation: state.gradientAccumulation,
      weightDecay: state.weightDecay,
      warmupSteps: state.warmupSteps,
      saveSteps: state.saveSteps,
      saveTotalLimit: state.saveTotalLimit,
      asyncCheckpoint: state.asyncCheckpoint,
      trainingGguf: state.trainingGguf,
      selectedModel: state.selectedModel,
      evalSteps: state.evalSteps,
      earlyStoppingPatience: state.earlyStoppingPatience,
      randomSeed: state.randomSeed,
      setPreferenceTrainingMethod: state.setPreferenceTrainingMethod,
      setDpoBeta: state.setDpoBeta,
      setCpoAlpha: state.setCpoAlpha,
      setDpoLossType: state.setDpoLossType,
      setRpoAlpha: state.setRpoAlpha,
      setMaxPromptLength: state.setMaxPromptLength,
      setGrpoNumGenerations: state.setGrpoNumGenerations,
      setGrpoMaxCompletionLength: state.setGrpoMaxCompletionLength,
      setGrpoBeta: state.setGrpoBeta,
      setGrpoTemperature: state.setGrpoTemperature,
      setGrpoEpsilon: state.setGrpoEpsilon,
      setGrpoNumIterations: state.setGrpoNumIterations,
      setGrpoLossType: state.setGrpoLossType,
      setGrpoRewardFuncs: state.setGrpoRewardFuncs,
      setGrpoUseVllm: state.setGrpoUseVllm,
      setGrpoKlEarlyStopThreshold: state.setGrpoKlEarlyStopThreshold,
      setGrpoKlEarlyStopPatience: state.setGrpoKlEarlyStopPatience,
      setGrpoStopStrings: state.setGrpoStopStrings,
      setGrpoReasoningOpenTag: state.setGrpoReasoningOpenTag,
      setGrpoReasoningCloseTag: state.setGrpoReasoningCloseTag,
      setGrpoEnableThinking: state.setGrpoEnableThinking,
      setOptimizerType: state.setOptimizerType,
      setLrSchedulerType: state.setLrSchedulerType,
      setBatchSize: state.setBatchSize,
      setGradientAccumulation: state.setGradientAccumulation,
      setWeightDecay: state.setWeightDecay,
      setWarmupSteps: state.setWarmupSteps,
      setEpochs: state.setEpochs,
      setSaveSteps: state.setSaveSteps,
      setSaveTotalLimit: state.setSaveTotalLimit,
      setAsyncCheckpoint: state.setAsyncCheckpoint,
      setEvalSteps: state.setEvalSteps,
      setEarlyStoppingPatience: state.setEarlyStoppingPatience,
      setRandomSeed: state.setRandomSeed,
      whisperLanguage: state.whisperLanguage,
      setWhisperLanguage: state.setWhisperLanguage,
    })),
  );
  // Only mounted in advanced mode, so start expanded.
  const [open, setOpen] = useState(true);
  const [tab, setTab] = useState<HyperparameterTab>("optimization");
  const isGrpoMode = store.preferenceTrainingMethod === "grpo" && !store.isCpt;
  const showPreferenceTab =
    store.isPreferenceDataset ||
    store.isGrpoDataset ||
    store.preferenceTrainingMethod !== "sft";
  // CPT trains every token, so the preference/RL objective and its knobs never apply.
  const showPreferenceRows =
    store.preferenceTrainingMethod !== "sft" && !store.isCpt;
  // Mirror the trainers' own cap so the row cannot offer a value the run would reduce.
  const promptLengthCap = maxPromptLengthCap(store.contextLength);
  const effectivePromptLength = effectiveMaxPromptLength(
    store.contextLength,
    store.maxPromptLength,
  );
  const promptLengthPresets = maxPromptLengthPresets(store.contextLength);
  const activeTab =
    tab === "preference" && !showPreferenceTab ? "optimization" : tab;
  const [checkpointLimitDraft, setCheckpointLimitDraft] = useState<
    string | null
  >(null);
  const [lastCheckpointLimit, setLastCheckpointLimit] = useState(
    DEFAULT_HYPERPARAMS.saveTotalLimit,
  );
  const checkpointToggleId = useId();
  const checkpointLimitId = useId();
  const asyncCheckpointId = useId();
  const showAsyncCheckpoint =
    store.saveSteps > 0 &&
    !trainsOnGguf(store) &&
    platformDeviceType !== "mac" &&
    trainerHooksSupported(system, cpuTrainingHost);
  const limitsCheckpoints = store.saveTotalLimit > 0;
  const isMac = platformDeviceType === "mac";
  const optimizerOptions = isMac ? MLX_OPTIMIZER_OPTIONS : OPTIMIZER_OPTIONS;
  const isCudaAliasOptimizer =
    OPTIMIZER_OPTIONS.some((option) => option.value === store.optimizerType) &&
    !MLX_OPTIMIZER_OPTIONS.some((option) => option.value === store.optimizerType);
  const selectedOptimizer =
    isMac && isCudaAliasOptimizer ? "adamw" : store.optimizerType;
  const tabs = [
    { value: "optimization", label: t("studio.params.optimization") },
    { value: "schedule", label: t("studio.params.schedule") },
    { value: "memory", label: t("studio.params.memory") },
    ...(showPreferenceTab
      ? [{ value: "preference" as const, label: isGrpoMode ? "GRPO" : "Preference" }]
      : []),
  ] as const;

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={`size-3.5 transition-transform ${open ? "rotate-180" : ""}`}
        />
        {t("studio.params.trainingHyperparameters")}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-5 data-[state=open]:overflow-visible">
        <Tabs
          value={activeTab}
          onValueChange={(value) => setTab(value as HyperparameterTab)}
          className="w-full"
        >
          <div className="flex justify-start">
            <SegmentedTabsList
              value={activeTab}
              options={tabs}
              ariaLabel={t("studio.params.trainingHyperparameters")}
              className={`w-full max-w-[calc(520px*var(--ui-space-scale,1))] [&>button]:px-6 ${
                showPreferenceTab
                  ? "max-sm:[&>button]:px-1.5"
                  : "max-sm:[&>button]:px-2.5"
              }`}
            />
          </div>

          <TabsContent
            value="optimization"
            className="mt-3 flex flex-col gap-3"
          >
            {!store.isDecision && (
              <ParamsRow
                label={t("studio.params.optimizer")}
                tooltip={
                  <>
                    {t(
                      isMac
                        ? "studio.params.optimizerTooltipMlx"
                        : "studio.params.optimizerTooltip",
                    )}{" "}
                    <a
                      href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-primary underline"
                    >
                      {t("studio.params.readMore")}
                    </a>
                  </>
                }
              >
                <Select
                  value={selectedOptimizer}
                  onValueChange={store.setOptimizerType}
                >
                  <SelectTrigger className="w-48">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {optimizerOptions.map((option) => (
                      <SelectItem key={option.value} value={option.value}>
                        {formatOptimizerLabel(option.value, option.label, t)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </ParamsRow>
            )}
            <ParamsRow
              label={t("studio.params.lrScheduler")}
              tooltip={
                <>
                  {t("studio.params.lrSchedulerTooltip")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </>
              }
            >
              <Select
                value={store.lrSchedulerType}
                onValueChange={store.setLrSchedulerType}
              >
                <SelectTrigger className="w-48">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {LR_SCHEDULER_OPTIONS.map((option) => (
                    <SelectItem key={option.value} value={option.value}>
                      {formatSchedulerLabel(option.value, option.label, t)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </ParamsRow>
            <ParamsSliderRow
              label={t("studio.params.batchSize")}
              tooltip={
                <>
                  {t("studio.params.batchSizeTooltip")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </>
              }
              value={store.batchSize}
              onChange={store.setBatchSize}
              min={1}
              max={32}
              step={1}
            />
            <ParamsSliderRow
              label={t("studio.params.gradAccum")}
              tooltip={
                <>
                  {t("studio.params.gradAccumTooltip")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </>
              }
              value={store.gradientAccumulation}
              onChange={store.setGradientAccumulation}
              min={1}
              max={64}
              step={1}
            />
            <ParamsRow
              label={t("studio.params.weightDecay")}
              tooltip={
                <>
                  {t("studio.params.weightDecayTooltip")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </>
              }
            >
              <Input
                type="number"
                step="0.001"
                value={store.weightDecay}
                onChange={(event) =>
                  store.setWeightDecay(Number(event.target.value))
                }
                className="w-28 font-mono"
              />
            </ParamsRow>
          </TabsContent>

          {showPreferenceTab && (
            <TabsContent
              value="preference"
              className="mt-3 flex flex-col gap-3"
            >
              <ParamsRow
                label="Preference mode"
                tooltip={preferenceModeTooltip()}
              >
                <Select
                  value={store.preferenceTrainingMethod}
                  onValueChange={(value) =>
                    store.setPreferenceTrainingMethod(
                      value as "sft" | "dpo" | "orpo" | "cpo" | "grpo",
                    )
                  }
                >
                  <SelectTrigger className="w-36">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="sft">SFT</SelectItem>
                    <SelectItem value="dpo">DPO</SelectItem>
                    <SelectItem value="orpo">ORPO</SelectItem>
                    <SelectItem value="cpo">CPO</SelectItem>
                    <SelectItem value="grpo">GRPO</SelectItem>
                  </SelectContent>
                </Select>
              </ParamsRow>
              {showPreferenceRows && !isGrpoMode && !store.isPreferenceDataset && (
                <p className="text-ui-11p5 leading-relaxed text-destructive">
                  {t("studio.training.validation.preferenceDatasetMismatch")}
                </p>
              )}
              {isGrpoMode && !store.isGrpoDataset && (
                <p className="text-ui-11p5 leading-relaxed text-destructive">
                  GRPO needs a dataset with a prompt (or question/problem) column,
                  optionally paired with a verifiable answer column.
                </p>
              )}
              {store.isCpt && store.preferenceTrainingMethod !== "sft" && (
                <p className="text-ui-11p5 leading-relaxed text-muted-foreground">
                  CPT trains every token, so the preference objective and its
                  knobs are ignored.
                </p>
              )}
              {showPreferenceRows && (
                <>
                  {!isGrpoMode && (
                    <>
                      <ParamsSliderRow
                        label={
                          store.preferenceTrainingMethod === "orpo"
                            ? "ORPO β"
                            : store.preferenceTrainingMethod === "cpo"
                              ? "CPO β"
                              : "DPO β"
                        }
                        tooltip={preferenceBetaTooltip(
                          store.preferenceTrainingMethod,
                        )}
                        value={store.dpoBeta}
                        onChange={store.setDpoBeta}
                        min={0.001}
                        max={2}
                        step={0.001}
                      />
                      {store.preferenceTrainingMethod === "dpo" && (
                        <DpoPreferenceParams
                          dpoLossType={store.dpoLossType}
                          rpoAlpha={store.rpoAlpha}
                          onDpoLossTypeChange={store.setDpoLossType}
                          onRpoAlphaChange={store.setRpoAlpha}
                        />
                      )}
                      {store.preferenceTrainingMethod === "cpo" && (
                        <ParamsSliderRow
                          label="CPO α"
                          tooltip={cpoAlphaTooltip()}
                          value={store.cpoAlpha}
                          onChange={store.setCpoAlpha}
                          min={0}
                          max={10}
                          step={0.1}
                        />
                      )}
                    </>
                  )}
                  {isGrpoMode && (
                    <GrpoParams
                      isMac={isMac}
                      contextLength={store.contextLength}
                      effectivePromptLength={effectivePromptLength}
                      numGenerations={store.grpoNumGenerations}
                      maxCompletionLength={store.grpoMaxCompletionLength}
                      grpoBeta={store.grpoBeta}
                      grpoTemperature={store.grpoTemperature}
                      grpoEpsilon={store.grpoEpsilon}
                      grpoNumIterations={store.grpoNumIterations}
                      grpoLossType={store.grpoLossType}
                      grpoRewardFuncs={store.grpoRewardFuncs}
                      grpoUseVllm={store.grpoUseVllm}
                      grpoKlEarlyStopThreshold={store.grpoKlEarlyStopThreshold}
                      grpoKlEarlyStopPatience={store.grpoKlEarlyStopPatience}
                      grpoStopStrings={store.grpoStopStrings}
                      grpoReasoningOpenTag={store.grpoReasoningOpenTag}
                      grpoReasoningCloseTag={store.grpoReasoningCloseTag}
                      grpoEnableThinking={store.grpoEnableThinking}
                      onNumGenerationsChange={store.setGrpoNumGenerations}
                      onMaxCompletionLengthChange={
                        store.setGrpoMaxCompletionLength
                      }
                      onGrpoBetaChange={store.setGrpoBeta}
                      onGrpoTemperatureChange={store.setGrpoTemperature}
                      onGrpoEpsilonChange={store.setGrpoEpsilon}
                      onGrpoNumIterationsChange={store.setGrpoNumIterations}
                      onGrpoLossTypeChange={store.setGrpoLossType}
                      onGrpoRewardFuncsChange={store.setGrpoRewardFuncs}
                      onGrpoUseVllmChange={store.setGrpoUseVllm}
                      onGrpoKlEarlyStopThresholdChange={
                        store.setGrpoKlEarlyStopThreshold
                      }
                      onGrpoKlEarlyStopPatienceChange={
                        store.setGrpoKlEarlyStopPatience
                      }
                      onGrpoStopStringsChange={store.setGrpoStopStrings}
                      onGrpoReasoningOpenTagChange={
                        store.setGrpoReasoningOpenTag
                      }
                      onGrpoReasoningCloseTagChange={
                        store.setGrpoReasoningCloseTag
                      }
                      onGrpoEnableThinkingChange={
                        store.setGrpoEnableThinking
                      }
                    />
                  )}
                  <ParamsRow
                    label="Max prompt length"
                    tooltip={
                      <>
                        Prompt tokens kept for the preference pairs. The trainers
                        also cap this at half the context length (
                        {promptLengthCap}), so a larger value is reduced.
                      </>
                    }
                  >
                    <Select
                      value={String(effectivePromptLength)}
                      onValueChange={(value) =>
                        store.setMaxPromptLength(Number(value))
                      }
                    >
                      <SelectTrigger className="w-28">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {!promptLengthPresets.includes(
                          effectivePromptLength,
                        ) && (
                          <SelectItem value={String(effectivePromptLength)}>
                            {effectivePromptLength} (Custom)
                          </SelectItem>
                        )}
                        {promptLengthPresets.map((length) => (
                          <SelectItem key={length} value={String(length)}>
                            {length}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </ParamsRow>
                  {effectivePromptLength < store.maxPromptLength && (
                    <p className="text-ui-11p5 leading-relaxed text-muted-foreground">
                      {store.maxPromptLength} exceeds half the context length;
                      the run uses {effectivePromptLength}.
                    </p>
                  )}
                </>
              )}
            </TabsContent>
          )}

          <TabsContent value="schedule" className="mt-3 flex flex-col gap-3">
            <ParamsSliderRow
              label={t("studio.params.warmupSteps")}
              tooltip={
                <>
                  {t("studio.params.warmupStepsTooltip")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </>
              }
              value={store.warmupSteps}
              onChange={store.setWarmupSteps}
              min={0}
              max={100}
              step={1}
            />
            {!useEpochs && (
              <ParamsSliderRow
                label={t("studio.params.epochs")}
                tooltip={
                  <>
                    {t("studio.params.scheduleEpochsTooltip")}{" "}
                    <a
                      href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-primary underline"
                    >
                      {t("studio.params.readMore")}
                    </a>
                  </>
                }
                value={store.epochs}
                onChange={store.setEpochs}
                min={0}
                max={epochsSliderMax}
                step={1}
              />
            )}
            {!store.isDecision && (
              <ParamsRow
                label={t("studio.params.saveSteps")}
                tooltip={
                  <>
                    {t("studio.params.saveStepsTooltip")}{" "}
                    <a
                      href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-primary underline"
                    >
                      {t("studio.params.readMore")}
                    </a>
                  </>
                }
              >
                <Input
                  id="training-save-steps"
                  type="number"
                  value={store.saveSteps}
                  onChange={(event) =>
                    store.setSaveSteps(Number(event.target.value))
                  }
                  className="w-28 font-mono"
                />
              </ParamsRow>
            )}
            {!store.isDecision && (
              <>
                <ParamsRow
                  label={t("studio.params.keepLatestCheckpoints")}
                  htmlFor={checkpointToggleId}
                  tooltip={t("studio.params.keepLatestCheckpointsTooltip")}
                >
                  <Switch
                    id={checkpointToggleId}
                    checked={limitsCheckpoints}
                    onCheckedChange={(checked) => {
                      if (!checked) {
                        setLastCheckpointLimit(store.saveTotalLimit);
                        setCheckpointLimitDraft(null);
                      }
                      store.setSaveTotalLimit(
                        checked ? lastCheckpointLimit : 0,
                      );
                    }}
                  />
                </ParamsRow>
                {limitsCheckpoints && (
                  <ParamsRow
                    label={t("studio.params.checkpointLimit")}
                    htmlFor={checkpointLimitId}
                  >
                    <Input
                      id={checkpointLimitId}
                      type="number"
                      inputMode="numeric"
                      min={1}
                      max={100}
                      step={1}
                      value={checkpointLimitDraft ?? store.saveTotalLimit}
                      onChange={(event) => {
                        const input = event.currentTarget;
                        setCheckpointLimitDraft(input.value);
                        if (
                          input.validity.valid &&
                          Number.isInteger(input.valueAsNumber)
                        ) {
                          store.setSaveTotalLimit(input.valueAsNumber);
                        }
                      }}
                      onBlur={() => setCheckpointLimitDraft(null)}
                      className="w-28 font-mono"
                    />
                  </ParamsRow>
                )}
                {showAsyncCheckpoint && (
                  <ParamsRow
                    label={t("studio.params.asyncCheckpoint")}
                    htmlFor={asyncCheckpointId}
                    tooltip={t("studio.params.asyncCheckpointTooltip")}
                  >
                    <Switch
                      id={asyncCheckpointId}
                      data-testid="async-checkpoint"
                      checked={store.asyncCheckpoint}
                      onCheckedChange={(checked) =>
                        store.setAsyncCheckpoint(checked)
                      }
                    />
                  </ParamsRow>
                )}
              </>
            )}
            <ParamsRow
              label={t("studio.params.evalSteps")}
              tooltip={t("studio.params.evalStepsTooltip")}
            >
              <Input
                type="number"
                step="0.01"
                min="0.0"
                max="1.0"
                value={store.evalSteps}
                onChange={(event) =>
                  store.setEvalSteps(Number(event.target.value))
                }
                className="w-28 font-mono"
              />
            </ParamsRow>
            {!store.isDecision && !store.isEmbedding && !isGrpoMode && (
              <ParamsRow
                label={t("studio.params.earlyStoppingPatience")}
                tooltip={t("studio.params.earlyStoppingPatienceTooltip")}
              >
                <Input
                  type="number"
                  step="1"
                  min="0"
                  max="1000"
                  disabled={store.evalSteps <= 0}
                  value={store.earlyStoppingPatience}
                  onChange={(event) =>
                    store.setEarlyStoppingPatience(Number(event.target.value))
                  }
                  className="w-28 font-mono"
                />
              </ParamsRow>
            )}
            <ParamsRow
              label={t("studio.params.seed")}
              tooltip={t("studio.params.seedTooltip")}
            >
              <Input
                type="number"
                value={store.randomSeed}
                onChange={(event) =>
                  store.setRandomSeed(Number(event.target.value))
                }
                className="w-28 font-mono"
              />
            </ParamsRow>
            {store.isWhisperModel && (
              <ParamsRow
                label="Whisper language"
                tooltip="Language the Whisper decoder is trained to emit. Leave blank for English."
              >
                <Select
                  value={store.whisperLanguage ?? "English"}
                  onValueChange={(value) =>
                    store.setWhisperLanguage(value === "English" ? null : value)
                  }
                >
                  <SelectTrigger className="w-40 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {WHISPER_LANGUAGES.map((lang) => (
                      <SelectItem key={lang} value={lang}>
                        {lang}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </ParamsRow>
            )}
          </TabsContent>

          <TrainingMemoryParams />
        </Tabs>
      </CollapsibleContent>
    </Collapsible>
  );
}
