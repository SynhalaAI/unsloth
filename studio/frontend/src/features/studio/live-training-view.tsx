// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  getTrainingRun,
  isEvaluationConfigured,
  useTrainingConfigStore,
  useTrainingRuntimeStore,
} from "@/features/training";
import type { TrainingViewData } from "@/features/training";
import { cn } from "@/lib/utils";
import type { ReactElement } from "react";
import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ChartsSection } from "./sections/charts-section";
import { OffloadPanel } from "./sections/offload-panel";
import { ProgressSection } from "./sections/progress-section";
import {
  type RunConfigOverride,
  mapRunConfigToOverride,
} from "./sections/run-config-override";
import { TrainingStartOverlay } from "./training-start-overlay";

/** A lookup issued as the run starts can briefly miss the row. */
const RUN_CONFIG_FETCH_RETRIES = 5;
const RUN_CONFIG_FETCH_RETRY_MS = 1000;

/** A stale record from a previous run falls back to the form store. */
function activeRunOverride(
  fetched: { jobId: string; override: RunConfigOverride | undefined } | null,
  jobId: string | null,
): RunConfigOverride | undefined {
  if (fetched === null || fetched.jobId !== jobId) {
    return undefined;
  }
  return fetched.override;
}

export function LiveTrainingView(): ReactElement {
  const runtime = useTrainingRuntimeStore(
    useShallow((state) => ({
      jobId: state.jobId,
      phase: state.phase,
      drafterProgress: state.drafterProgress,
      message: state.message,
      error: state.error,
      warnings: state.warnings,
      parallel: state.parallel,
      currentStep: state.currentStep,
      totalSteps: state.totalSteps,
      currentEpoch: state.currentEpoch,
      currentLoss: state.currentLoss,
      currentLearningRate: state.currentLearningRate,
      currentGradNorm: state.currentGradNorm,
      currentNumTokens: state.currentNumTokens,
      progressPercent: state.progressPercent,
      elapsedSeconds: state.elapsedSeconds,
      etaSeconds: state.etaSeconds,
      sessionStartStep: state.sessionStartStep,
      evalEnabled: state.evalEnabled,
      outputDir: state.outputDir,
      isTrainingRunning: state.isTrainingRunning,
      startModelName: state.startModelName,
      startProjectName: state.startProjectName,
      lossHistory: state.lossHistory,
      lrHistory: state.lrHistory,
      gradNormHistory: state.gradNormHistory,
      evalLossHistory: state.evalLossHistory,
      rewardAccuracyHistory: state.rewardAccuracyHistory,
      rewardMarginHistory: state.rewardMarginHistory,
      evalRewardAccuracyHistory: state.evalRewardAccuracyHistory,
      evalRewardMarginHistory: state.evalRewardMarginHistory,
      nllLossHistory: state.nllLossHistory,
      logOddsRatioHistory: state.logOddsRatioHistory,
      rewardsChosenHistory: state.rewardsChosenHistory,
      rewardsRejectedHistory: state.rewardsRejectedHistory,
      logpsChosenHistory: state.logpsChosenHistory,
      logpsRejectedHistory: state.logpsRejectedHistory,
      meanTokenAccuracyHistory: state.meanTokenAccuracyHistory,
      grpoRewardHistory: state.grpoRewardHistory,
      grpoRewardStdHistory: state.grpoRewardStdHistory,
      grpoKlHistory: state.grpoKlHistory,
      grpoCompletionLengthHistory: state.grpoCompletionLengthHistory,
      grpoClipRatioHistory: state.grpoClipRatioHistory,
      rlHistory: state.rlHistory,
      firstStepReceived: state.firstStepReceived,
      isStarting: state.isStarting,
    })),
  );

  const config = useTrainingConfigStore(
    useShallow((state) => ({
      selectedModel: state.selectedModel,
      projectName: state.projectName,
      trainingMethod: state.trainingMethod,
      preferenceTrainingMethod: state.preferenceTrainingMethod,
      grpoKlEarlyStopThreshold: state.grpoKlEarlyStopThreshold,
      grpoRewardFuncs: state.grpoRewardFuncs,
      modelType: state.modelType,
      evalSteps: state.evalSteps,
    })),
  );

  // Show the active run's saved config, not the editable form store.
  const [hiddenJobId, setHiddenJobId] = useState<string | null>(null);
  const [fetchedRunConfig, setFetchedRunConfig] = useState<{
    jobId: string;
    override: RunConfigOverride | undefined;
  } | null>(null);
  const [fetchAttempt, setFetchAttempt] = useState<{
    jobId: string;
    count: number;
  } | null>(null);
  useEffect(() => {
    if (!runtime.jobId) {
      return;
    }
    const jobId = runtime.jobId;
    if (fetchedRunConfig !== null && fetchedRunConfig.jobId === jobId) {
      return;
    }
    const attempts = fetchAttempt?.jobId === jobId ? fetchAttempt.count : 0;
    const controller = new AbortController();
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    getTrainingRun(jobId, controller.signal)
      .then((detail) => {
        setFetchedRunConfig({
          jobId,
          override: mapRunConfigToOverride(detail.config),
        });
      })
      .catch(() => {
        // Nothing in the deps changes on failure, so retry explicitly; bounded for a truly absent row.
        if (controller.signal.aborted || attempts >= RUN_CONFIG_FETCH_RETRIES) {
          return;
        }
        retryTimer = setTimeout(() => {
          setFetchAttempt({ jobId, count: attempts + 1 });
        }, RUN_CONFIG_FETCH_RETRY_MS);
      });
    return () => {
      controller.abort();
      if (retryTimer !== undefined) {
        clearTimeout(retryTimer);
      }
    };
  }, [runtime.jobId, fetchedRunConfig, fetchAttempt]);
  const runConfigOverride = activeRunOverride(fetchedRunConfig, runtime.jobId);

  // The backend's eval_enabled only reaches us through (owner-gated) status polling, so a run
  // whose eval is still being prepared can look unconfigured. The run's own saved eval_steps
  // is authoritative for "was evaluation configured", so the card doesn't tell the user to set
  // eval_steps they already set.
  const evalConfigured =
    runtime.evalEnabled ||
    isEvaluationConfigured(runConfigOverride?.evalSteps ?? config.evalSteps);

  const activeProjectName =
    runtime.startProjectName !== null
      ? runtime.startProjectName.trim() || null
      : (config.projectName || "").trim() || null;

  const viewData: TrainingViewData = {
    phase: runtime.phase,
    drafterProgress: runtime.drafterProgress,
    currentStep: runtime.currentStep,
    totalSteps: runtime.totalSteps,
    currentLoss: runtime.currentLoss,
    currentLearningRate: runtime.currentLearningRate,
    currentGradNorm: runtime.currentGradNorm,
    currentEpoch: runtime.currentEpoch,
    currentNumTokens: runtime.currentNumTokens,
    outputDir: runtime.outputDir,
    progressPercent: runtime.progressPercent,
    elapsedSeconds: runtime.elapsedSeconds,
    etaSeconds: runtime.etaSeconds,
    sessionStartStep: runtime.sessionStartStep,
    evalEnabled: evalConfigured,
    message: runtime.message,
    error: runtime.error,
    warnings: runtime.warnings,
    isTrainingRunning: runtime.isTrainingRunning,
    parallel: runtime.parallel,
    modelName: runtime.startModelName ?? config.selectedModel ?? "",
    projectName: activeProjectName,
    // The form may have been edited since start (e.g. LoRA -> Full).
    trainingMethod:
      runConfigOverride?.trainingMethod ?? config.trainingMethod ?? "",
    preferenceMethod:
      runConfigOverride?.preferenceMethod ?? config.preferenceTrainingMethod,
    isDecision:
      runConfigOverride?.isDecision ?? config.modelType === "decision",
    lossHistory: runtime.lossHistory,
    lrHistory: runtime.lrHistory,
    gradNormHistory: runtime.gradNormHistory,
    evalLossHistory: runtime.evalLossHistory,
    rewardAccuracyHistory: runtime.rewardAccuracyHistory,
    rewardMarginHistory: runtime.rewardMarginHistory,
    evalRewardAccuracyHistory: runtime.evalRewardAccuracyHistory,
    evalRewardMarginHistory: runtime.evalRewardMarginHistory,
    nllLossHistory: runtime.nllLossHistory,
    logOddsRatioHistory: runtime.logOddsRatioHistory,
    rewardsChosenHistory: runtime.rewardsChosenHistory,
    rewardsRejectedHistory: runtime.rewardsRejectedHistory,
    logpsChosenHistory: runtime.logpsChosenHistory,
    logpsRejectedHistory: runtime.logpsRejectedHistory,
    meanTokenAccuracyHistory: runtime.meanTokenAccuracyHistory,
    grpoRewardHistory: runtime.grpoRewardHistory,
    grpoRewardStdHistory: runtime.grpoRewardStdHistory,
    grpoKlHistory: runtime.grpoKlHistory,
    grpoCompletionLengthHistory: runtime.grpoCompletionLengthHistory,
    grpoClipRatioHistory: runtime.grpoClipRatioHistory,
  };

  const isPreparingPhase =
    runtime.phase === "downloading_model" ||
    runtime.phase === "downloading_dataset" ||
    runtime.phase === "loading_model" ||
    runtime.phase === "loading_dataset" ||
    runtime.phase === "configuring";
  const isWaitingForFirstStep =
    runtime.phase === "training" && !runtime.firstStepReceived;
  const overlayHidden = hiddenJobId !== null && hiddenJobId === runtime.jobId;
  const showOverlay =
    !overlayHidden &&
    (runtime.isStarting ||
      isPreparingPhase ||
      (isWaitingForFirstStep && runtime.currentStep <= 0));

  return (
    <div className={cn("relative", showOverlay && "min-h-[72dvh]")}>
      <div
        className={cn(
          "relative z-10 flex flex-col gap-6 transition-[filter]",
          showOverlay && "blur",
        )}
      >
        <div data-tour="studio-training-progress">
          <ProgressSection
            runId={runtime.jobId}
            key={runtime.jobId ?? "no-job"}
            data={viewData}
            configOverride={runConfigOverride}
          />
        </div>
        <OffloadPanel isTrainingRunning={viewData.isTrainingRunning} />
        <ChartsSection
          currentStep={viewData.currentStep}
          totalSteps={viewData.totalSteps}
          evalEnabled={viewData.evalEnabled}
          lossHistory={viewData.lossHistory}
          lrHistory={viewData.lrHistory}
          gradNormHistory={viewData.gradNormHistory}
          evalLossHistory={viewData.evalLossHistory}
          rewardAccuracyHistory={viewData.rewardAccuracyHistory}
          rewardMarginHistory={viewData.rewardMarginHistory}
          evalRewardAccuracyHistory={viewData.evalRewardAccuracyHistory}
          evalRewardMarginHistory={viewData.evalRewardMarginHistory}
          nllLossHistory={viewData.nllLossHistory}
          logOddsRatioHistory={viewData.logOddsRatioHistory}
          rewardsChosenHistory={viewData.rewardsChosenHistory}
          rewardsRejectedHistory={viewData.rewardsRejectedHistory}
          logpsChosenHistory={viewData.logpsChosenHistory}
          logpsRejectedHistory={viewData.logpsRejectedHistory}
          meanTokenAccuracyHistory={viewData.meanTokenAccuracyHistory}
          grpoRewardHistory={viewData.grpoRewardHistory}
          grpoRewardStdHistory={viewData.grpoRewardStdHistory}
          grpoKlHistory={viewData.grpoKlHistory}
          grpoCompletionLengthHistory={viewData.grpoCompletionLengthHistory}
          grpoClipRatioHistory={viewData.grpoClipRatioHistory}
          preferenceMethod={viewData.preferenceMethod}
          grpoKlThreshold={
            runConfigOverride?.grpoKlEarlyStopThreshold ??
            config.grpoKlEarlyStopThreshold
          }
          grpoRewardFuncs={
            runConfigOverride?.grpoRewardFuncs ?? config.grpoRewardFuncs
          }
          rlHistory={runtime.rlHistory}
        />
      </div>
      {showOverlay ? (
        <TrainingStartOverlay
          message={runtime.message}
          currentStep={runtime.currentStep}
          onHide={runtime.jobId ? () => setHiddenJobId(runtime.jobId) : undefined}
        />
      ) : null}
    </div>
  );
}
