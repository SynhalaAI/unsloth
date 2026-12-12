// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GrpoRewardFunc } from "@/types/training";

export interface GrpoRewardScoreBound {
  min: number;
  max: number;
}

/** Per-preset reward score bounds matching ``studio/backend/core/training/grpo_rewards.py``. */
export const GRPO_REWARD_SCORE_BOUNDS: Record<
  GrpoRewardFunc,
  GrpoRewardScoreBound
> = {
  answer_match: { min: 0, max: 1.0 },
  answer_format: { min: 0, max: 0.5 },
  reasoning_format: { min: 0, max: 0.5 },
  reasoning_depth: { min: -0.75, max: 0.25 },
  conciseness: { min: 0, max: 0.25 },
};

function roundScore(value: number): number {
  return Math.round(value * 10000) / 10000;
}

export function computeGrpoRewardBounds(
  rewardFuncs: readonly GrpoRewardFunc[],
): GrpoRewardScoreBound {
  let min = 0;
  let max = 0;
  for (const fn of new Set(rewardFuncs)) {
    const bound = GRPO_REWARD_SCORE_BOUNDS[fn];
    if (!bound) continue;
    min += bound.min;
    max += bound.max;
  }
  return { min: roundScore(min), max: roundScore(max) };
}

export function formatRewardScore(value: number): string {
  const rounded = roundScore(value);
  if (rounded > 0) return `+${rounded}`;
  return String(rounded);
}
