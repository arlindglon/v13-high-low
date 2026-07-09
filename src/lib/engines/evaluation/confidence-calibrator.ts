// =============================================================================
// Adaptive Confidence Calibration — Phase 4
// =============================================================================
// Confidence must never be fixed. It must reflect actual reliability.
//
// If prediction confidence is 92% but last-20 accuracy is 42%,
// automatically reduce effective confidence.
//
// If recent performance is consistently good, increase confidence gradually.
// =============================================================================

export interface CalibrationResult {
  originalConfidence: number;
  calibratedConfidence: number;
  adjustment: number;       // negative = reduced, positive = increased
  reason: string;
  recentAccuracy: number;
  calibrationFactor: number; // 0-1 multiplier applied
}

class ConfidenceCalibrator {
  private recentConfidences: number[] = [];
  private recentCorrectness: boolean[] = [];

  /**
   * Calibrate a confidence value based on recent performance.
   */
  calibrate(originalConfidence: number, recentAccuracy: number, windowSize: number = 20): CalibrationResult {
    // If we don't have enough data, don't calibrate
    if (recentAccuracy < 0 || windowSize < 5) {
      return {
        originalConfidence,
        calibratedConfidence: originalConfidence,
        adjustment: 0,
        reason: 'Insufficient data for calibration',
        recentAccuracy,
        calibrationFactor: 1.0,
      };
    }

    // Calculate the gap between confidence and actual accuracy
    const gap = originalConfidence - recentAccuracy;
    let calibrationFactor = 1.0;
    let reason = '';

    if (gap > 0.15) {
      // Overconfident: confidence much higher than accuracy → reduce
      // Reduce by up to 40% of the gap
      const reduction = gap * 0.4;
      calibrationFactor = 1 - (reduction / originalConfidence);
      calibrationFactor = Math.max(0.5, calibrationFactor); // floor at 50%
      reason = `Overconfident: conf ${(originalConfidence * 100).toFixed(0)}% vs recent ${(recentAccuracy * 100).toFixed(0)}% — reduced by ${((1 - calibrationFactor) * 100).toFixed(0)}%`;
    } else if (gap < -0.10) {
      // Underconfident: accuracy higher than confidence → increase slightly
      const increase = Math.abs(gap) * 0.2;
      calibrationFactor = 1 + (increase / originalConfidence);
      calibrationFactor = Math.min(1.15, calibrationFactor); // cap at +15%
      reason = `Underconfident: recent accuracy (${(recentAccuracy * 100).toFixed(0)}%) exceeds confidence (${(originalConfidence * 100).toFixed(0)}%) — increased by ${((calibrationFactor - 1) * 100).toFixed(0)}%`;
    } else {
      // Well-calibrated
      reason = `Well-calibrated: conf ${(originalConfidence * 100).toFixed(0)}% vs recent ${(recentAccuracy * 100).toFixed(0)}% — no adjustment`;
    }

    const calibratedConfidence = Math.max(0.3, Math.min(0.97, originalConfidence * calibrationFactor));
    const adjustment = calibratedConfidence - originalConfidence;

    // Track for future calibration
    this.recentConfidences.push(calibratedConfidence);
    if (this.recentConfidences.length > 50) this.recentConfidences.shift();

    return {
      originalConfidence,
      calibratedConfidence,
      adjustment,
      reason,
      recentAccuracy,
      calibrationFactor,
    };
  }

  /**
   * Record an outcome for tracking.
   */
  recordOutcome(confidence: number, wasCorrect: boolean): void {
    this.recentConfidences.push(confidence);
    this.recentCorrectness.push(wasCorrect);
    if (this.recentConfidences.length > 100) this.recentConfidences.shift();
    if (this.recentCorrectness.length > 100) this.recentCorrectness.shift();
  }

  /**
   * Get current calibration stats.
   */
  getStats(): {
    avgConfidence: number;
    avgAccuracy: number;
    calibrationError: number;
    sampleSize: number;
  } {
    const n = this.recentCorrectness.length;
    const avgConf = this.recentConfidences.length > 0
      ? this.recentConfidences.reduce((a, b) => a + b, 0) / this.recentConfidences.length : 0;
    const avgAcc = n > 0
      ? this.recentCorrectness.filter(Boolean).length / n : 0;
    return {
      avgConfidence: avgConf,
      avgAccuracy: avgAcc,
      calibrationError: Math.abs(avgConf - avgAcc),
      sampleSize: n,
    };
  }

  reset(): void {
    this.recentConfidences = [];
    this.recentCorrectness = [];
  }
}

export const confidenceCalibrator = new ConfidenceCalibrator();
