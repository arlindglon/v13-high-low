// =============================================================================
// Champion-Challenger System — Phase 10
// =============================================================================
// Maintains a Champion engine and Challenger engine.
// If the challenger consistently outperforms the champion over a configurable
// evaluation window, the Meta Learner gradually promotes the challenger.
// Never switches instantly — only after statistical evidence.
// =============================================================================

export interface ChampionChallengerState {
  champion: string;
  challenger: string | null;
  championAccuracy: number;
  challengerAccuracy: number;
  evaluationWindow: number;  // how many predictions before promotion check
  currentWindow: number;     // how many predictions in current window
  championWins: number;      // champion outperformed challenger count
  challengerWins: number;    // challenger outperformed champion count
  promotionThreshold: number; // fraction of challengerWins needed to promote
  lastSwitch: string | null;
  history: { timestamp: string; champion: string; challenger: string | null }[];
}

class ChampionChallengerService {
  private state: ChampionChallengerState = {
    champion: 'roulette',
    challenger: null,
    championAccuracy: 0,
    challengerAccuracy: 0,
    evaluationWindow: 100,
    currentWindow: 0,
    championWins: 0,
    challengerWins: 0,
    promotionThreshold: 0.60, // challenger must win 60% of comparisons
    lastSwitch: null,
    history: [],
  };

  /**
   * Update the champion-challenger tracking with a new outcome.
   * @param engineAccuracies - Map of engineId → wasCorrect for this spin
   */
  updateOutcome(engineAccuracies: Record<string, boolean>): void {
    const engines = Object.keys(engineAccuracies);
    if (engines.length < 2) return;

    // Find the best non-champion engine to be the challenger
    const nonChampionEngines = engines.filter(e => e !== this.state.champion);
    if (nonChampionEngines.length === 0) return;

    // Pick the challenger with the best recent performance
    const challenger = nonChampionEngines.reduce((best, e) => {
      if (!this.state.challenger || e === this.state.challenger) return e;
      return best;
    });
    this.state.challenger = challenger;

    const champCorrect = engineAccuracies[this.state.champion] ?? false;
    const challCorrect = engineAccuracies[challenger] ?? false;

    if (champCorrect && !challCorrect) this.state.championWins++;
    else if (!champCorrect && challCorrect) this.state.challengerWins++;

    this.state.currentWindow++;

    // Check for promotion
    if (this.state.currentWindow >= this.state.evaluationWindow) {
      this.checkPromotion();
    }
  }

  private checkPromotion(): void {
    const totalComparisons = this.state.championWins + this.state.challengerWins;
    if (totalComparisons < 20) {
      // Not enough data
      this.state.currentWindow = 0;
      return;
    }

    const challengerWinRate = this.state.challengerWins / totalComparisons;

    if (challengerWinRate >= this.state.promotionThreshold) {
      // Promote challenger to champion
      const oldChampion = this.state.champion;
      this.state.champion = this.state.challenger!;
      this.state.challenger = oldChampion; // old champion becomes new challenger
      this.state.lastSwitch = new Date().toISOString();
      this.state.history.push({
        timestamp: this.state.lastSwitch,
        champion: this.state.champion,
        challenger: this.state.challenger,
      });
      console.log(`[ChampionChallenger] Promoted ${this.state.champion} over ${oldChampion} (win rate ${(challengerWinRate * 100).toFixed(0)}%)`);
    }

    // Reset window
    this.state.currentWindow = 0;
    this.state.championWins = 0;
    this.state.challengerWins = 0;
  }

  getState(): ChampionChallengerState {
    return { ...this.state };
  }

  setChampion(engineId: string): void {
    this.state.champion = engineId;
    this.state.lastSwitch = new Date().toISOString();
  }

  reset(): void {
    this.state = {
      champion: 'roulette',
      challenger: null,
      championAccuracy: 0,
      challengerAccuracy: 0,
      evaluationWindow: 100,
      currentWindow: 0,
      championWins: 0,
      challengerWins: 0,
      promotionThreshold: 0.60,
      lastSwitch: null,
      history: [],
    };
  }
}

export const championChallenger = new ChampionChallengerService();
