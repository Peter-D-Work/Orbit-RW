/** Monotonic request sequence used to drop stale async panel responses. */
export class LatestRequestGuard {
  private sequence = 0;

  next(): number {
    this.sequence += 1;
    return this.sequence;
  }

  invalidate(): number {
    this.sequence += 1;
    return this.sequence;
  }

  isCurrent(token: number): boolean {
    return token === this.sequence;
  }
}
