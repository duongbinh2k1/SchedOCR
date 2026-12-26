// A question the server is asked again and again, while someone looks: not while the browser
// tab is hidden.

import { ApiError } from "./api.js";

export class Poller {
  #ask;
  #take;
  #wait;
  #onAnswer;
  #timer = null;
  #on = false;
  #turn = 0;

  // ask: asks, and gives the answer; take: is given each answer; wait: how long until the next
  // question (ms); onAnswer: is told whether the server answered at all.
  constructor({ ask, take, wait, onAnswer }) {
    this.#ask = ask;
    this.#take = take;
    this.#wait = wait;
    this.#onAnswer = onAnswer;
    document.addEventListener("visibilitychange", () => this.now());
  }

  start() {
    this.#on = true;
    this.now();
  }

  stop() {
    this.#on = false;
    clearTimeout(this.#timer);
  }

  // Asks at once; done when the answer was taken.
  async now() {
    clearTimeout(this.#timer);
    if (!this.#on || document.hidden) return;
    const turn = ++this.#turn;
    const wanted = () => this.#on && turn === this.#turn; // else asked again: that answer is newer
    try {
      const answer = await this.#ask();
      this.#onAnswer(true);
      if (wanted()) this.#take(answer);
    } catch (e) {
      if (!(e instanceof ApiError)) throw e;
      this.#onAnswer(e.status !== 0);
    } finally {
      // whatever happened: it must not stop asking
      if (wanted()) this.#timer = setTimeout(() => this.now(), this.#wait());
    }
  }
}
