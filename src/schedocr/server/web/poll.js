// Asks the server again and again, except while the browser tab is hidden.

import { ApiError } from "./api.js";

export class Poller {
  #ask;
  #take;
  #wait;
  #onAnswer;
  #timer = null;
  #on = false;
  #turn = 0;

  // take gets each answer of ask. wait gives the ms until the next question. onAnswer is told
  // whether the server answered at all.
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

  // Asks at once; resolves when the answer was taken.
  async now() {
    clearTimeout(this.#timer);
    if (!this.#on || document.hidden) return;
    const turn = ++this.#turn;
    const wanted = () => this.#on && turn === this.#turn; // not stopped, nor asked again since
    try {
      const answer = await this.#ask();
      this.#onAnswer(true);
      if (wanted()) this.#take(answer);
    } catch (e) {
      if (!(e instanceof ApiError)) throw e;
      this.#onAnswer(e.status !== 0);
    } finally {
      // keep asking, even after an unexpected error
      if (wanted()) this.#timer = setTimeout(() => this.now(), this.#wait());
    }
  }
}
