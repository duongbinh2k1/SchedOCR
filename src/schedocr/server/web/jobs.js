// The jobs the server knows, asked for again and again, and how their state is put in words.

import * as api from "./api.js";
import { count, el, icon, seconds } from "./dom.js";
import { Poller } from "./poll.js";

const LISTED = 100;
const POLL_ACTIVE_MS = 1000;
const POLL_IDLE_MS = 5000;

export const active = (job) => job.state === "queued" || job.state === "running";
export const key = (job) => `${job.job} ${job.submitted}`; // a server started again gives the same ids
export const title = (job) =>
  job.files.length > 1 ? `${job.files[0]} + ${job.files.length - 1} more` : job.files[0] ?? job.job;
export const address = (job, page = 0) =>
  `#/doc/${encodeURIComponent(job)}${page ? `/${page + 1}` : ""}`;

export class Jobs {
  list = [];
  known = false; // the server has told of its jobs
  #watcher = null;
  #poller;

  constructor(onAnswer) {
    this.#poller = new Poller({
      ask: () => api.listJobs(LISTED),
      take: ({ jobs }) => {
        this.list = jobs;
        this.known = true;
        this.#watcher();
      },
      wait: () => (this.list.some(active) ? POLL_ACTIVE_MS : POLL_IDLE_MS),
      onAnswer,
    });
  }

  // One view at a time is told of every answer; null: nobody, and no more questions.
  watch(watcher) {
    if (watcher === this.#watcher) return;
    this.#watcher = watcher;
    if (watcher) this.#poller.start();
    else this.#poller.stop();
  }

  refresh() {
    return this.#poller.now();
  }

  // One that was removed: not shown again while the next answer is on its way.
  drop(job) {
    this.list = this.list.filter((j) => key(j) !== key(job));
  }
}

export function chip(job) {
  const make = (kind, name, text) => el("span", { class: `chip ${kind}` }, name && icon(name), text);
  switch (job.state) {
    case "queued":
      return make("busy", null, "Waiting");
    case "running":
      return make("busy", null, `Reading ${job.pages_done}/${job.pages}`);
    case "failed":
      return make("bad", "alert", "Failed");
    default:
      return job.on_time
        ? make("good", "check", seconds(job.latency_s))
        : make("late", "clock", `${seconds(job.latency_s)}, late`);
  }
}

export function deadline(job) {
  const left = job.deadline_in_s;
  return left >= 0 ? `${seconds(left)} left to be on time` : `${seconds(left)} past its deadline`;
}

export const pages = (job) => count(job.pages, "page");
