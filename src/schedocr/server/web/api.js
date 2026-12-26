// The server's HTTP API (server/app.py).

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status; // 0: no answer
  }
}

// An answer that breaks off, or is not what the server gives (a proxy's page), is none.
const NO_ANSWER = "The server does not answer.";

async function ask(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, NO_ANSWER);
  }
  if (response.ok) return response;
  let message = `${response.status} ${response.statusText}`;
  try {
    const body = await response.json();
    message = body.error ?? body.reason ?? message;
  } catch {
    // not JSON: the status line says enough
  }
  throw new ApiError(response.status, message);
}

async function read(how, path, options) {
  const response = await ask(path, options);
  try {
    return await response[how]();
  } catch {
    throw new ApiError(0, NO_ANSWER);
  }
}

const json = (path, options) => read("json", path, options);
const of = (job) => `/jobs/${encodeURIComponent(job)}`;

export const listJobs = (last) => json(`/jobs?last=${last}`);
export const status = (job) => json(of(job));
export const result = (job) => json(`${of(job)}/result`);
export const forget = (job) => ask(of(job), { method: "DELETE" });
export const info = () => json("/info");
export const metricsText = () => read("text", "/metrics");
export const archive = (job) => `${of(job)}/archive`;
// Images are told apart by their address: with the time the job came in, one with the same id
// (of a server started again) has others. px: the longest side at most, if not the server's own.
export const pageImage = ({ job, submitted }, page, px = null) =>
  `${of(job)}/pages/${page}/image?v=${submitted}${px ? `&px=${px}` : ""}`;
export const figure = ({ job, submitted }, page, link) =>
  `${of(job)}/pages/${page}/${link}?v=${submitted}`;

export function submit(files) {
  const form = new FormData();
  for (const file of files) form.append("file", file, file.name);
  return json("/jobs", { method: "POST", body: form });
}
