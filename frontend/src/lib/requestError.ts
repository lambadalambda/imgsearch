import { ApiError } from "./api";

/** Reference 404/409 messages explain which selection needs to change. Other
 * failures use plain UI copy rather than arbitrary backend error bodies. */
export function requestErrorMessage(error: unknown, imageSearch = false): string {
  if (error instanceof ApiError) {
    if (imageSearch && [404, 409].includes(error.status)) return error.message;
    return error.status >= 500
      ? "The library couldn’t complete this request. Try again in a moment."
      : "The library couldn’t load these results. Check your search and filters, then retry.";
  }
  return "Couldn’t connect to the library. Check your connection, then retry.";
}
