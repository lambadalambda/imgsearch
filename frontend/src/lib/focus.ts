export interface FocusTrapOptions {
  /** Selector for the element to focus on mount instead of the first
   *  focusable, e.g. a play/pause control rather than the close button. */
  initial?: string;
  /** Keep Tab inside the node. Turn off for a panel that is not modal:
   *  focus still moves in on mount and is restored on destroy. */
  trap?: boolean;
  /** Where focus goes on destroy. When given, the element focused at mount is
   *  not used: a long-lived panel's first opener is often no longer the right place. */
  returnTo?: () => HTMLElement | null;
}

/** Svelte action for dialogs and panels: moves focus into the node on mount,
 *  keeps Tab/Shift+Tab cycling inside it (unless `trap` is false), and
 *  restores focus when the node is destroyed. */
export function focusTrap(node: HTMLElement, initialOptions: FocusTrapOptions = {}) {
  let options = initialOptions;
  const previous =
    document.activeElement instanceof HTMLElement ? document.activeElement : null;

  const selector = [
    "a[href]",
    "button:not([disabled])",
    "input:not([disabled])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    "video[controls]",
    '[tabindex]:not([tabindex="-1"])',
  ].join(",");

  function focusables(): HTMLElement[] {
    return Array.from(node.querySelectorAll<HTMLElement>(selector)).filter(
      (el) => el.getClientRects().length > 0,
    );
  }

  const initial = options.initial ? node.querySelector<HTMLElement>(options.initial) : null;
  (initial ?? focusables()[0] ?? node).focus();

  function onKeydown(event: KeyboardEvent) {
    if (event.key !== "Tab" || options.trap === false) return;
    const els = focusables();
    if (els.length === 0) {
      event.preventDefault();
      return;
    }
    const current = document.activeElement;
    const index = current instanceof HTMLElement ? els.indexOf(current) : -1;
    const next = event.shiftKey
      ? index <= 0
        ? els.length - 1
        : index - 1
      : index === -1 || index === els.length - 1
        ? 0
        : index + 1;
    event.preventDefault();
    els[next].focus();
  }

  node.addEventListener("keydown", onKeydown);
  return {
    update(next: FocusTrapOptions = {}) {
      options = next;
    },
    destroy() {
      node.removeEventListener("keydown", onKeydown);
      (options.returnTo ? options.returnTo() : previous)?.focus();
    },
  };
}
