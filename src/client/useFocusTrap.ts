/**
 * @packageDocumentation
 * Accessible focus-trap hook for modal dialog overlays.
 */

import type { RefObject } from "react";
import { useEffect } from "react";

const FOCUSABLE_SELECTOR = [
  'a[href]:not([tabindex="-1"])',
  'button:not([disabled]):not([tabindex="-1"])',
  'textarea:not([disabled]):not([tabindex="-1"])',
  'input:not([disabled]):not([type="hidden"]):not([tabindex="-1"])',
  'select:not([disabled]):not([tabindex="-1"])',
  '[tabindex]:not([tabindex="-1"])',
].join(", ");

/**
 * Returns focusable elements inside `container` in DOM tab order.
 *
 * @param container - Modal dialog container element.
 * @returns Focusable HTML elements currently eligible for keyboard focus.
 */
function getFocusableElements(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (element) =>
      !element.hasAttribute("disabled") &&
      element.getAttribute("aria-hidden") !== "true" &&
      !element.hidden,
  );
}

/**
 * Traps keyboard Tab navigation inside a modal container, moves initial focus
 * into the dialog on mount, and restores focus to the previously focused
 * trigger element on unmount.
 *
 * @param containerRef - Ref pointing to the modal dialog element.
 * @param active - Whether the focus trap is currently active (defaults to `true`).
 * @returns No return value.
 */
export function useFocusTrap(containerRef: RefObject<HTMLElement | null>, active = true): void {
  useEffect(() => {
    if (!active) return;
    const container = containerRef.current;
    if (!container) return;

    const previouslyFocused =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    if (!container.contains(document.activeElement)) {
      const focusables = getFocusableElements(container);
      const initialTarget = focusables[0] ?? container;
      initialTarget.focus();
    }

    /**
     * Cycles Tab / Shift+Tab navigation within the dialog container.
     *
     * @param event - Document keyboard event.
     * @returns No return value.
     */
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Tab") return;
      const currentContainer = containerRef.current;
      if (!currentContainer) return;
      const focusables = getFocusableElements(currentContainer);
      if (focusables.length === 0) {
        event.preventDefault();
        currentContainer.focus();
        return;
      }

      const first = focusables[0] as HTMLElement;
      const last = focusables[focusables.length - 1] as HTMLElement;
      const activeEl = document.activeElement as HTMLElement | null;

      if (event.shiftKey) {
        if (!activeEl || !currentContainer.contains(activeEl) || activeEl === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!activeEl || !currentContainer.contains(activeEl) || activeEl === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      if (previouslyFocused?.isConnected) {
        previouslyFocused.focus();
      }
    };
  }, [active, containerRef]);
}
