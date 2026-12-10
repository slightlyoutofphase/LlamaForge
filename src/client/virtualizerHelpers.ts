/**
 * @packageDocumentation
 * Viewport-safe helpers for `@tanstack/react-virtual` scroll containers.
 *
 * Ensures virtualized lists keep their fallback viewport geometry whenever a
 * scroll container has not yet been laid out (`clientHeight === 0`), preventing
 * empty renders during initial transitions or headless DOM execution while
 * reporting exact live dimensions as soon as layout settles.
 */

import type { Rect, Virtualizer } from "@tanstack/react-virtual";

/**
 * Builds an `observeElementRect` callback for `@tanstack/react-virtual` that
 * falls back to `fallbackRect` whenever the scroll element reports zero height.
 *
 * @param fallbackRect - Initial/fallback viewport dimensions used when `clientHeight === 0`.
 * @returns An `observeElementRect` function compatible with `useVirtualizer`.
 */
export function createViewportRectObserver(fallbackRect: Rect) {
  return (
    instance: Virtualizer<HTMLDivElement, Element>,
    cb: (rect: Rect) => void,
  ): (() => void) | undefined => {
    const element = instance.scrollElement;
    if (!element) return undefined;
    const targetWindow = instance.targetWindow;
    if (!targetWindow) return undefined;

    const emit = () => {
      const width = Math.round(element.clientWidth);
      const height = Math.round(element.clientHeight);
      if (height <= 0) {
        cb({
          width: width > 0 ? width : fallbackRect.width,
          height: fallbackRect.height,
        });
        return;
      }
      cb({ width, height });
    };

    emit();

    if (!targetWindow.ResizeObserver) {
      return () => {};
    }

    const observer = new targetWindow.ResizeObserver(() => {
      emit();
    });
    observer.observe(element, { box: "content-box" });
    return () => {
      observer.unobserve(element);
    };
  };
}

/**
 * Measures a virtualized item's vertical height while falling back to the
 * virtualizer's `estimateSize` when the element has not been laid out (`0px`).
 *
 * @param element - Mounted item wrapper element.
 * @param entry - Optional `ResizeObserverEntry` reported on resize.
 * @param instance - Owning TanStack `Virtualizer` instance.
 * @returns Measured height in pixels (strictly positive when estimated size is positive).
 */
export function measureVirtualItemHeight(
  element: Element,
  entry: ResizeObserverEntry | undefined,
  instance: Virtualizer<HTMLDivElement, Element>,
): number {
  const box = entry?.borderBoxSize?.[0];
  if (box && box.blockSize > 0) {
    return Math.round(box.blockSize);
  }
  const offsetHeight = (element as HTMLElement).offsetHeight;
  if (offsetHeight > 0) {
    return offsetHeight;
  }
  const index = instance.indexFromElement(element);
  return instance.options.estimateSize(index);
}
