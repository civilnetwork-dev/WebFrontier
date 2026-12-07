/**
 * WebFrontier's icons: one 1.5px stroke on a 20px grid, drawn in the mark's construction (frames rounded by
 * 2.25, summits as small solid triangles). Masters: design/brand/webfrontier-icons.af.
 */
import type { Element } from "solid-js";

function Icon(props: { children: Element; size?: number }) {
  return (
    <svg
      width={props.size ?? 20}
      height={props.size ?? 20}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      stroke-width="1.5"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
    >
      {props.children}
    </svg>
  );
}

export const IconChat = () => (
  <Icon>
    <path d="M5.5 4H14.5A2.25 2.25 0 0 1 16.75 6.25V11.25A2.25 2.25 0 0 1 14.5 13.5H9L5.5 16.25V13.5A2.25 2.25 0 0 1 3.25 11.25V6.25A2.25 2.25 0 0 1 5.5 4Z" />
    <path d="M6.75 7.5H13.25M6.75 10H10.75" />
  </Icon>
);

export const IconModels = () => (
  <Icon>
    <path d="M2.75 15.75L7.5 8.5L10.5 12.5L13 9.25L17.25 15.75Z" />
    <path d="M7.5 3.75L8.75 5.75H6.25Z" />
  </Icon>
);

export const IconDownload = () => (
  <Icon>
    <path d="M10 3.25V11.75M6.5 8.25L10 11.75L13.5 8.25" />
    <path d="M3.75 12.75V14.25A2.25 2.25 0 0 0 6 16.5H14A2.25 2.25 0 0 0 16.25 14.25V12.75" />
  </Icon>
);

export const IconStorage = () => (
  <Icon>
    <path d="M4 5.5A6 2.25 0 0 1 16 5.5A6 2.25 0 0 1 4 5.5Z" />
    <path d="M4 5.5V14.5A6 2.25 0 0 0 16 14.5V5.5" />
    <path d="M4 10A6 2.25 0 0 0 16 10" />
  </Icon>
);

export const IconNative = () => (
  <Icon>
    <path d="M5 3.75H15A2.25 2.25 0 0 1 17.25 6V11.5A2.25 2.25 0 0 1 15 13.75H5A2.25 2.25 0 0 1 2.75 11.5V6A2.25 2.25 0 0 1 5 3.75Z" />
    <path d="M7.25 16.5H12.75M10 13.75V16.5" />
    <path d="M6.25 7L8.25 8.75L6.25 10.5M10 10.5H13.25" />
  </Icon>
);

export const IconSend = () => (
  <Icon>
    <path d="M10 16V4.25M5.25 9L10 4.25L14.75 9" />
  </Icon>
);

export const IconStop = () => (
  <Icon>
    <path d="M7.25 5.25H12.75A2 2 0 0 1 14.75 7.25V12.75A2 2 0 0 1 12.75 14.75H7.25A2 2 0 0 1 5.25 12.75V7.25A2 2 0 0 1 7.25 5.25Z" />
  </Icon>
);

export const IconReset = () => (
  <Icon>
    <path d="M4.25 10.25A5.75 5.75 0 1 0 5.93 6.18" />
    <path d="M4.75 4.25V7.25H7.75" />
  </Icon>
);

export const IconFolder = () => (
  <Icon>
    <path d="M2.75 6A1.75 1.75 0 0 1 4.5 4.25H7.75L9.75 6.25H15.5A1.75 1.75 0 0 1 17.25 8V14A1.75 1.75 0 0 1 15.5 15.75H4.5A1.75 1.75 0 0 1 2.75 14Z" />
  </Icon>
);

/** The mark: two survey contours tightening to a solid summit (design/brand/logo/webfrontier-symbol.svg). */
export const Mark = (props: { size?: number }) => (
  <svg width={props.size ?? 26} height={props.size ?? 26} viewBox="0 0 224 214" aria-hidden="true">
    <path
      fill="var(--contour)"
      d="M214.35 105.64A72 72 0 0 1 152 213.64L72 213.64A72 72 0 0 1 9.65 105.64L49.65 36.36A72 72 0 0 1 174.35 36.36L214.35 105.64ZM160.5 44.36A56 56 0 0 0 63.5 44.36L23.5 113.64A56 56 0 0 0 72 197.64L152 197.64A56 56 0 0 0 200.5 113.64L160.5 44.36ZM183.18 118.64A36 36 0 0 1 152 172.64L72 172.64A36 36 0 0 1 40.82 118.64L80.82 49.36A36 36 0 0 1 143.18 49.36L183.18 118.64ZM129.32 57.36A20 20 0 0 0 94.68 57.36L54.68 126.64A20 20 0 0 0 72 156.64L152 156.64A20 20 0 0 0 169.32 126.64L129.32 57.36Z"
    />
    <path fill="var(--survey)" d="M112 64.36L152 133.64L72 133.64Z" />
  </svg>
);
