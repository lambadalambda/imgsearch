// MEDIA_ERR_DECODE and MEDIA_ERR_SRC_NOT_SUPPORTED. Never retry the MP4.
export function fallbackURL(src: string, code: number): string | null {
  if (code !== 3 && code !== 4) return null;
  const match = /^\/media\/videos\/([a-f0-9]{64})$/.exec(src);
  return match ? `/media/playback/${match[1]}.mp4` : null;
}

export function tryMP4(video: HTMLVideoElement): boolean {
  const url = fallbackURL(video.getAttribute("src") ?? "", video.error?.code ?? 0);
  if (!url) return false;
  video.src = url;
  return true;
}
